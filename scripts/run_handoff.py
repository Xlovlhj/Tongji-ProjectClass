"""UR5e + Robotiq 与 Go1 的双相机视觉装药交接。"""
import argparse
from contextlib import ExitStack
import json
import math
import random

from run_pick_place import ROOT, new_run_directory, save_rgb, use_project_environment

SCENARIOS = ("normal", "wrong-box", "empty", "on-rim", "arm-in-way", "not-docked", "dock-lost",
             "markers-hidden", "wrist-covered")
VISION_FAILURES = {"markers-hidden": "DOCK_CAMERA_MARKERS_MISSING",
                   "wrist-covered": "WRIST_CAMERA_MARKERS_MISSING"}


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def make_model(seed, scenario, result, objects=None, *, sorting=None):
    """Installation variation is a fixture input only, never a localization input."""
    import dispensary
    rng = random.Random(seed+301)
    offset = [rng.uniform(-.008, .008), rng.uniform(-.008, .008), rng.uniform(-.002, .002)]
    yaw = math.radians(rng.uniform(-5, 5))
    result["fixture_evaluation_only"] = dict(tray_offset_m=offset, tray_yaw_rad=yaw)
    spec = dispensary.build_spec(offset, yaw, fixture=scenario)
    if objects is not None:
        from hospital import add_hospital
        from delivery_evaluation import BED_RADIUS
        add_hospital(spec, objects, BED_RADIUS)
        if result.get("navigation") == "slam":
            from laser_slam import add_sensors
            add_sensors(spec)
    if sorting is not None:
        from sorting_scene import install
        install(spec, sorting)
    return spec.compile()


def rejected_as_expected(scenario, gate):
    cause = gate.failure_reason
    if gate.state != "FAILED" or gate.commands:
        return False
    if scenario in VISION_FAILURES:
        return cause == VISION_FAILURES[scenario]
    if scenario in ("not-docked", "dock-lost"):
        return cause == ("DOCK_TIMEOUT" if scenario == "not-docked" else "CARRIER_LOST_DOCK")
    expected = {"wrong-box": ("wrong_box",), "empty": ("empty_basket",),
                "on-rim": ("on_rim_or_outside", "occluded_or_uncertain", "empty_basket"),
                "arm-in-way": ("ARM_NOT_CLEAR",)}
    return cause == "VERIFY_TIMEOUT" and gate.last_rejection in expected.get(scenario, ())


def run_trial(args, output, result, *, model=None, display_class=None, on_handoff=None, on_sample=None):
    """Keep the same free bottle, robot, time and contacts across dispatch."""
    import mujoco
    import bottles
    import dispensary
    import visual_loading
    from arm_control import MotionFailure
    from delivery_evaluation import tray_error, BottleAudit
    from handoff import HandoffGate
    from handoff_display import HandoffDisplay
    from handoff_station import arm_clearance
    from hospital import GOALS

    sorting = getattr(args, "distractors", None)
    if model is None:
        model = make_model(args.seed, args.scenario, result, sorting=sorting)
    selector = getattr(args, "qwen_selector", None)
    result["target_pose_source"] = "wrist_camera_rgbd" if selector is not None else "pharmacy_camera_rgbd"
    if selector is not None:
        selector.prepare(model, result, output)
    data = dispensary.reset(model, args.seed, not_docked=args.scenario == "not-docked",
                            distractors=sorting or 0)
    lift_audit = None
    if selector is not None:
        from sorting_scene import LiftAudit
        lift_audit = LiftAudit(data, sorting or 0)
    result["initial_conditions_evaluation_only"] = {
        c: data.body("box_"+c).xpos.tolist() for c in bottles.COLORS}
    truth = result["initial_conditions_evaluation_only"][args.target]
    gate = HandoffGate(output.name, args.target, args.bed)
    result["initial_dock"] = dispensary.dock_sample(model, data)
    result["mujoco_version"] = mujoco.__version__
    result["tray_error_evaluation_only"] = {}
    result["arm_stages"] = stages = []
    result["camera_checks"] = checks = []
    result["dock_trace"] = dock_trace = []
    result["navigation_inbox"] = inbox = []
    last_action = None
    dock = result["initial_dock"]
    clear = arm_clearance(model, data)
    next_preview = next_dock_log = float(data.time)
    newest = None
    max_rise = 0.
    target_geom = model.geom("box_"+args.target+"_geom").id
    pads = {model.geom(f"grip_{side}_pad{n}").id: side
            for side in ("left", "right") for n in (1, 2)}

    with ExitStack() as stack:
        show = (display_class or HandoffDisplay)(stack, model, data, output, args)
        def inspect(target, mode, *, record_name=None):
            return visual_loading.inspect(model, data, show.renderer, target, mode, selector=selector,
                                          record_to=output / record_name if record_name else None)

        initial_frame, show.basket_frame = inspect(args.target, "basket", record_name="basket_before")
        result["initial_basket"] = initial_frame
        save_rgb(output / "basket_before.png", show.basket_frame)
        save_rgb(output / "overview_before.jpg", show.render("overview"))

        def step_gate(action, arm_status, *, frame=None, arm_error=None):
            nonlocal last_action, dock, clear, next_dock_log, next_preview
            now = float(data.time)
            if lift_audit is not None:
                lift_audit.sample(data)
            if on_sample is not None:
                on_sample(action, data)
            dock = dispensary.dock_sample(model, data)
            changed = last_action != action
            if changed or arm_status == "done":
                clear = arm_clearance(model, data)
            if changed or now >= next_dock_log:
                dock_trace.append(dock)
                next_dock_log = now + .10
            if changed:
                stages.append({"action": action, "sim_s": now, "dock": dock, "clearance": clear})
                last_action = action
                if action in ("verify_lift", "release", "wrist_measurement"):
                    save_rgb(output / (action+".jpg"), show.render("overview"))
            old = gate.state
            cmd = gate.update(now, dock_ok=dock["docked"], arm_clear=clear["clear"],
                              arm_status=arm_status, observation=frame, arm_error=arm_error)
            if cmd:
                if inbox:
                    raise RuntimeError("同一回合重复下发导航目标")
                write_json(output / "navigation_goal.json", cmd)
                inbox.append(cmd)
                result["released"] = True
            if old != gate.state:
                result["gate"] = gate.receipt()
            if old != gate.state or changed:
                print(f"{now:6.2f} s   {gate.state:10}  {action}", flush=True)
            if (args.view or args.video) and gate.state == "LOADING" and now >= next_preview:
                if action in ("wrist_table_observation", "observation_settle", "approach",
                              "test_lift", "wrist_inspection", "lower"):
                    show.basket_frame = show.render("wrist_camera")
                    show.inset_title = "WRIST CAMERA"
                elif action in ("release", "retreat", "clear_basket", "park_arm"):
                    show.inset_title = "BASKET CAMERA"
                    show.basket_frame = show.render("basket_camera")
                next_preview = now + .20
            evidence = gate.last_rejection or (newest["reason"] if newest else "")
            show.update(gate.state, action, evidence)

        def log_view(name, view):
            result["tray_error_evaluation_only"][name] = tray_error(data, view)

        def monitor(action, m, d):
            nonlocal max_rise
            if action in ("test_lift", "verify_lift"):
                contacts = {pads.get(b if a == target_geom else a) for a, b in d.contact.geom
                            if target_geom in (a, b)}
                if "left" in contacts and "right" in contacts:
                    max_rise = max(max_rise, float(d.body("box_"+args.target).xpos[2])-truth[2])
            if args.scenario == "dock-lost" and action == "pregrasp":
                d.body("go1_trunk").xfrc_applied[1] = 120.
            step_gate(action, "running")
            if gate.state == "FAILED":
                raise MotionFailure(gate.failure_reason)
            if args.scenario == "arm-in-way" and action == "retreat":
                raise MotionFailure("FIXTURE_PAUSE_AFTER_RELEASE")

        while gate.state == "WAIT_DOCK":
            step_gate("hold_position", "idle")
            if gate.state == "WAIT_DOCK":
                mujoco.mj_step(model, data)

        park_pose = None
        if gate.state == "LOADING" and selector is not None:
            try:
                park_pose = visual_loading.observe_table(model, data, result, monitor)
            except MotionFailure as exc:
                step_gate("observation_failed", "failed", arm_error=str(exc))

        if gate.state == "LOADING":
            color = args.target
            if args.scenario == "wrong-box":
                color = bottles.COLORS[(bottles.COLORS.index(color) + 1) % len(bottles.COLORS)]
            obs, marked = inspect(color, "pickup")
            result["pickup_vision"] = obs
            save_rgb(output / "pickup_detection.png", marked)
            if selector is not None:
                show.basket_frame, show.inset_title = marked, "QWEN / WRIST RGB-D"
                show.update(gate.state, "wrist_recognition", obs["reason"])
            if not obs["ok"]:
                step_gate("pickup_failed", "failed", arm_error=obs["reason"])
            else:
                result["vision_error_evaluation_only"] = dict(
                    xy_error_mm=1000*math.dist(obs["grasp_world_m"][:2], truth[:2]),
                    z_error_mm=1000*abs(obs["grasp_world_m"][2] - truth[2] - bottles.GRASP_Z[args.target]))

                arm = visual_loading.load(model, data, show, output, result, obs, monitor,
                                          args.scenario, log_view, park_pose=park_pose)
                paused = arm["released"] and arm["failure_reason"] == "FIXTURE_PAUSE_AFTER_RELEASE"
                if gate.state != "FAILED":
                    step_gate("pause_over_basket" if paused else "load_finished",
                              "done" if arm["success"] or paused else "failed", arm_error=arm["failure_reason"])

        next_frame = float(data.time)
        if gate.state == "VERIFY":
            show.inset_title = "BASKET CAMERA"
        while gate.state == "VERIFY":
            mujoco.mj_step(model, data)
            obs = None
            if data.time + 1e-9 >= next_frame:
                obs, show.basket_frame = inspect(args.target, "basket")
                obs["round_id"] = gate.round_id
                checks.append(obs)
                newest = obs
                next_frame = float(data.time) + .10
            step_gate("check_handoff", "done", frame=obs)

        if lift_audit is not None:
            result["sorting_evaluation_only"] = lift_audit.report()
            write_json(output / "qwen_decision.json", selector.info)
        result["gate"] = gate.receipt()
        result["grasp_evaluation_only"] = dict(max_held_rise_m=max_rise, passed=max_rise >= .04)
        result["final_dock"] = dock
        result["final_arm_clearance"] = clear
        result["basket_verification"], final_basket = inspect(
            args.target, "basket", record_name="basket_verification")
        save_rgb(output / "basket_final.png", final_basket)
        save_rgb(output / "overview_final.jpg", show.render("overview"))
        result["released"] = gate.state == "RELEASED"
        # Read-only scoring after the visual decision; no contact/geometry
        # score goes into HandoffGate or into the UR target calculations.
        audit = BottleAudit(model, args.target, args.bed, GOALS)
        audit.update(data)
        result["cargo_evaluation_only"] = audit.report()
        if args.scenario == "normal":
            result["passed"] = bool(result["released"] and not audit.failure and max_rise >= .04
                                    and len(inbox) == 1 and inbox[0]["bed"] == args.bed)
        else:
            result["passed"] = rejected_as_expected(args.scenario, gate)
        reason = gate.last_rejection or gate.failure_reason or args.bed
        if on_handoff is not None:
            on_handoff(model, data, show, inbox)
        else:
            show.update(gate.state, "goal sent" if inbox else "dispatch blocked", reason, final=True)


def record_handoff(args):
    output = new_run_directory(f"{args.scenario}_{args.target}_{args.seed}", category="handoff")
    result = {"round_id": output.name, "seed": args.seed, "target": args.target, "bed": args.bed,
              "scenario": args.scenario, "passed": False, "released": False,
              "output": str(output.relative_to(ROOT)), "carrier_model": "unitree_go1",
              "manual_interventions": None if args.view else 0}
    print(f"本轮交接记录 {output}", flush=True)
    try:
        run_trial(args, output, result)
    except Exception as exc:
        result["passed"] = False
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_json(output / "result.json", result)
        gate = result.get("gate", {})
        verdict = "下发 " + args.bed if result["released"] else "未放行"
        reason = gate.get("last_rejection") or gate.get("failure_reason") or ""
        print(f"{verdict}  {reason}  本用例验收通过={result['passed']}  {output / 'result.json'}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("red", "green", "blue"), default="blue")
    parser.add_argument("--bed", choices=("BED_01", "BED_02"), default="BED_02")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--scenario", choices=SCENARIOS, default="normal", help="正常或故障注入验收")
    parser.add_argument("--view", action="store_true", help="打开实时窗口")
    parser.add_argument("--video", action="store_true", help="录制工位和筐相机的 MP4")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("种子应为非负整数")
    use_project_environment()
    return 0 if record_handoff(args)["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
