"""模块 4、5。将本轮实际装筐的药瓶送到指定病床，独立验收整单。"""

import argparse
import csv
import json
import math
from pathlib import Path
import time

from run_handoff import run_trial, write_json, make_model, VISION_FAILURES
from run_pick_place import ROOT, new_run_directory, save_rgb, use_project_environment
from hospital import GOALS, layout


FAULTS = {"blocked": "NO_PATH", "collision": "COLLISION", "drop": "CARGO_LOST",
          "wrong-bed": "WRONG_BED", "wrong-box": "VERIFY_TIMEOUT",
          "lidar-off": "LOCALIZATION_LOST", **VISION_FAILURES}
TIMEOUT_S = 135.
CONTROL_PERIOD_S = .01
COLORS = ("red", "green", "blue")


def validate_order(seed, target, bed, scenario="normal"):
    if type(seed) is not int or seed < 0:
        raise ValueError("种子应为非负整数")
    if target not in COLORS or bed not in GOALS or scenario not in ("normal", *FAULTS):
        raise ValueError("无效的药瓶、病床或场景")


def reference_pose(data):
    """Only for scoring, display and the explicit known-map baseline."""
    body = data.body("go1_trunk")
    return float(body.xpos[0]), float(body.xpos[1]), math.atan2(body.xmat[3], body.xmat[0])


def valid_dispatch(inbox, result, now):
    gate = result.get("gate", {})
    if not result["released"] or not isinstance(inbox, list) or len(inbox) != 1:
        return False
    cmd = inbox[0]
    return (isinstance(cmd, dict) and gate.get("state") == "RELEASED"
            and cmd.get("command") == "navigate" and cmd.get("command_id") == result["round_id"] + ":depart"
            and all(cmd.get(k) == result[k] == gate.get(k) for k in ("round_id", "target", "bed"))
            and cmd.get("issued_sim_s") == now and gate.get("commands") == inbox)


def event(result, now, state, **details):
    result["timeline"].append({"sim_s": now, "state": state, **details})
    print(f"{now:6.2f} s   {state:10} ", *details.values(), flush=True)


def fail(result, stage, reason, now, **evidence):
    if not result["failure"]:
        result.update(passed=False, failure=reason,
                      first_failure=dict(stage=stage, reason=reason, sim_s=now, **evidence))
        event(result, now, "FAILED", stage=stage, reason=reason)


def navigate(model, data, show, cmd, objects, output, result):
    import mujoco
    from delivery_evaluation import BottleAudit
    from go1 import Gait
    from hospital_nav import Follower, NoPath, plan

    fault = result["scenario"]
    start = float(data.time)
    start_xy = reference_pose(data)[:2]
    audit = BottleAudit(model, result["target"], result["bed"], GOALS)
    mujoco.mj_forward(model, data)
    audit.update(data)
    goal_key = cmd["bed"]
    if fault == "wrong-bed":
        goal_key = next(b for b in GOALS if b != goal_key)
    event(result, start, "PLANNING", destination=goal_key)
    route = []
    step = float(model.opt.timestep)
    period = max(1, round(CONTROL_PERIOD_S / step))
    online = result["navigation"] == "slam"
    if online:
        import cv2
        from dispensary import DOCK
        from laser_slam import LaserSlam, SCAN_PERIOD
        from slam_navigation import OccupancyGrid, OnlineRoute
        from slam_record import ScanLog
        cv2.setNumThreads(1)
        front = LaserSlam(model, result["seed"], (*DOCK, 0.))
        mapper = OccupancyGrid()
        nav = OnlineRoute(GOALS[goal_key], dt=period * step)
        logger = ScanLog(output, show, GOALS[goal_key])
        scan_ticks = round(SCAN_PERIOD/step)
        route = nav.path
        missed = 0

        def observe(elapsed):
            nonlocal missed
            scan = front.scan(data, disabled=(fault == "lidar-off" and elapsed >= 4.-1e-8))
            missed = 0 if front.matched or elapsed == 0 else missed + 1
            try:
                if missed >= 5:
                    raise NoPath("Lost scan registration")
                if missed:
                    nav.hold = True
                else:
                    mapper.update(front.origin, front.pose[2], *scan)
                    # Collision test alone fixes the initial plan and injects
                    # straight travel so the physical collision check is exercised.
                    if not nav.halted and (fault != "collision" or not nav.plans):
                        nav.update(mapper.grid, front.pose, elapsed)
            except NoPath:
                nav.halt(front.pose)
                raise
            finally:
                logger.capture(elapsed, front, scan, mapper.grid, nav, reference_pose(data))
    track = [start_xy]
    if audit.failure:
        fail(result, "dispatch", audit.failure, start, observation=audit.first_failure)
    else:
        try:
            if online:
                observe(0.)
            else:
                route = plan(start_xy, GOALS[goal_key], objects.values())
        except NoPath as exc:
            fail(result, "planning", "NO_PATH", start, detail=str(exc))
    show.depart(route, track)
    if online and logger.frames:
        from shutil import copyfile
        copyfile(output / "slam_first.png", output / "plan.png")
    elif not online:
        save_rgb(output / "plan.png", show.map())
    if route and not result["failure"]:
        gait = Gait(model, data)
        follower = nav.follower if online else Follower(route, dt=period * step)
        previous = None
        brake_until = None
        distance = 0.
        command = (0., 0.)
        with (output / "trajectory.csv").open("w", encoding="utf-8", newline="") as file:
            log = csv.writer(file)
            log.writerow(["sim_s", "x_m", "y_m", "yaw_rad", "cmd_m_s", "cmd_rad_s", "speed_m_s",
                          "omega_rad_s", "tilt_rad", "cargo_x_m", "cargo_y_m", "cargo_z_m",
                          "margin_m", "on_floor", "zone", "hold_s",
                          "control_x_m", "control_y_m", "control_yaw_rad", "plan_count"])
            for tick in range(round(TIMEOUT_S / step) + 1):
                now = float(data.time)
                end = audit.failure or audit.passed or now - start >= TIMEOUT_S - 1e-9
                if brake_until is not None and tick >= brake_until:
                    end = True
                if online and tick and tick % scan_ticks == 0 and not end:
                    try:
                        observe(now - start)
                        if follower is not nav.follower:
                            follower = nav.follower
                            previous = None
                    except NoPath as exc:
                        if brake_until is None:
                            fail(result, "planning" if missed < 5 else "localization",
                                 "NO_PATH" if missed < 5 else "LOCALIZATION_LOST", now, detail=str(exc))
                            # Keep stepping the robot with zero commands through deceleration.
                            brake_until = tick + round(1./step)
                if tick % period == 0 or end:
                    x, y, yaw = reference_pose(data)
                    control = front.pose if online else (x, y, yaw)
                    if not end:
                        command = nav.command(control) if online else follower.command(*control)
                        if fault == "collision":  # intentionally ignore the turn and hit the first dividing wall
                            command = (.24, 0.)
                        if any(command):
                            result["motion_commanded"] = True
                        if previous != follower.index:
                            previous = follower.index
                            if previous == len(follower.path):
                                event(result, now, "STOPPING")
                            else:
                                event(result, now, "WALKING", waypoint=previous, xy_m=follower.path[previous])
                    obs = audit.last
                    if not result["departed"] and math.dist(start_xy, (x, y)) >= .02:
                        result["departed"] = True
                        event(result, now, "DEPARTED")
                    if obs:
                        log.writerow([round(now, 5), x, y, yaw, *command, obs["linear_speed_m_s"],
                                      obs["angular_speed_rad_s"], obs["tilt_rad"], *obs["cargo_center_basket_m"],
                                      obs["corner_margin_m"], int(obs["on_basket_floor"]), obs["zone"], audit.hold_s,
                                      *control, len(nav.plans) if online else 1])
                    if tick % (5 * period) == 0 or end:
                        distance += math.dist(track[-1], (x, y))
                        track.append((x, y))
                    if end:
                        break
                    if show.video is not None or show.viewer is not None:
                        action = (f"SLAM / A* plan {len(nav.plans)}" if online else
                                  f"Waypoint {min(follower.index + 1, len(route))} of {len(route)}")
                        show.update("STOPPING" if follower.done or brake_until is not None else "WALKING", action,
                                    f"{math.dist(control[:2], GOALS[goal_key]):.2f} m to {goal_key}")
                gait.apply(*command)
                if fault == "drop":
                    # A short upward and lateral impulse on the free bottle.
                    data.body("box_" + cmd["target"]).xfrc_applied[:3] = (
                        [0., 4., 7.] if 3. <= tick * step < 3.014 else [0., 0., 0.])
                mujoco.mj_step(model, data)
                mujoco.mj_forward(model, data)  # match contact/geometry timestamp to the integrated state
                if online:
                    front.predict(data, step)
                audit.update(data)
        result["travel_m"] = distance
        if not audit.passed:
            fail(result, "navigation", audit.failure or "NAV_TIMEOUT", float(data.time),
                 observation=audit.first_failure or audit.last)
    if online:
        logger.finish(mapper.grid, nav, result)
    result["planned_xy_m"] = route
    result["planned_length_m"] = sum(map(math.dist, route, route[1:]))
    result["transport_evaluation_only"] = audit.report()
    result["navigation_ok"] = bool(audit.passed and result["departed"] and not result["failure"])
    result["navigation_s"] = float(data.time) - start
    final_view = show.render("ward_top")
    save_rgb(output / "route.png", show.map(final_view))
    save_rgb(output / "ward_final.jpg", final_view)
    save_rgb(output / "carrier_final.jpg", show.render("follow"))
    save_rgb(output / "basket_arrival.png", show.render("basket_camera"))
    if audit.actual_bed:
        save_rgb(output / "bedside.jpg", show.render(audit.actual_bed.lower()+"_view"))


def finish(model, data, show, inbox, objects, output, result):
    """The original MjData, scene and video stay alive across the handoff."""
    now = float(data.time)
    result["handoff_s"] = now
    result["timeline"] = list(result["gate"]["events"])
    error = result.get("vision_error_evaluation_only", {})
    result["vision_attempted"] = "pickup_vision" in result
    result["vision_ok"] = (error.get("xy_error_mm", math.inf) <= 5.
                           and error.get("z_error_mm", math.inf) <= 5.)
    views = result["tray_error_evaluation_only"]
    result["tray_localization_ok"] = len(views) == 3 and all(
        e and e["xy_error_mm"] <= 5 and e["height_error_mm"] <= 5 and e["yaw_error_deg"] <= 3
        for e in views.values())
    result["grasp_attempted"] = bool(result.get("arm", {}).get("stages"))
    result["grasp_ok"] = result["grasp_evaluation_only"]["passed"]
    loading = result["loading_evaluation_only"]
    correct = result["passed"] and loading["passed"]
    result["loading_ok"] = bool(correct and valid_dispatch(inbox, result, now))
    result["passed"] = False
    if not result["released"]:
        gate = result["gate"]
        stage = "handoff"
        if result["vision_attempted"] and not result["pickup_vision"]["ok"]:
            stage = "vision"
        elif gate["failure_reason"] in VISION_FAILURES.values() or gate["failure_reason"] == "TRAY_MOVED_OR_UNCERTAIN":
            stage = "tray_vision"
        elif result["grasp_attempted"] and not result["arm"]["success"]:
            stage = "loading" if result["grasp_ok"] else "grasp"
        fail(result, stage, gate["failure_reason"] or "NOT_RELEASED", now,
             rejection=gate["last_rejection"], arm_error=result.get("arm", {}).get("failure_reason"))
    elif not valid_dispatch(inbox, result, now):
        fail(result, "dispatch", "BAD_COMMAND", now)
    else:
        # The visual gate dispatches. Independent physical scoring can only
        # fail the experiment, not choose a pose, dispatch or motion command.
        navigate(model, data, show, inbox[0], objects, output, result)
        if not (correct and result["grasp_ok"] and result["vision_ok"] and result["tray_localization_ok"]):
            fail(result, "evaluation", loading["failure"] or "PICKUP_CHECK_FAILED", float(data.time))
    result["sim_duration_s"] = float(data.time)
    if not result["failure"] and result["navigation_ok"]:
        result["passed"] = True
        event(result, float(data.time), "DELIVERED", bed=result["bed"])
    show.update("DELIVERED" if result["passed"] else "FAILED",
                "Stopped at " + result["bed"] if result["passed"] else "Stopped",
                result["failure"] or "Cargo OK / Bed OK", final=True)


def record_delivery(args, folder=None):
    import mujoco
    from delivery_display import DeliveryDisplay
    from delivery_evaluation import BED_RADIUS, BottleAudit
    from go1 import PERIOD, STANCE, STEP_HEIGHT
    from hospital_nav import GRID_M, CLEARANCE_M, MAX_FORWARD, MAX_YAW_RATE

    if folder is None:
        folder = new_run_directory(f"{args.scenario}_{args.target}_{args.bed}_{args.seed}", category="delivery")
    print(f"本轮配送记录 {folder}", flush=True)
    start = time.monotonic()
    objects = layout(args.seed, args.scenario == "blocked")
    mode = getattr(args, "navigation", "slam")
    if mode == "slam":
        from scan_planner import CLEARANCE_M
        from laser_slam import SCAN_PERIOD, MAX_RANGE, BEAMS
    result = dict(round_id=folder.name, seed=args.seed, target=args.target, bed=args.bed,
                  scenario=args.scenario, output=str(folder.relative_to(ROOT)), passed=False, failure=None,
                  first_failure=None, timeline=[], released=False, motion_commanded=False, departed=False, loading_ok=False,
                  navigation_ok=False, manual_interventions=None if args.view else 0, automatic_retries=0,
                  carrier_model="unitree_go1", target_pose_source=("wrist_camera_rgbd" if
                      getattr(args, "qwen_selector", None) is not None else "pharmacy_camera_rgbd"),
                  placement_source="dock_and_wrist_aruco_rgbd",
                  navigation=mode,
                  navigation_source=("laser_slam_local_odometry" if mode == "slam" else "known_static_map_and_carrier_pose"),
                  obstacles_xyxy_m=objects,
                  bed_centers_xy_m=GOALS, bed_radius_m=BED_RADIUS, timeout_s=TIMEOUT_S,
                  gait=dict(period_s=PERIOD, stance_fraction=STANCE, step_height_m=STEP_HEIGHT),
                  planner=dict(grid_m=GRID_M, clearance_m=CLEARANCE_M, period_s=CONTROL_PERIOD_S,
                               max_forward_m_s=MAX_FORWARD, max_yaw_rad_s=MAX_YAW_RATE))
    if mode == "slam":
        result["planner"].update(scan_period_s=SCAN_PERIOD, range_m=MAX_RANGE, beams=BEAMS,
                                 initial_map="unknown", planner="online_grid_astar")
    write_json(folder / "config.json", {key: result[key] for key in (
        "round_id", "target", "seed", "bed", "scenario", "carrier_model", "navigation", "obstacles_xyxy_m",
        "bed_centers_xy_m", "bed_radius_m", "timeout_s", "planner", "gait")})
    try:
        model = make_model(args.seed, args.scenario, result, objects,
                           sorting=getattr(args, "distractors", None))
        result["physics_step_s"] = float(model.opt.timestep)
        handoff_args = argparse.Namespace(**vars(args))
        handoff_args.scenario = args.scenario if args.scenario in ("wrong-box", *VISION_FAILURES) else "normal"
        loading = BottleAudit(model, args.target, args.bed, GOALS)

        def observe(action, data):
            result["sim_duration_s"] = float(data.time)
            if action == "release" or loading.count:
                mujoco.mj_forward(model, data)
                loading.observe_loading(data)

        def continuation(model, data, show, inbox):
            report = loading.report()
            report["passed"] = bool(loading.count and not loading.failure and loading.last_time == data.time
                                    and loading.last["on_basket_floor"])
            result["loading_evaluation_only"] = report
            try:
                finish(model, data, show, inbox, objects if mode == "known" else None, folder, result)
            finally:
                result["sim_duration_s"] = float(data.time)

        run_trial(handoff_args, folder, result, model=model, display_class=DeliveryDisplay,
                  on_handoff=continuation, on_sample=observe)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["passed"] = False
        fail(result, "runtime", "INTERRUPTED" if isinstance(exc, InterruptedError) else "RUNTIME_ERROR",
             result.get("sim_duration_s", result.get("handoff_s", 0.)), detail=result["error"])
        raise
    finally:
        result["wall_duration_s"] = time.monotonic() - start
        write_json(folder / "result.json", result)
        print(f"整单成功={result['passed']}  {result['failure'] or ''}  {folder / 'result.json'}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "ward.json",
                        help="读取目标、床位、种子和场景，命令行参数优先")
    parser.add_argument("--target", choices=COLORS)
    parser.add_argument("--bed", choices=GOALS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--scenario", choices=("normal", *FAULTS))
    parser.add_argument("--navigation", choices=("slam", "known"), help="实时激光建图或已知地图对照")
    parser.add_argument("--slam-video", action="store_true", help="仅额外录制激光建图 slam.mp4")
    parser.add_argument("--view", action="store_true", help="桌面窗口实时观看")
    parser.add_argument("--video", action="store_true", help="在本轮目录保存 delivery.mp4")
    args = parser.parse_args()
    use_project_environment()
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        args.navigation = args.navigation or config.get("navigation", "slam")
        if args.navigation not in ("slam", "known") or (args.navigation == "known" and args.slam_video):
            parser.error("请检查导航模式。--slam-video 仅适用于 slam")
        for key in ("seed", "target", "bed", "scenario"):
            if getattr(args, key) is None:
                setattr(args, key, config.get("scenario", "normal") if key == "scenario" else config[key])
        validate_order(args.seed, args.target, args.bed, args.scenario)
        if args.navigation == "known" and args.scenario == "lidar-off":
            parser.error("已知地图对照不使用激光雷达。请使用 --navigation slam")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(f"请检查配置 {args.config}。{exc}")
    return 0 if record_delivery(args)["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
