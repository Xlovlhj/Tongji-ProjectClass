"""用已知药台范围验证腕部相机观察位，不调用药品真值或视觉 API。"""

import argparse
import json
from pathlib import Path

from run_pick_place import ROOT, new_run_directory, save_rgb, use_project_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, nargs="+", default=[4601, 101])
    parser.add_argument("--eye", type=float, nargs=3, default=[0., .70, .65])
    parser.add_argument("--waypoint", type=float, nargs=3)
    parser.add_argument("--roll", type=float, default=0., help="相机绕光轴旋转角度")
    parser.add_argument("--scan-ik", action="store_true")
    parser.add_argument("--candidate-json", type=Path,
                        help="已保存的腕部 RGB-D 匿名候选列表，仅用于离线运动诊断")
    parser.add_argument("--manual-grasp", help="人工核对画面后的 药类:槽位，例如 red:1；不调用 Qwen")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=960)
    args = parser.parse_args()
    if args.manual_grasp and (args.candidate_json is None or len(args.seed) != 1):
        parser.error("--manual-grasp 需要 --candidate-json 且只能指定一个对应 seed")
    use_project_environment()

    import mujoco
    import numpy as np
    import dispensary
    import station
    import tray_vision
    from arm_control import Arm, MotionFailure, tool_orientation
    from hospital import layout
    from run_handoff import make_model, write_json
    from visual_loading import capture

    output = new_run_directory("wrist_probe", category="environment_check")
    xmin, xmax, ymin, ymax = station.PICK_BOUNDS
    target = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2, station.TABLE_Z + .04])
    def pose(eye, roll):
        eye = np.asarray(eye, dtype=float)
        forward = target - eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0., 0., 1.])
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        angle = np.radians(roll)
        right, down = (np.cos(angle) * right + np.sin(angle) * down,
                       -np.sin(angle) * right + np.cos(angle) * down)
        axes = np.column_stack([right, down, forward])
        return eye - axes @ tray_vision.WRIST_OFFSET, axes

    eye = np.array(args.eye)
    pinch, axes = pose(eye, args.roll)
    report = {
        "output": str(output.relative_to(ROOT)), "camera": tray_vision.WRIST,
        "target_source": "known PICK_BOUNDS midpoint and TABLE_Z + 0.04 m",
        "look_target_world_m": target.tolist(), "desired_eye_world_m": eye.tolist(),
        "desired_pinch_world_m": pinch.tolist(), "desired_pinch_rotation": axes.tolist(),
        "image_size": [args.width, args.height], "runs": [],
    }
    print(json.dumps({k: v for k, v in report.items() if k != "runs"}, ensure_ascii=False), flush=True)
    for seed in args.seed:
        result = {"seed": seed, "navigation": "slam", "success": False}
        report["runs"].append(result)
        model = make_model(seed, "normal", result, layout(seed), sorting=2)
        data = dispensary.reset(model, seed, distractors=2)
        arm = Arm(model, data, None, None)
        # Observation must not touch even the payloads allowed during a grasp.
        arm.forbidden |= arm.payloads
        result["payload_contact_forbidden_during_observation"] = True
        if args.scan_ik:
            candidates = []
            for candidate_y in [.0, .1, .2, .3, .6, .7, .8]:
                for candidate_z in [.55, .65, .75, .85]:
                    for roll in [0, 90, 180, 270]:
                        point, orient = pose([0, candidate_y, candidate_z], roll)
                        solution = arm.solve(point, orient, data.qpos[arm.qaddr])
                        if solution is not None:
                            candidates.append(dict(eye=[0, candidate_y, candidate_z], roll=roll,
                                                   pinch=point.tolist(), q=solution.tolist(),
                                                   travel=float(np.linalg.norm(solution-data.qpos[arm.qaddr]))))
            result["ik_candidates"] = sorted(candidates, key=lambda c: c["travel"])
            write_json(output / "result.json", report)
            print(json.dumps(result["ik_candidates"], ensure_ascii=False), flush=True)
            return 0
        result["park_pinch_world_m"] = data.site("grip_pinch").xpos.tolist()
        result["stages"] = arm.stages
        qgoal = arm.solve(pinch, axes, data.qpos[arm.qaddr])
        result["endpoint_ik_reachable"] = qgoal is not None
        try:
            if args.waypoint is not None:
                arm.move("observation_clearance", np.asarray(args.waypoint), tool_orientation(0.), 2.)
            arm.move("wrist_table_observation", pinch, axes, 2.)
            arm.begin("observation_settle")
            arm.hold(.18)
            arm.end()
            mujoco.mj_forward(model, data)
            result["success"] = True
        except MotionFailure as exc:
            result["failure"] = str(exc)
        site = data.site("grip_pinch")
        camera = data.camera(tray_vision.WRIST)
        result["actual_pinch_world_m"] = site.xpos.tolist()
        result["actual_pinch_rotation"] = site.xmat.reshape(3, 3).tolist()
        result["actual_eye_world_m"] = camera.xpos.tolist()
        result["camera_pose"] = {
            "origin_world_m": camera.xpos.tolist(),
            "rotation_world_from_camera": camera.xmat.reshape(3, 3).tolist(),
            "fovy_deg": float(model.camera(tray_vision.WRIST).fovy[0]),
            "convention": "MuJoCo camera x right, y up, -z forward",
        }
        result["sim_time_s"] = float(data.time)
        with mujoco.Renderer(model, height=args.height, width=args.width) as renderer:
            rgb, depth = capture(renderer, data, tray_vision.WRIST)
            result["rgb"] = f"seed_{seed}_wrist.png"
            result["depth"] = f"seed_{seed}_depth_m.npy"
            save_rgb(output / result["rgb"], rgb)
            np.save(output / result["depth"], depth, allow_pickle=False)
            renderer.update_scene(data, camera="overview")
            save_rgb(output / f"seed_{seed}_overview.png", renderer.render())
            if args.manual_grasp and result["success"]:
                if args.candidate_json is None:
                    raise ValueError("--manual-grasp requires --candidate-json")
                import bottles

                label, slot = args.manual_grasp.split(":")
                candidates = json.loads(args.candidate_json.read_text(encoding="utf-8"))
                candidate = next(item for item in candidates if item["slot"] == int(slot))
                gz = station.TABLE_Z + candidate["height_m"] - bottles.HEIGHT[label] + bottles.GRASP_Z[label]
                grasp = np.array([*candidate["center_xy_m"], gz])
                trial = result["manual_motion_diagnostic"] = {
                    "identity_source": "label and numbered slot manually specified after image inspection; no Qwen call",
                    "position_source": "saved wrist RGB-D candidate",
                    "candidate_file": str(args.candidate_json), "label": label,
                    "slot": int(slot), "grasp_world_m": grasp.tolist(), "success": False,
                    "place_target": "return to observed source position on table",
                }
                arm.forbidden -= arm.payloads
                try:
                    pre, grasp_axes = arm.pick(grasp, 0.)
                    arm.place(grasp, grasp[2] + .20, pre, grasp_axes, True)
                    trial["success"] = True
                except MotionFailure as exc:
                    trial["failure"] = str(exc)
                trial.update(two_sided_grasp=arm.pinch_verified, lift_verified=arm.lift_verified,
                             released=arm.released, retracted=arm.retracted,
                             final_sim_time_s=float(data.time))
                result["success"] = result["success"] and trial["success"]
                renderer.update_scene(data, camera="overview")
                save_rgb(output / f"seed_{seed}_after_manual_grasp.png", renderer.render())
        print(json.dumps(result, ensure_ascii=False), flush=True)
        write_json(output / "result.json", report)
    print(f"结果 {output / 'result.json'}", flush=True)
    return 0 if all(run["success"] for run in report["runs"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
