"""验收模块 1（视觉定位）和模块 2（UR5e 物理抓放）。"""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from project_env import PYTHON, project_environment


def save_rgb(path, frame):
    import cv2

    if not cv2.imwrite(str(path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)):
        raise OSError(f"无法保存 {path}")


def run(args, output, result):
    import cv2
    import mujoco as mj
    import numpy as np
    import station
    from arm_control import run_pick_place
    from arm_evaluation import PickPlaceEvaluation, box_state, vision_error
    from perception import perceive

    model = station.build_model()
    data = station.reset(model, args.seed)
    result["versions"] = {"mujoco": mj.__version__, "opencv": cv2.__version__, "numpy": np.__version__}
    result["initial_conditions_evaluation_only"] = {
        color: box_state(model, data, color) for color in ("red", "green", "blue")}
    target_truth = result["initial_conditions_evaluation_only"][args.target]

    with ExitStack() as stack:
        height, width = 480, 640
        renderer = stack.enter_context(mj.Renderer(model, height=height, width=width))

        def render(camera):
            renderer.update_scene(data, camera=camera)
            return renderer.render()

        camera = "pharmacy_camera"
        rgb = render(camera)
        save_rgb(output / "camera.png", rgb)
        observation, annotation = perceive(
            rgb, model, data, args.target, camera_name=camera, box_top_z=station.BOX_TOP_Z,
            box_height=2 * station.BOX_HALF_SIZE[2], roi_world=station.PICK_BOUNDS, base_body="base")
        save_rgb(output / "detected.png", annotation)
        result["perception"] = observation
        if not observation["ok"]:
            result["failure"] = observation["reason"]
            return
        error = vision_error(observation, target_truth)
        result["vision_evaluation_only"] = {
            **error, "limits": {"xy_mm": 5.0, "axis_deg": 8.0},
            "passed": error["xy_error_mm"] <= 5 and error["closing_axis_error_deg"] <= 8}
        print(f"相机识别 {args.target}，世界系抓取点 {observation['grasp_world_m']} m", flush=True)
        if args.vision_only:
            result["passed"] = result["vision_evaluation_only"]["passed"]
            if not result["passed"]:
                result["failure"] = "视觉定位误差超过本工位验收阈值"
            return

        viewer = None
        if args.view:
            import mujoco.viewer

            viewer = stack.enter_context(mujoco.viewer.launch_passive(model, data))
            with viewer.lock():
                viewer.cam.type = mj.mjtCamera.mjCAMERA_FIXED
                viewer.cam.fixedcamid = model.camera("overview").id
            viewer.sync()

        fps = 15
        video = None
        if args.video:
            video = cv2.VideoWriter(str(output / "pick_place.mp4"),
                                    cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
            if not video.isOpened():
                raise OSError("无法创建 MP4 视频")
            stack.callback(video.release)

        evaluate = PickPlaceEvaluation(model, data, args.target)
        start_clock, start_sim = time.monotonic(), float(data.time)
        last_stage = None
        next_view = next_video = start_sim
        lift_image_saved = False
        save_rgb(output / "overview_start.jpg", render("overview"))

        def observe(stage, m, d):
            nonlocal last_stage, next_view, next_video, lift_image_saved
            evaluate.observe(m, d)
            if stage != last_stage:
                result["timeline"].append({"stage": stage, "sim_s": round(float(d.time), 4)})
                print(f"{d.time:6.2f} s  {stage}", flush=True)
                last_stage = stage
            if not lift_image_saved and evaluate.max_held_rise >= .04:
                save_rgb(output / "lift.jpg", render("overview"))
                lift_image_saved = True
            if video is not None and d.time >= next_video:
                next_video += 1 / fps
                frame = cv2.cvtColor(render("overview"), cv2.COLOR_RGB2BGR)
                cv2.rectangle(frame, (0, 0), (width, 32), (25, 25, 25), -1)
                cv2.putText(frame, f"{args.target.upper()} | {stage} | {d.time - start_sim:.1f} s",
                            (10, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
                video.write(frame)
            if viewer is not None and d.time >= next_view:
                if not viewer.is_running():
                    raise InterruptedError("验收窗口已关闭，本轮提前结束")
                viewer.sync()
                next_view += 1 / 30
                remaining = start_clock + float(d.time) - start_sim - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)

        result["arm"] = run_pick_place(model, data, args.target, observation["grasp_world_m"],
                                       observation["close_yaw_world_rad"], on_step=observe)
        if result["arm"]["success"]:
            until = float(data.time) + .65
            while data.time < until:
                mj.mj_step(model, data)
                observe("settle_check", model, data)
        result["sim_duration_s"] = float(data.time) - start_sim
        result["physical_evaluation_only"] = evaluate.result()
        result["target_final_evaluation_only"] = box_state(model, data, args.target)
        save_rgb(output / "overview_final.jpg", render("overview"))
        result["passed"] = all((result["arm"]["success"], result["vision_evaluation_only"]["passed"],
                                result["physical_evaluation_only"]["passed"]))
        if not result["passed"]:
            result["failure"] = (result["arm"].get("failure_reason")
                                 or "视觉误差、双侧夹持抬升或松爪后的筐内停稳未通过")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=("red", "green", "blue"), default="blue", help="指定药盒")
    parser.add_argument("--seed", type=int, default=101, help="药盒位置与朝向随机种子，默认 101")
    parser.add_argument("--vision-only", action="store_true", help="只检查相机标注和抓取位姿")
    parser.add_argument("--view", action="store_true", help="打开 MuJoCo 桌面窗口，按实时速度播放抓放")
    parser.add_argument("--video", action="store_true", help="在本轮目录录制完整抓放 MP4")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed 必须为非负整数")
    if args.vision_only and (args.video or args.view):
        parser.error("单帧视觉模式直接输出 camera.png 和 detected.png；查看动作时请去掉 --vision-only")

    use_project_environment()
    result = record_run(args)
    return 0 if result["passed"] else 1


def use_project_environment():
    env = project_environment(installing=False)
    env.setdefault("MUJOCO_GL", "egl")
    if not PYTHON.is_file():
        raise RuntimeError(f"缺少移动盘环境 {PYTHON}，请先执行 python3 project_env.py setup")
    if Path(sys.prefix).resolve() != PYTHON.parents[1].resolve():
        os.execve(str(PYTHON), [str(PYTHON), "-B", str(Path(sys.argv[0]).resolve()), *sys.argv[1:]], env)
    os.environ.update(env)

def new_run_directory(suffix, *, category="pick_place"):
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    parent = (ROOT / "output" / category).resolve()
    if not parent.is_relative_to(ROOT):
        raise ValueError(f"运行目录指向项目外 {parent}")
    parent.mkdir(parents=True, exist_ok=True)
    if parent.stat().st_dev != ROOT.stat().st_dev:
        raise ValueError(f"运行目录不在项目移动卷 {parent}")
    output = parent / f"{timestamp}_{suffix}"
    output.mkdir()
    return output


def record_run(args):
    output = new_run_directory(f"{args.target}_{args.seed}")
    result = {"mode": "vision" if args.vision_only else "pick_place", "seed": args.seed,
              "target": args.target, "manual_interventions": None if args.view else 0, "grasp_assist": False,
              "target_pose_source": "pharmacy_camera_rgb", "basket": "fixed_workcell",
              "output": str(output.relative_to(ROOT)), "passed": False, "timeline": []}
    print(f"本轮记录 {output}", flush=True)
    try:
        run(args, output, result)
    except Exception as exc:
        result["failure"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        path = output / "result.json"
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8")
        print(f"{'通过' if result['passed'] else '未通过'}  {path}", flush=True)
    return result


if __name__ == "__main__":
    sys.exit(main())
