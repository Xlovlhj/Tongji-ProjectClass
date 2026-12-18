"""复验交接筐 RGB-D 对正确药盒及拒绝用例的判定。"""

import json
import math

from run_pick_place import new_run_directory, save_rgb, use_project_environment


def main():
    use_project_environment()
    import cv2
    import mujoco
    import numpy as np
    import handoff_station
    from basket_vision import CAMERA, classify_frame

    output = new_run_directory("basket_rgbd", category="handoff")
    model = handoff_station.build_model()
    # Isolated camera fixtures. Positions are initial conditions, in basket
    # coordinates. No test pose or object ID is passed to the frame classifier.
    cases = [
        ("blue", "blue", {"blue": (0., 0., .020, .4)}, "correct_box"),
        ("green", "green", {"green": (.012, -.008, .020, -.9)}, "correct_box"),
        ("red", "red", {"red": (-.015, .003, .020, .8)}, "correct_box"),
        ("empty", "red", {}, "empty_basket"),
        ("wrong", "red", {"green": (0., 0., .020, 0.)}, "wrong_box"),
        ("rim", "blue", {"blue": (.09, 0., .082, 0.)}, "on_rim_or_outside"),
        ("elevated", "blue", {"blue": (0., 0., .065, .5)}, "incorrect_depth"),
        ("two", "blue", {"red": (0., .033, .020, 0.), "blue": (0., -.033, .020, 0.)}, "multiple_boxes"),
        ("obscured_label", "blue", {"blue": (0., 0., .020, 0.)}, "occluded_or_uncertain"),
        ("depth_dropout", "blue", {"blue": (0., 0., .020, 0.)}, "occluded_or_uncertain"),
    ]
    results = []
    blue_marker = model.geom("label_blue").rgba
    blue_rgba = blue_marker.copy()
    with mujoco.Renderer(model, height=480, width=640) as renderer:
        for name, target, poses, expected in cases:
            data = handoff_station.reset(model, 101)
            blue_marker[:] = [.7, .7, .7, 1.] if name == "obscured_label" else blue_rgba
            basket = data.body("basket")
            for color, (x, y, z, yaw) in poses.items():
                joint = data.joint(f"box_{color}_joint")
                joint.qpos[:3] = basket.xpos + basket.xmat.reshape(3, 3) @ [x, y, z]
                mujoco.mju_mulQuat(joint.qpos[3:], basket.xquat,
                                  np.array([math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)]))
                joint.qvel[:] = 0.
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=CAMERA)
            rgb = renderer.render()
            renderer.enable_depth_rendering()
            depth = renderer.render()
            renderer.disable_depth_rendering()
            if name == "depth_dropout":
                depth[190:275, 215:245] = np.nan
            obs, annotated = classify_frame(model, data, target, rgb, depth)
            passed = (obs["reason"] == expected and obs["ok"] == (expected == "correct_box"))
            if obs["ok"]:
                passed = passed and obs["label"] == target
            save_rgb(output / f"{name}.png", annotated)
            # Millimetres; 0 encodes an invalid sample.
            mm = np.nan_to_num(depth, nan=0., posinf=0., neginf=0.) * 1000
            if not cv2.imwrite(str(output / f"{name}_depth_mm.png"), np.clip(mm, 0, 65535).astype(np.uint16)):
                raise OSError(f"无法保存 {name} 的深度图")
            results.append({"case": name, "expected": expected, "passed": passed,
                            "setup_basket_xyz_m_yaw_rad": poses, "observation": obs})
            print(f"{name}: {obs['reason']}  {'通过' if passed else '未通过'}")
    report = {"passed": all(case["passed"] for case in results), "camera": CAMERA,
              "depth_png_unit": "mm; zero is missing", "cases": results}
    path = output / "result.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
