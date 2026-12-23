"""保存斜视背筐 RGB-D 验收证据；物体真值仅用于构造测试摆放。"""
import os
from types import SimpleNamespace

from run_pick_place import new_run_directory, save_rgb, use_project_environment


def main():
    use_project_environment()
    os.environ.setdefault("MUJOCO_GL", "egl")
    import cv2
    import mujoco as mj
    import numpy as np
    import bottles
    import cargo_vision
    import dispensary
    from run_handoff import write_json
    from visual_loading import capture

    output = new_run_directory("cargo_oblique", category="environment_check")
    model = dispensary.build_spec().compile()
    fovy = float(model.camera("basket_camera").fovy[0])
    cases = [("empty", {}, "green", "empty_basket")]
    cases += [(label, {label: [0., 0., .001]}, label, "correct_box") for label in bottles.COLORS]
    cases += [("two", {"red": [.056, 0., 0.], "blue": [-.056, 0., 0.]}, "red", "multiple_bottles"),
              ("occlusion", {"green": [.04, 0., 0.], "blue": [-.04, 0., 0.]}, "green", "multiple_bottles"),
              ("dropout", {"green": [0., 0., .001]}, "green", "occluded_or_uncertain"),
              ("qwen_gray", {"green": [0., 0., .001]}, "green", "tracked_transfer")]
    report = dict(source="RGB-D and visible fiducials only", manual_interventions=0,
                  fixture="Simulator poses only construct bottle placements; no API requests", cases={})
    with mj.Renderer(model, height=480, width=640) as renderer:
        for name, placements, target, expected in cases:
            data = dispensary.reset(model, 101)
            basket = data.body("basket")
            for label, point in placements.items():
                joint = data.joint("box_"+label+"_joint")
                joint.qpos[:3] = basket.xpos + basket.xmat.reshape(3, 3) @ point
                joint.qpos[3:] = basket.xquat
                joint.qvel[:] = 0.
            mj.mj_forward(model, data)
            rgb, depth = capture(renderer, data, "basket_camera")
            selector = None
            if name == "dropout":
                depth[170:260, 285:355] = np.nan
            if name == "qwen_gray":
                rgb = cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
                selector = SimpleNamespace(confirmed_label=target, removal_ok=True,
                                           picked=dict(height_m=bottles.HEIGHT[target]))
            obs, marked = cargo_vision.observe(rgb, depth, target, fovy=fovy, selector=selector)
            save_rgb(output / (name+"_rgb.png"), rgb)
            save_rgb(output / (name+".png"), marked)
            np.save(output / (name+"_depth_m.npy"), depth, allow_pickle=False)
            report["cases"][name] = dict(expected=expected, observation=obs,
                                         passed=obs["reason"] == expected)
            print(name, obs["reason"], flush=True)
    report["passed"] = all(case["passed"] for case in report["cases"].values())
    write_json(output / "result.json", report)
    print(output / "result.json", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
