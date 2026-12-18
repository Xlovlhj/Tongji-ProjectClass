"""验证真实工位 RGB 图的三类定位，以及缺失、重名和遮挡时拒绝抓取。"""

import argparse
import json
from pathlib import Path

from run_pick_place import ROOT, save_rgb, use_project_environment


def run(output):
    import mujoco
    import numpy as np

    from arm_evaluation import box_state, vision_error
    from perception import perceive
    import station

    model = station.build_model()
    seeds = [101, *range(1, 11)]
    cases = []

    def evaluate(rgb, data, target, seed, expected, name, fixture, keep_frame):
        observation, annotated = perceive(
            rgb, model, data, target, camera_name="pharmacy_camera",
            box_top_z=station.BOX_TOP_Z, box_height=2 * station.BOX_HALF_SIZE[2],
            roi_world=station.PICK_BOUNDS, base_body="base")
        case = {"case": name, "seed": seed, "target": target, "fixture": fixture,
                "expected": expected, "perception": observation}
        passed = observation["reason"] == expected and observation["ok"] == (expected == "ok")
        if expected == "ok" and observation["ok"]:
            errors = vision_error(observation, box_state(model, data, target))
            case["evaluation_only"] = errors
            passed &= errors["xy_error_mm"] <= 5 and errors["closing_axis_error_deg"] <= 8
        elif expected != "ok":
            passed &= "grasp_world_m" not in observation
        case["passed"] = passed
        if output and keep_frame:
            for suffix, image in (("rgb", rgb), ("detected", annotated)):
                filename = f"{name}_{suffix}.png"
                save_rgb(output / filename, image)
                case[suffix] = filename
        cases.append(case)

    with mujoco.Renderer(model, height=480, width=640) as renderer:
        for seed in seeds:
            data = station.reset(model, seed)
            renderer.update_scene(data, camera="pharmacy_camera")
            rgb = renderer.render()
            for target in station.COLORS:
                evaluate(rgb, data, target, seed, "ok", f"seed{seed}_{target}",
                         "正常工位；随机分配三色药盒位置和朝向。", seed == seeds[0])

        data = station.reset(model, seeds[0])
        red, blue = model.geom("label_red"), model.geom("label_blue")
        original_red = red.rgba.copy()
        original_blue = blue.rgba.copy()

        red.rgba[:] = [.72, .72, .72, 1]
        renderer.update_scene(data, camera="pharmacy_camera")
        evaluate(renderer.render(), data, "red", seeds[0], "target_not_found", "missing_red",
                 "在渲染前将红色标替换为中性色，保留药盒本体与其他两类药盒。", True)

        red.rgba[:] = original_red
        blue.rgba[:] = original_red
        renderer.update_scene(data, camera="pharmacy_camera")
        evaluate(renderer.render(), data, "red", seeds[0], "ambiguous_target", "two_red",
                 "将另一个盒子的蓝色标改为与红色标相同的 RGB，使画面中有两个红色候选。", True)

        blue.rgba[:] = original_blue
        renderer.update_scene(data, camera="pharmacy_camera")
        # The marker transform is used solely to build the test obstruction.
        # The detector sees only the resulting RGB image and fixed calibration.
        scene = renderer.scene
        label = data.geom("label_red")
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX,
                            np.array([.018, .014, .003]), label.xpos + [0, 0, .01],
                            label.xmat, np.array([.4, .4, .4, 1], dtype=np.float32))
        scene.ngeom += 1
        evaluate(renderer.render(), data, "red", seeds[0], "occluded_or_invalid_shape",
                 "occluded_red", "在红色标上方渲染 36 × 28 mm 灰色遮挡板，遮住色标中心。", True)

    positives = [entry for entry in cases if entry["expected"] == "ok"]
    measured = [entry["evaluation_only"] for entry in positives if "evaluation_only" in entry]
    result = {
        "passed": all(entry["passed"] for entry in cases), "positive_seeds": seeds,
        "camera": "pharmacy_camera", "image_width_height": [640, 480],
        "limits": {"xy_mm": 5, "axis_deg": 8},
        "positives_passed": sum(entry["passed"] for entry in positives),
        "positives_total": len(positives),
        "negatives_passed": sum(entry["passed"] for entry in cases if entry["expected"] != "ok"),
        "negatives_total": len(cases) - len(positives),
        "max_xy_mm": max((e["xy_error_mm"] for e in measured), default=None),
        "max_axis_deg": max((e["closing_axis_error_deg"] for e in measured), default=None),
        "cases": cases,
    }
    if output:
        (output / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"正例 {result['positives_passed']}/{len(positives)}，"
          f"反例 {result['negatives_passed']}/{result['negatives_total']}。")
    if measured:
        print(f"最大位置误差 {result['max_xy_mm']:.3f} mm，最大短轴误差 {result['max_axis_deg']:.3f}°。")
    if output:
        print(output / "result.json")
    return 0 if result["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="保存图像与 JSON 的新目录，位于 output/pick_place/ 内")
    args = parser.parse_args()
    use_project_environment()
    output = None
    if args.output:
        output = (ROOT / args.output).resolve()
        parent = ROOT / "output" / "pick_place"
        if parent not in output.parents or output.exists():
            parser.error("请指定 output/pick_place/ 内尚未创建的子目录")
        output.mkdir(parents=True)
    return run(output)


if __name__ == "__main__":
    raise SystemExit(main())
