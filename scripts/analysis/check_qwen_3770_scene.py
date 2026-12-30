"""Reset the original ward and stop at the wrist exposure, completely offline."""
from contextlib import ExitStack
import math
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from run_pick_place import new_run_directory, use_project_environment


def draw_errors(out, rows):
    from PIL import Image, ImageDraw, ImageFont
    canvas = Image.new("RGB", (1260, 620), "white")
    pen = ImageDraw.Draw(canvas)
    ink, blue, orange = "#142C40", "#147991", "#BB581C"

    def text(x, y, label, size=24, color=ink, anchor="lm"):
        font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", size, index=2)
        pen.text((x, y), label, font=font, fill=color, anchor=anchor)

    text(42, 54, "第 6 轮重建    五个候选中心与仿真物体的平面距离", 36)
    text(42, 117, "原图检测中心", 25, blue)
    text(258, 117, "新图检测中心", 25, orange)
    text(1172, 117, "单位为毫米，数值越小表示定位越准", 23, ink, "rm")
    scale = max(.25, max(max(row["archived_error_mm"], row["error_mm"]) for row in rows))
    for tick in range(6):
        x = 220 + tick*170
        pen.line((x, 154, x, 540), "#D5E0E9", 2)
        text(x, 570, f"{scale*tick/5:.2f}", 22, ink, "mm")
    labels = {"syrup":"糖浆瓶", "jar":"带盖罐", "tablets":"片剂瓶", "carton":"纸盒", "drops":"滴眼液瓶"}
    for i, row in enumerate(rows):
        y = 193 + i*77
        text(42, y, f"{i+1}  {labels[row['expected']]}")
        for field, color, shift in (("archived_error_mm", blue, -15), ("error_mm", orange, 15)):
            value = row[field]
            x = 220 + 850*value/scale
            pen.rectangle((220, y+shift-9, x, y+shift+9), fill=color)
            text(x+12, y+shift, f"{value:.3f}", 21, color)
    canvas.save(out/"geometry.png")


def main():
    use_project_environment()
    import cv2
    import dual_mission
    from dual_vision import numbered_input
    from analyze_d2_trials import read, sha
    from run_d2_trials import store
    from replay_qwen_3770 import ORDER, SOURCE, verify_input
    from qwen_select import Selector, parse_order

    cv2.setNumThreads(1)
    archived, original, objects, truth = verify_input()
    out = new_run_directory("3770_scene", category="qwen_replay")
    print(out.relative_to(ROOT), flush=True)
    record = dict(seed=3770, api_calls=0, evaluation_only=True,
                  reference=str(SOURCE.relative_to(ROOT)), reference_sha256=sha(SOURCE/"qwen_input.jpg"))
    target, bed = parse_order(ORDER)
    args = SimpleNamespace(seed=3770, colors=["white"]*3, distractors=2, target=target, bed=bed,
                           instruction=ORDER, web=False, view=False, video=False, handoff_only=False,
                           gait="pretrained", speed=1.)

    class ExposureComplete(Exception):
        pass

    class OfflineCamera(Selector):
        def choose(self, rgb, depth, calibration):
            view, ordered = numbered_input(rgb, depth, calibration)
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(view, cv2.COLOR_RGB2BGR),
                                   [cv2.IMWRITE_JPEG_QUALITY, 94])
            if not ok or len(ordered) != len(original):
                raise ValueError("无法重建 5 个候选物的腕部图")
            (out/"qwen_input.jpg").write_bytes(buf.tobytes())
            record.update(image_sha256=sha(out/"qwen_input.jpg"), identical=buf.tobytes()==archived,
                          sim_s=round(calibration["stamp_s"], 4), candidates=ordered)
            raise ExposureComplete

    args.qwen_selector = OfflineCamera(args, None)
    with ExitStack() as stack:
        sim = dual_mission.Session(args, out, {}, stack)
        try:
            sim.load()
        except ExposureComplete:
            pass
        # Read ground truth only after the final exposure; never pass it to the selector.
        names = {"syrup":"box_green", "jar":"sample_jar", "tablets":"box_red",
                 "carton":"small_carton", "drops":"box_blue"}
        xy = {k: sim.d.body(v).xpos[:2].tolist() for k, v in names.items()}
        record["events"] = sim.r["events"]
        record["centers"] = []
        for pos, (obj, label, old, new) in enumerate(zip(objects, truth, original, record["candidates"]), 1):
            coords = new["center_xy_m"]
            distances = sorted((math.dist(coords, v)*1000, k) for k, v in xy.items())
            record["centers"].append(dict(slot=pos, expected=obj, label=label, nearest=distances[0][1],
                xy_m=xy[obj], error_mm=math.dist(coords, xy[obj])*1000, second_mm=distances[1][0],
                archived_error_mm=math.dist(old["center_xy_m"], xy[obj])*1000,
                archived_delta_mm=math.dist(old["center_xy_m"], coords)*1000))
    record["same_events"] = record["events"] == read(SOURCE/"result.json")["events"]
    record["same_order"] = all(row["expected"] == row["nearest"] for row in record["centers"])
    record["same_calibration"] = read(out/"pickup_rgb.json") == read(SOURCE/"pickup_rgb.json")
    record["mean_rgb_abs_diff_255"] = float(cv2.absdiff(cv2.imread(str(SOURCE/"pickup_rgb.png")),
                                                        cv2.imread(str(out/"pickup_rgb.png"))).mean())
    record["previous_captures"] = []
    for folder in sorted(SOURCE.parent.glob("*_3770_BED_02")):
        q = read(folder/"qwen_decision.json")
        record["previous_captures"].append(dict(source=str(folder.relative_to(ROOT)),
            same_image=(folder/"qwen_input.jpg").read_bytes()==archived, model=q["model"],
            instruction=q["instruction"], status=q["status"], tokens=q.get("tokens"),
            elapsed_s=q.get("elapsed_s"), decision=q.get("decision")))
    store(out/"scene_check.json", record)
    draw_errors(out, record["centers"])
    print({k: record[k] for k in ("identical", "sim_s", "same_events", "same_order")})


if __name__ == "__main__":
    main()
