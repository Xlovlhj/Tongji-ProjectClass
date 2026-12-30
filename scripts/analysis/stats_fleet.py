"""复核双狗联调样例。读取原始事件、轨迹和夹爪记录，不启动仿真。"""
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from run_pick_place import use_project_environment

RUNS = ("20261225T032448_435550Z_fleet_101", "20261225T032537_122119Z_fleet_101",
        "20261225T032801_530325Z_fleet_101", "20261225T033043_450645Z_fleet_101")
FIG = ROOT / "logs/lab_journal/assets/2026-12-25_fleet-timeline.png"


def check(name):
    folder = ROOT / "output/fleet" / name
    data = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    assert data["seed"] == 101 and not data["error"]
    with (folder / "trajectory.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) % 2 == 0
    minimum = math.inf
    overlap = 0
    for a, b in zip(rows[::2], rows[1::2]):
        assert (a["dog"], b["dog"]) == ("A", "B") and a["sim_s"] == b["sim_s"]
        minimum = min(minimum, math.hypot(*(float(a[k])-float(b[k])
                                             for k in ("eval_true_x","eval_true_y"))))
        overlap += all(d["phase"] == "outbound" and float(d["speed"]) > .06 for d in (a,b))
    assert math.isclose(minimum, data["min_trunk_distance_m"])
    print(name, f"机身原点最近 {minimum:.3f} m，同步载药运动 10 Hz 抽样 {overlap/10:.1f} s")
    for job in data["orders"]:
        assert job["gate"]["state"] == "RELEASED" and job["returned"] and job["delivered"]
        for arm in (job["arm"], job["unload"]):
            assert arm["success"] and arm["lift_verified"] and arm["two_sided_grasp"]
        camera = job["unload"]["cabinet_view"]["candidates"]
        assert len(camera) == 1 and camera[0]["label"] == job["target"]
        times = [job[key] for key in ("requested_s","released_s","arrival_s","delivered_s","parked_s")]
        assert sorted(times) == times
        print(job["dog"],job["target"],job["bed"],*[f"{t:.3f}" for t in times],
              f"上柜估计偏差 {math.hypot(*camera[0]['center_xy_m'])*1000:.2f} mm")
    return data


def timeline(data):
    from PIL import Image, ImageDraw, ImageFont
    image = Image.new("RGB", (1400, 386), "white")
    draw = ImageDraw.Draw(image)
    ink = "#18334a"
    def label(x, y, text, size=23, anchor="lm"):
        font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                                  size, index=2)
        draw.text((x,y), text, font=font, anchor=anchor, fill=ink)
    def x(t):
        return round(170 + t*3.55)
    colors = ["#d4dce5", "#4368b4", "#087f74", "#b06031", "#69539c"]
    label(36,42,"两只 Go1 的实际配送时间线", 34)
    for i, text in enumerate(("等候", "进站与装药", "载药行走与停靠", "床边卸药", "空载返航")):
        left = 40 + i*262
        draw.rectangle((left,89,left+31,110), fill=colors[i])
        label(left+46,97,text)
    for t in range(0,331,30):
        draw.line((x(t),142,x(t),315), fill="#ccd5df", width=2)
        label(x(t),338,str(t),20,"mm")
    label(34,339,"仿真秒",21)
    for i, job in enumerate(data["orders"]):
        dog = job["dog"]
        def event(prefix):
            return next(item["t"] for item in data["events"]
                        if item["dog"] == dog and item["message"].startswith(prefix))
        y = 186+i*86
        label(34,y,dog+" · "+job["bed"][-1]+" 号床",24)
        spans = [(job["requested_s"], 0), (event("前往药房"), 1), (job["released_s"], 2)]
        if i:
            spans.extend([(event("在 H 点"),0), (event("获准通过"),2)])
        spans.extend([(job["arrival_s"],3), (job["delivered_s"],0),
                      (event("已取得返航"),4), (job["parked_s"],0)])
        for (start, color), (end, _) in zip(spans, spans[1:]):
            draw.rectangle((x(start),y-22,x(end),y+22), fill=colors[color])
    image.save(FIG)


if __name__ == "__main__":
    use_project_environment()
    runs = [check(name) for name in RUNS]
    timeline(runs[-1])
