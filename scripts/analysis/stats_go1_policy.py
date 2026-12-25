"""Recheck the archived 25 December policy trials and render the contact plot."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from run_pick_place import use_project_environment

RUN = ROOT / "output/go1_policy/20261225T014335_572074Z_pretrained_101_BED_02"
FIRST = ROOT / "output/go1_policy/20261225T013821_500019Z_pretrained_101_BED_02"
BENCH = ROOT / "output/go1/20261225T014421_617779Z_carrier/result.json"
FIG = ROOT / "logs/lab_journal/assets/2026-12-25_go1-contact.png"
PROGRESS = FIG.with_name("2026-12-25_go1-progress.png")
FONT = os.environ.get("GO1_PLOT_FONT", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")


def draw_progress(trials):
    """Keep the timeout trace intact and end the successful trace at arrival."""
    from PIL import Image, ImageDraw, ImageFont
    image = Image.new("RGB", (1320, 612), "white")
    pen = ImageDraw.Draw(image)
    ink, gray, brick, teal = "#222129", "#535868", "#882E42", "#006963"

    def text(x, y, msg, size=24, anchor="lm", color=ink):
        pen.text((x, y), msg, font=ImageFont.truetype(FONT, size, index=2),
                 fill=color, anchor=anchor)

    def xy(t, distance):
        return (round(105 + t * 8.4), round(510 - distance * 32))

    text(42, 45, "同一张配送单，两次导航的剩余直线距离", 35)
    text(42, 94, "SLAM 估计距离（米）", 22, color=gray)
    for meter in range(0, 13, 2):
        x, y = xy(0, meter)
        pen.line((x, y, xy(135, meter)[0], y), fill="#DBE2E2", width=2)
        text(x-22, y, str(meter), 21, "rm", gray)
    for sec in range(0, 136, 15):
        x, y = xy(sec, 0)
        text(x, y+28, str(sec), 21, "mm", gray)
    text(672, 580, "放行后的仿真时间（秒）", 24, "mm", gray)
    for trial, color in zip(trials, (brick, teal)):
        points = [xy(n["t"] - trial["handoff_s"], n["dist"]) for n in trial["navigation"]]
        pen.line(points, fill=color, width=5, joint="curve")
        x, y = points[-1]
        pen.ellipse((x-7, y-7, x+7, y+7), fill=color)
        remaining = trial["navigation"][-1]["dist"]
        if trial["passed"]:
            text(x+23, y-23, f"调整后  {trial['sim_s']-trial['handoff_s']:.1f} 秒送达，距目标 {remaining*100:.2f} cm", 25, color=color)
        else:
            text(x-12, y+36, f"首轮  135 秒超时，距目标 {remaining:.2f} m", 25, "rm", color)
    PROGRESS.parent.mkdir(exist_ok=True)
    image.save(PROGRESS)


def draw(rows):
    from PIL import Image, ImageDraw, ImageFont
    image = Image.new("RGB", (1320, 490), "white")
    ink = "#222129"
    pen = ImageDraw.Draw(image)
    def text(x, y, msg, size=24, anchor="lm"):
        font = ImageFont.truetype(FONT, size, index=2)
        pen.text((x, y), msg, fill=ink, font=font, anchor=anchor)
    text(40, 44, "Go1 载药直行时的足地接触", 34)
    text(40, 96, "仿真时刻 67.21 s 至 68.61 s    ·    每 2 ms 记录一次    ·    深绿色为触地，浅灰色为离地")
    for i, (label, key) in enumerate(zip(("右前脚","左后脚","左前脚","右后脚"), ("FR","RL","FL","RR"))):
        y = 146+i*57+(14 if i>1 else 0)
        text(40, y+19, label)
        for t, row in enumerate(rows):
            x = int(150+t*1.6)
            pen.rectangle((x, y, int(150+(t+1)*1.6)-1, y+37),
                          fill="#006963" if int(row[key+"_contact"]) else "#E6EAEC")
    for i in range(8):
        text(150+160*i, 405, f"{i*.2:.1f}", 21, "mm")
    text(710, 453, "片段内的仿真时间（秒）", 23, "mm")
    FIG.parent.mkdir(exist_ok=True)
    image.save(FIG)


def main():
    trials = []
    for folder in (FIRST, RUN):
        r = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        trials.append(r)
        assert r["api_calls"] == 0 and r["gait"]["mode"] == "pretrained"
        assert hashlib.sha256((ROOT / r["gait"]["file"]).read_bytes()).hexdigest() == r["gait"]["sha256"]
        with (folder / "gait.csv").open() as f:
            log = list(csv.DictReader(f))
        count = r["gait"]["inferences"]
        assert len(log) == count*10 and len(r["checks"]) == sum(c["ok"] for c in r["checks"])
        assert all(abs(float(t["FR_calf_target_rad"])+1.8-.5*float(t["FR_calf_action"]))<1e-6 for t in log)
        print(folder.name, r["seed"], r["failure"], len(log), count, len(r["checks"]), r["collision"])
        print("nav tilt peak (degrees)", math.degrees(max(float(t["body_tilt_rad"]) for t in log)))
        print("final distance (m)", r["navigation"][-1]["dist"])
        print("right knee RMSE (rad)", math.sqrt(mean((float(t["FR_calf_target_rad"])-float(t["FR_calf_actual_rad"]))**2 for t in log)))
        if not r["passed"]:
            print("mean requested speed s30-40",mean(float(t["v_cmd_mps"]) for t in log if 30<=float(t["sim_s"])<40))
            continue
        clip = r["clip"]
        rows = [t for t in log if clip["start_sim_s"] <= float(t["sim_s"]) < clip["end_exclusive_sim_s"]]
        contacts = ["".join(t[leg+"_contact"] for leg in ("FR","FL","RR","RL")) for t in rows]
        stamps = [float(rows[i]["sim_s"]) for i in range(1,len(rows))
                  if contacts[i][0]=="1" and contacts[i-1][0]=="0"]
        print("diagonal support", sum(p in {"1001","0110"} for p in contacts), len(rows))
        print("right forefoot periods", [round(b-a,3) for a,b in zip(stamps, stamps[1:])])
        print("elapsed", r["sim_s"]-r["timing"]["start_sim_s"], "navigation", r["sim_s"]-r["handoff_s"])
        draw(rows)
    assert not trials[0]["passed"] and trials[1]["passed"]
    assert trials[0]["seed"] == trials[1]["seed"] == 101
    assert trials[0]["qwen"]["decision"] == trials[1]["qwen"]["decision"]
    draw_progress(trials)
    data = json.loads(BENCH.read_text(encoding="utf-8"))
    assert len(data)==len({(a["target"],a["bed"]) for a in data})==6
    assert all(a["preloaded"] and a["gait"]["mode"]=="pretrained" for a in data)
    print("seeds", {a["seed"] for a in data}, "passed", sum(a["passed"] for a in data))
    for key, scale in [("elapsed_s",1), ("stop_distance_m",100), ("max_tilt_deg",1),
                       ("max_bottle_tilt_deg",1), ("max_bottle_shift_m",1000)]:
        v = [a[key]*scale for a in data]
        print(key, "mean sd min max without_max", [round(x,3) for x in
             (mean(v), stdev(v), min(v), max(v), mean(sorted(v)[:-1]))])
        print("by condition", [round(x,2) for x in v])
    print("inferences",sum(x["gait"]["inferences"] for x in data))


if __name__ == "__main__":
    use_project_environment()
    main()
