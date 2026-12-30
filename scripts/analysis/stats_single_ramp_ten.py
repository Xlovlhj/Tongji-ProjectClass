"""Offline audit of ten single-Go1 missions, including independent 2 ms scoring."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics as st
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from run_pick_place import use_project_environment

if __name__ == "__main__":
    use_project_environment()

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from analyze_d2_trials import audit, csvout, read, rows_for, sha

BASE = ROOT / "output/dual_benchmark/20261225T023919_535365Z_D2_ten"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def describe(values):
    a = [v for v in values if v is not None]
    if not a:
        return dict(n=0)
    return dict(n=len(a), mean=st.mean(a), sd=st.stdev(a) if len(a)>1 else None,
                min=min(a), max=max(a), without_highest=st.mean(sorted(a)[:-1]) if len(a)>1 else None)


def paired(deltas):
    info = describe(deltas)
    info["faster"] = sum(x < -1e-6 for x in deltas)
    info["slower"] = sum(x > 1e-6 for x in deltas)
    if len(deltas)>1 and info["sd"]:
        dz = info["mean"]/info["sd"]
        # Two-sided Student t, alpha = .05, df = n - 1. At most ten pairs.
        critical = [None, 12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262]
        t = dz * math.sqrt(len(deltas))
        info.update(t=t, df=len(deltas)-1, dz=dz, significant=abs(t)>critical[len(deltas)-1])
    return info


def check_motion(folder, row, raw):
    """Truth is recorded only after integration. Never derive a control from this."""
    progress = folder / "motion_eval.csv"
    if not row["started"]:
        assert len(progress.read_text().splitlines()) == 1
        return {}
    g = raw["gait"]
    assert (g["mode"],g["policy_dt_s"],g["accel_mps2"],g["brake_mps2"],
            g["yaw_accel_rad_s2"]) == ("pretrained",.02,.85,1.25,3.)
    assert g["sha256"] == sha(ROOT/g["file"])
    a = np.loadtxt(progress, delimiter=",", skiprows=1, ndmin=2)
    assert a.shape[1] == 11 and np.isfinite(a).all()
    assert len(a) == round(row["nav"]/.002) and g["inferences"] == math.ceil(len(a)/10)
    np.testing.assert_allclose(np.diff(a[:,0]), .002, atol=1e-8)
    assert abs(a[-1,0]-row["end"]) < 1e-6
    vel = a[::10,1:3]
    dv, dw = np.diff(vel,axis=0,prepend=np.zeros((1,2))).T
    extra = (dv>.0170001) | (dv<-.0250001) | (np.abs(dw)>.0600001)
    # A protection stop may go to zero immediately. Keep these visible.
    assert not np.any(extra & np.any(vel!=0., axis=1))
    x, y, z, tilt = a[:,7:].T
    dist = math.dist(a[-1,5:7], raw["goals"][raw["bed"]])
    # The bottle origin is its underside. Report bounds and inclination
    # separately so a tilted bottle cannot silently pass as an ejection.
    outside = (np.abs(x)>.111) | (np.abs(y)>.086) | (z>.064) | (z<-.005)
    with (folder/"trajectory.csv").open(encoding="utf8") as f:
        trajectory = list(csv.DictReader(f))
    assert len(trajectory)==len(raw["navigation"])
    if row["arrived"]:
        assert raw["gate"]["state"] == "RELEASED" and row["stationary"] >= .79999
        assert all(float(t["goal_distance"])<=.22 and float(t["speed"])<=.04
                   and float(t["omega"])<=.1 for t in trajectory[-9:])
        assert raw["checks"][-1]["ok"] and not row["contact"]
    return dict(steps=len(a), inferences=g["inferences"], peak_acc_step=float(dv.max()),
                peak_brake_step=float(-dv.min()), peak_turn_step=float(np.abs(dw).max()),
                to_zero_exceptions=int(extra.sum()), max_xy_mm=float(1000*np.hypot(x,y).max()),
                max_z_mm=float(1000*np.abs(z).max()), outside_steps=int(outside.sum()),
                max_tilt_deg=math.degrees(float(tilt.max())), end_true_cm=100*dist,
                actual_vx_step=float(np.max(np.abs(np.diff(a[::10,3])))),
                actual_wz_step=float(np.max(np.abs(np.diff(a[::10,4])))))


def score(root, interim):
    protocol = read(root/"protocol.json")
    assert protocol["trials"] == read(BASE/"protocol.json")["trials"]
    old = read(BASE/"汇总分析/metrics.json")["trials"]
    prior = {p["id"]: folder for p, _, folder, _ in rows_for(BASE)}
    rows = audit(root, complete=not interim)
    combined, evidence, appendix = [], [], []
    for row, (spec, rec, folder, raw) in zip(rows, rows_for(root)):
        i = spec["id"]
        previous = old[i-1]
        assert row["seed"] == previous["seed"] and row["order"] == previous["order"]
        assert raw["gait_requested"] == "pretrained" and rec["passed"]==raw["passed"]
        init = read(folder/"initial_eval.json")
        assert init["evaluation_only"] and abs(init["sim_s"]-.4)<1e-6
        motion = check_motion(folder, row, raw)
        picked = int(row["chosen_ok"] and row["grasp_ok"])
        loaded = int(picked and row["loaded"] and row["started"])
        success = int(row["passed"] and loaded and not motion["outside_steps"] and motion["end_true_cm"]<=22)
        paired_nav = row["nav"]-previous["nav"] if success and previous["passed"] else None
        same = sha(folder/"qwen_input.jpg")==sha(prior[i]/"qwen_input.jpg")
        reason = row["reason"] or ("EVAL_CHECK" if not success else "")
        combined.append(dict(**row, **motion, picked=picked, correct_load=loaded, success=success,
                             same_image=same, previous_success=previous["passed"],
                             previous_nav=previous["nav"], delta_nav=paired_nav, fail=reason))
        evidence.append([i,row["seed"],int(same),previous["slot"],row["slot"],previous["passed"],success,
                         previous["nav"],row["nav"],paired_nav,sha(folder/"initial_eval.json"),
                         sha(folder/"motion_eval.csv")])
        target = raw["goals"][raw["bed"]]
        appendix.append([i,row["seed"],row["med"],row["bed"],*init["target_world_xyz_m"],
                         init["target_world_yaw_rad"],*target,row["cart_x"],row["cart_y"],row["stand_x"],
                         row["stand_y"],row["chosen_ok"],picked,loaded,row["started"],row["arrived"],success,
                         row["arm"],row["nav"],row["total"],row["request"],row["contact"],row["interventions"],
                         row["last"],reason,row["run_id"]])
    out = root/"汇总分析"
    csvout(out/"09_附录B单狗十轮记录.csv", (
        "轮次 种子 药瓶 床号 初始瓶底X_m 初始瓶底Y_m 初始瓶底Z_m 初始偏航_rad 目标X_m 目标Y_m "
        "护理车X_m 护理车Y_m 支架X_m 支架Y_m 目标识别 正确抓取 正确装药 已放行 导航到站 完整成功 "
        "装药_s 导航_s 本轮仿真_s 千问等待_s 病房碰撞 人工干预次数 末阶段 失败原因 运行编号").split(), appendix)
    csvout(out/"10_同种子前后对照.csv", (
        "轮次 种子 腕部编号图相同 旧编号 新编号 旧成功 新成功 旧导航_s 新导航_s 均成功时新减旧_s "
        "初始状态SHA256 运动记录SHA256").split(),evidence)
    fields = ("id seed steps inferences peak_acc_step peak_brake_step peak_turn_step to_zero_exceptions "
              "max_xy_mm max_z_mm max_tilt_deg outside_steps end_true_cm residual actual_vx_step actual_wz_step").split()
    csvout(out/"11_单狗逐步复核.csv", (
        "轮次 种子 物理步数 策略推理次数 最大加速增量_mps 最大制动减量_mps 最大转向变化_radps "
        "超斜率直接归零次数 瓶底最大水平偏心_mm 瓶底高度绝对值峰值_mm 最大相对倾角_deg 瓶底越界步数 "
        "末次真值距目标_cm 到站SLAM距目标_cm 机身前进20ms最大变化_mps 机身转向20ms最大变化_radps"
        ).split(), [[r.get(k) for k in fields] for r in combined])
    tally = {k:sum(r.get(k) or 0 for r in combined) for k in
             ("chosen_ok","picked","correct_load","started","arrived","success","contact","interventions",
              "checks","ok","steps","inferences","outside_steps","to_zero_exceptions","same_image")}
    stats = {name:{k:describe([r.get(k) for r in selected]) for k in
                   ("arm","nav","total","request","residual","end_true_cm","max_tilt_deg","max_xy_mm","rate")}
             for name,selected in (("all",combined),("success",[r for r in combined if r["success"]]))}
    diff = paired([r["delta_nav"] for r in combined if r["delta_nav"] is not None])
    report = dict(tally=tally,stats=stats,paired_nav_s=diff,trials=combined)
    (out/"single_ramp.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(tally, diff)
    return combined


def plot(root, rows):
    out = root / "图表"
    out.mkdir(exist_ok=True)
    picture = Image.new("RGB", (1460, 850), "#ffffff")
    pen = ImageDraw.Draw(picture)
    ink, muted, arm, nav, fail = "#122e40", "#4e6879", "#487da7", "#078172", "#ac4517"

    def text(x, y, value, size=22, color=ink, anchor="lm"):
        pen.text((x,y),value,fill=color,anchor=anchor,font=ImageFont.truetype(FONT,size,index=2))

    text(48,54,"单狗十轮配送  /  放行、导航与停靠",36)
    for i,(color,label) in enumerate(((arm,"放行前"),(nav,"导航"),(fail,"中止"))):
        x = 991+i*142
        pen.rounded_rectangle((x,46,x+30,62),radius=4,fill=color)
        text(x+42,54,label,21)
    text(50,109,"同一组 10 个种子，旧版与速度斜坡版均使用 Go1 预训练步态。时间为仿真秒，停靠误差取到站机身真值。",22,muted)
    for x,label in [(46,"轮次"),(130,"种子"),(230,"药品 / 床号"),(445,"全程用时（秒）"),(1030,"旧版"),(1160,"新版"),(1280,"停靠误差")]:
        text(x,170,label,21,muted)
    maximum = math.ceil(max(r["total"] for r in rows)/20)*20
    scale = 472/maximum
    for tick in range(0,maximum+1,20):
        x = 445+tick*scale
        pen.line((x,205,x,726),fill="#e1e8ed",width=2)
        text(x,749,str(tick),18,muted,"mm")
    for j,r in enumerate(rows):
        y = 231+j*52
        text(48,y,f"{r['id']:02}",22,muted)
        text(130,y,str(r["seed"]))
        text(230,y,f"{r['med']}  ·  {r['bed']} 号床")
        stop = 445+(r["arm"] if r["started"] else r["total"])*scale
        end = 445+r["total"]*scale
        pen.rectangle((445,y-10,stop,y+10),fill=arm)
        if r["started"]:
            pen.rectangle((stop,y-10,end,y+10),fill=nav)
        if not r["success"]:
            pen.rectangle((end-3,y-12,end+3,y+12),fill=fail)
        text(end+12,y,f"{r['total']:.2f}",20)
        for x,ok in ((1030,r["previous_success"]),(1160,r["success"])):
            text(x,y,"送达" if ok else "中止",22,nav if ok else fail)
        text(1280,y,f"{r['end_true_cm']:.2f} cm" if r["success"] else "—")
    text(48,805,"未放行的订单计入整单分母。选药请求等待不占用仿真时间。目标床位停靠区半径为 22 cm。",21,muted)
    picture.save(out/"单狗十轮配送.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--interim", action="store_true")
    args = parser.parse_args()
    root = args.folder.resolve()
    rows = score(root, args.interim)
    if len(rows)==10:
        plot(root,rows)
