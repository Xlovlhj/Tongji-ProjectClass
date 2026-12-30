"""Build an offline review of a completed single-Go1 ten-trial audit."""
import argparse
import hashlib
from html import escape
import json
import os
from pathlib import Path
from statistics import mean
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
REASONS = {
    "CARGO_LOST": "途中无法持续确认载荷",
    "ARRIVAL_CARGO_UNCONFIRMED": "到床后无法确认载荷",
    "QWEN_UNCERTAIN": "选药结果不确定",
    "TARGET_MISMATCH": "指令与识别结果不符",
    "NAVIGATION_TIMEOUT": "导航超时",
    "LOCALIZATION_LOST": "定位丢失",
    "WARD_COLLISION": "与病房障碍物碰撞",
}

STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f2f5f8;color:#142e40;
font:15px/1.55 system-ui,"Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1240px;margin:auto;padding:32px 24px 60px}a{color:#105b87;text-underline-offset:4px}
a:hover{text-decoration-thickness:2px}header{background:#122f43;color:white;padding:26px 30px;border-radius:16px}
header small{color:#b4dce9;letter-spacing:.08em}h1{font-size:clamp(24px,4vw,36px);margin:8px 0 16px}
header a{color:#d4f2ff}header nav,.links,.sub,.toolbar{display:flex;align-items:center;gap:10px 20px;flex-wrap:wrap}
.summary{display:grid;grid-template-columns:repeat(5,1fr);background:white;border:1px solid #dce4eb;
border-radius:13px;padding:18px 0;margin:16px 0 10px}.metric{padding:0 22px}
.metric+.metric{border-left:1px solid #dce4eb}.metric strong{font-size:30px;display:block;line-height:1.4}
.metric:last-child strong,.ok{color:#007267}.metric span,.sub,.note,figcaption{font-size:14px;color:#53697a}
.sub{margin-bottom:12px}strong,b{font-weight:650}h2{font-size:21px;margin:0}.toolbar{margin:24px 0 14px;justify-content:space-between}
.filters:not([hidden]){display:flex;gap:6px;flex-wrap:wrap}button,.play{font:inherit;border:1px solid #c8d6df;color:#23485c;
background:white;padding:5px 12px;border-radius:7px;cursor:pointer}button[aria-pressed=true],.play{color:white;
background:#175270;border-color:#175270;text-decoration:none}button:hover,.play:hover{border-color:#007267}
article{padding:20px;background:white;border:1px solid #dce4eb;margin-bottom:12px;border-radius:12px;
display:grid;grid-template-columns:305px 1fr;gap:24px;break-inside:avoid}article[hidden]{display:none}
h3{margin:0 0 7px;font-size:18px}.idx{font:600 16px monospace;color:#5d7789;margin-right:12px}
.fail{color:#a74610}.reason{font-size:13px;overflow-wrap:anywhere;margin:3px 0}
.line{margin:4px 0;font-size:14px}.track{height:6px;display:flex;border-radius:4px;
overflow:hidden;background:#eef2f5;margin:9px 0}.track i{background:#4880a8}.track i+i{background:#079984}
.links{margin-top:12px;gap:12px;font-size:14px}.gallery{display:grid;grid-template-columns:repeat(4,1fr);
gap:12px;align-content:center}figure{margin:0;min-width:0}img{display:block;width:100%;aspect-ratio:4/3;
object-fit:contain;background:#e9eef3;border-radius:6px}figcaption{margin-top:4px;text-align:center;font-size:13px}
.gallery a:hover img{outline:3px solid #3c99aa}.swatch{display:inline-block;width:10px;height:10px;border-radius:2px}
.note{margin-top:8px}footer{font-size:13px;color:#53697a;overflow-wrap:anywhere;margin-top:20px}
.clips{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:16px;margin-top:18px}
.clips figure{padding:14px;background:white;border:1px solid #dce4eb;border-radius:12px}
.clips video{width:100%;aspect-ratio:16/9;display:block;background:#142e40;border-radius:6px}
.clips figcaption{font-size:15px;text-align:left;margin-top:10px}
@media(max-width:960px){article{grid-template-columns:1fr;gap:14px}.metric{padding:0 10px}.metric strong{font-size:24px}}
@media(max-width:650px){main{padding:14px 10px 36px}header,article{padding:16px}.summary{grid-template-columns:repeat(2,1fr);
gap:14px 0;padding:14px 0}.metric:nth-child(odd){border:0}.metric:last-child{grid-column:1/-1}
.gallery{grid-template-columns:repeat(2,1fr)}.sub{gap:6px 14px}}
@media print{.filters{display:none}article[hidden]{display:grid}body{background:white}header,header a,header small{color:black}}
"""


def read(path):
    return json.loads(path.read_bytes())


def url(batch, path):
    return quote(os.path.relpath(path, batch), safe="/")


def link(batch, path, label, css=""):
    if path.suffix == ".log" and not path.is_file():
        path = path.parent / "public" / path.name
    if not path.is_file():
        return ""
    return (f'<a href="{url(batch, path)}" class="{css}" target="_blank" '
            f'rel="noopener">{escape(label)}</a>')


def load_trials(batch):
    specs = read(batch / "protocol.json")["trials"]
    scored = batch / "汇总分析/single_ramp.json"
    rows = read(scored if scored.is_file() else batch / "汇总分析/metrics.json")["trials"]
    if len(specs) != 10 or len(rows) != 10:
        raise ValueError("需要完整的十轮记录。请先运行 analyze_d2_trials.py")
    for index, (spec, row) in enumerate(zip(specs, rows), 1):
        record = read(batch / f"trial_{index:02}.json")
        folder = (ROOT / record["path"]).resolve()
        if folder.parent != ROOT / "output/dual_camera":
            raise ValueError(f"无效的仿真记录路径 {folder}")
        raw = (folder / "result.json").read_bytes()
        result = json.loads(raw)
        if not (index == spec["id"] == row["id"] == record["id"]
                and spec["seed"] == record["seed"] == row["seed"] == result["seed"]
                and row["run_id"] == folder.name == result["run_id"]
                and spec["instruction"] == row["order"]
                and result["bed"] == f'BED_{row["bed"]:02}'
                and result["gait_requested"] == "pretrained"
                and record["result_sha256"] == hashlib.sha256(raw).hexdigest()):
            raise ValueError(f"第 {index} 轮的批次、汇总和原始数据不一致")
        if "success" in row:
            row.update(passed=row["success"], reason=row["fail"])
        yield row, folder, result


def evidence(batch, folder, result, row):
    frames = result.get("frames", [])
    last = frames[-1] if frames else {}
    images = [("腕部编号图", "qwen_input.jpg"), ("装药复核", "basket_check.png")]
    if (folder / "arrival.png").is_file():
        images.append(("到站复核", "arrival.png"))
    elif row["started"]:
        images.append(("末帧背筐", last.get("b")))
    images.append(("末帧俯视", last.get("top")))
    html = []
    for label, name in images:
        if not name or not (folder / name).is_file():
            continue
        src = url(batch, folder / name)
        html.append(f'<figure><a href="{src}" target="_blank" rel="noopener">'
                    f'<img loading="lazy" src="{src}" alt="第 {row["id"]} 轮{label}"></a>'
                    f'<figcaption>{label}</figcaption></figure>')
    return "".join(html)


def card(batch, row, folder, result, longest):
    stage = row["arm"] if row["started"] else row["total"]
    nav = row["nav"] or 0
    v = row["residual"]
    duration = (f'装药 {stage:.2f} s　导航 {nav:.2f} s' if row["started"]
                else f'放行前 {stage:.2f} s　未进入导航')
    reason = row["reason"]
    status = '<b class="ok">已送达</b>'
    if not row["passed"]:
        message = REASONS.get(reason, "本轮中止")
        status = f'<b class="fail">{message}</b> <span class="reason">{escape(reason)}</span>'
    details = f'背筐核验 {row["ok"]}/{row["checks"]}' if row["checks"] else "未核验背筐"
    if v is not None:
        details += f'　估计距目标 {v:.2f} cm'
    scoring = ""
    if row.get("end_true_cm") is not None:
        scoring = (f'末次真值距目标 {row["end_true_cm"]:.2f} cm'
                   f'　瓶身最大倾角 {row["max_tilt_deg"]:.2f}°')
    return f"""
    <article id="trial-{row["id"]}" data-result="{row["passed"]}">
      <div>
        <h3><span class="idx">{row["id"]:02}</span>{escape(row["med"])} · {row["bed"]} 号床</h3>
        {status}
        <div class="line">种子 {row["seed"]}　选择编号 {row["slot"] or "—"}　目标编号 {row["ref"]}</div>
        <div class="line"><b>{row["total"]:.2f} s</b>　{duration}</div>
        <div class="track" aria-hidden="true"><i style="width:{100*stage/longest:.3f}%"></i>
          <i style="width:{100*nav/longest:.3f}%"></i></div>
        <div class="line">{details}</div>
        <div class="line">{scoring}</div>
        <div class="links">
          {link(batch, folder / "demo.html", "播放本轮", "play")}
          {link(batch, folder / "result.json", "原始记录")}
          {link(batch, folder / "trajectory.csv", "轨迹")}
          {link(batch, batch / f'trial_{row["id"]:02}.log', "日志")}
        </div>
        <div class="line">
          {link(batch, folder / "initial_eval.json", "初始姿态")}&emsp;
          {link(batch, folder / "motion_eval.csv", "指令和机身速度 CSV") if row["started"] else ""}
          {link(batch, batch / "失败复核/第10轮_干扰物误判.png", "查看干扰物误判") if row["id"]==10 else ""}
        </div>
      </div>
      <div class="gallery">{evidence(batch, folder, result, row)}</div>
    </article>"""


def clips(batch):
    section = []
    for name, label in (("第06轮_选药中止", "第 6 轮 · 选药中止，未进入抓取和导航"),
                        ("第01轮_前后对照", "第 1 轮 · 同种子对照，旧版瓶身倾倒，本次送达")):
        path = batch / "失败复核" / name
        video, still = path.with_suffix(".mp4"), path.with_suffix(".png")
        if video.is_file() and still.is_file():
            section.append(f'<figure><video controls preload="none" poster="{url(batch,still)}" '
                           f'src="{url(batch,video)}" aria-label="{label}"></video>'
                           f'<figcaption>{link(batch,video,label)}</figcaption></figure>')
    return '<section class="clips">' + "".join(section) + "</section>" if section else ""


def render(batch):
    trials = list(load_trials(batch))
    rows = [r for r, _, _ in trials]
    delivered = [r for r in rows if r["passed"]]
    sent = [r for r in rows if r["started"]]
    ok = len(delivered)
    rates = [
        ("识别正确", sum(r["chosen_ok"] for r in rows), 10),
        ("正确抓取并试提", sum(r["chosen_ok"] and r["grasp_ok"] for r in rows), 10),
        ("正确装药并放行", sum(r["chosen_ok"] and r["grasp_ok"] and r["loaded"] and r["started"] for r in rows), 10),
        ("放行后导航成功", sum(bool(r["arrived"]) and not r["contact"] for r in sent), len(sent)),
        ("整单成功", ok, 10),
    ]
    summary = "".join(f'<div class="metric">{label}<strong>{n/m:.1%}</strong><span>{n} / {m} 轮</span></div>'
                      if m else f'<div class="metric">{label}<strong>—</strong><span>无放行</span></div>'
                      for label, n, m in rates)
    avg = f'{mean(r["total"] for r in delivered):.2f} s' if ok else "—"
    gait = next((result["gait"] for _, _, result in trials if result.get("gait")), {})
    ramp = ""
    if "accel_mps2" in gait:
        dt = gait["policy_dt_s"]
        ramp = (f'<div class="note">预训练步态每 {1000*dt:.0f} ms 更新一次。正常前进指令每次最多增加 '
                f'{dt*gait["accel_mps2"]:.3f} m/s、减少 {dt*gait["brake_mps2"]:.3f} m/s。'
                '初始姿态和机身轨迹中的仿真真值仅用于独立复核。</div>')
    longest = max(r["total"] for r in rows)
    cards = "".join(card(batch, *trial, longest) for trial in trials)
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>单狗十轮复核 · D2 病房配送</title><style>{STYLE}</style></head>
<body><main>
<header><small>D2 组　/　MuJoCo　·　UR5e + Go1</small>
  <h1>单狗病房配送 · 十轮复核</h1>
  <nav>{link(batch, batch / "汇总分析/09_附录B单狗十轮记录.csv", "附录 B 实验表")}
  {link(batch, batch / "图表/单狗十轮配送.png", "十轮对比图")}
  {link(batch, batch / "汇总分析/11_单狗逐步复核.csv", "速度和载荷 CSV")}
  {link(batch, batch / "汇总分析/10_同种子前后对照.csv", "新旧步态对照")}
  {link(batch, batch / "汇总分析/01_逐轮结果.csv", "逐轮结果 CSV")}
  {link(batch, batch / "protocol.json", "种子与场景配置")}
  {link(batch, batch / "汇总分析/metrics.json", "统计原表")}
  {link(batch, ROOT / "doc/6945340.pdf", "课程项目书")}</nav>
</header>
<section class="summary">{summary}</section>
<div class="sub">
  <span>全部 10 轮平均仿真用时 <strong>{mean(r["total"] for r in rows):.2f} s</strong></span>
  <span>成功 {ok} 轮平均 <strong>{avg}</strong></span>
  <span>病房碰撞 {sum(r["contact"] for r in rows)} 轮</span>
  <span>人工干预 {sum(r["interventions"] for r in rows)} 次</span>
</div>
<div class="note">每轮仅一只 Go1。送至指定床位并停稳、背筐复核通过后结束。导航成功率按实际放行轮数计算，仿真用时不含千问响应等待。</div>
{ramp}
{clips(batch)}
<div class="toolbar"><h2>逐轮记录</h2>
  <div class="filters" hidden>
    <button data-show="all" aria-pressed="true">全部 10</button>
    <button data-show="1" aria-pressed="false">成功 {ok}</button>
    <button data-show="0" aria-pressed="false">失败 {10-ok}</button>
  </div>
</div>
<div class="sub">
  <span><i class="swatch" style="background:#4880a8"></i> 放行前</span>
  <span><i class="swatch" style="background:#079984"></i> 导航</span>
  <span>最长用时 {longest:.2f} s</span><span>点击图片查看原图，俯视画面仅作展示。</span>
</div>
{cards}
<div id="empty" hidden>没有符合条件的记录。</div>
<footer>批次 {escape(batch.name)}　·　离线复核页，图片与回放使用项目内相对路径。</footer>
</main>
<script>
const controls = document.querySelector(".filters");
const cards = [...document.querySelectorAll("article")];
controls.hidden = false;
controls.addEventListener("click", e => {{
  const button = e.target.closest("button");
  if (!button) return;
  const filter = button.dataset.show;
  for (const item of controls.children) item.setAttribute("aria-pressed", item === button);
  for (const card of cards) card.hidden = filter !== "all" && filter !== card.dataset.result;
  document.querySelector("#empty").hidden = cards.some(card => !card.hidden);
}});
</script></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    folder = parser.parse_args().batch.resolve()
    if folder.parent != ROOT / "output/dual_benchmark":
        parser.error("请指定项目 output/dual_benchmark 内的批次目录")
    destination = folder / "单狗十轮复核.html"
    destination.write_text(render(folder), encoding="utf-8")
    print(destination)
