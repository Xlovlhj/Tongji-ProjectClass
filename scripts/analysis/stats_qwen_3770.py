"""离线复核第六轮同图复测，汇总每次请求的分类、编号、校验与耗时。"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from run_pick_place import use_project_environment


def describe(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return {"n": 0}
    return dict(n=len(values), mean=statistics.mean(values), min=values[0], max=values[-1],
                sd=statistics.stdev(values) if len(values) > 1 else None,
                without_highest=statistics.mean(values[:-1]) if len(values) > 1 else None)


def score(record, truth):
    reply = record.get("reply")
    if not isinstance(reply, dict):
        reply = {}
    items, slot = reply.get("items"), reply.get("slot")
    if type(slot) is not int:
        slot = None
    full = (isinstance(items, list) and len(items) == len(truth)
            and all(v in ("syrup", "other", "tablets", "drops", "unknown") for v in items))
    if not full:
        items = [None] * len(truth)
    accepted = record["status"] == "ACCEPTED"
    received = record.get("raw_reply") is not None or bool(reply)
    target = truth.index("drops") + 1
    usage = record.get("usage", {})
    return dict(id=record["id"], group=record["group"], status=record["status"],
                items=items, slot=slot, medicine=reply.get("medicine"), bed=reply.get("bed"),
                drops=items.count("drops") if full else None,
                correct=sum(a == b for a, b in zip(items, truth)) if full else None,
                received=received, slot_ok=slot == target, accepted=accepted, success=accepted and slot == target,
                issues=record["issues"], elapsed_s=record["elapsed_s"], tokens=record.get("tokens"),
                prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                request_id=record.get("request_id"))


def summarize(rows, truth):
    complete = [r for r in rows if r["correct"] is not None]
    by_slot = []
    for i, label in enumerate(truth):
        counts = Counter(r["items"][i] for r in complete)
        by_slot.append(dict(slot=i + 1, truth=label, correct=counts[label], counts=counts))
    return dict(n=len(rows), complete_labels=len(complete), by_slot=by_slot,
                known_gate=sum(r["status"] in ("ACCEPTED", "QWEN_UNCERTAIN") for r in rows),
                terminal_only=sum(r["source"] == "终端摘要" for r in rows),
                fixed_first_pass=sum(r["fixed_first"] == 5 for r in rows),
                fixed_first_tested=sum(r["fixed_first"] is not None for r in rows),
                received=sum(r["received"] for r in rows),
                distinct_request_ids=len({r["request_id"] for r in rows if r["request_id"]}),
                status=Counter(r["status"] for r in rows),
                issues=Counter(v for r in rows for v in r["issues"]),
                slot_counts=Counter(str(r["slot"]) for r in rows if r["slot"] is not None),
                drops_counts=Counter(str(r["drops"]) for r in complete),
                slot_ok=sum(r["slot_ok"] for r in rows), accepted=sum(r["accepted"] for r in rows),
                success=sum(r["success"] for r in rows),
                all_labels_correct=sum(r["correct"] == len(truth) for r in complete),
                correct_labels=describe(r["correct"] for r in complete),
                prompt_tokens=describe(r["prompt_tokens"] for r in rows),
                completion_tokens=describe(r["completion_tokens"] for r in rows),
                elapsed_s=describe(r["elapsed_s"] for r in rows), tokens=describe(r["tokens"] for r in rows))


def plot(path, groups):
    from PIL import Image, ImageDraw, ImageFont

    height = 320 + 92 * len(groups)
    img = Image.new("RGB", (1580, height), "#ffffff")
    draw = ImageDraw.Draw(img)
    ink, muted = "#162e45", "#405a6e"

    def text(x, y, value, size=24, color=ink, anchor="lm", bold=False):
        weight = "Bold" if bold else "Regular"
        font = ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc", size, index=2)
        draw.text((x, y), value, font=font, anchor=anchor, fill=color)

    text(48, 52, "第 6 轮复测    各物体分类、目标编号与选药校验", 38, bold=True)
    text(50, 110, "前五列为分类正确次数。编号按留存原文统计，校验通过率包括终端可核实的判定。末列为离线修改 1 号标签后的通过次数。", 22, muted)
    text(50, 175, "测试条件", 24, muted)
    heads = ["1 糖浆瓶", "2 带盖罐", "3 片剂瓶", "4 纸盒", "5 滴眼液瓶", "返回 5 号", "校验通过", "修正后通过"]
    xs = [387 + 150 * i + (30 if i >= 5 else 0) for i in range(8)]
    for x, header in zip(xs, heads):
        text(x, 175, header, 24, muted, "mm")
    draw.line((48, 204, 1532, 204), fill="#c3d2de", width=2)
    for j, g in enumerate(groups.values()):
        y = 253 + 92 * j
        text(50, y-15, g["description"], 23)
        text(50, y+19, f'计划 {g["planned"]}   判定 {g["known_gate"]}   原文 {g["received"]}', 18, muted)
        cells = [(s["correct"], g["complete_labels"]) for s in g["by_slot"]]
        cells += [(g["slot_ok"], g["received"]), (g["accepted"], g["known_gate"]),
                  (g["fixed_first_pass"], g["fixed_first_tested"])]
        for x, (count, n) in zip(xs, cells):
            color = "#eff2f6" if not n else "#dbf2eb" if count == n else "#ffe9d9"
            draw.rounded_rectangle((x-70, y-34, x+70, y+34), radius=8, fill=color)
            text(x, y, f"{count} / {n}" if n else "—", 25, ink, "mm", bold=True)
    note = "绿色表示全部满足，橙色表示至少有一次未满足，横线表示无可统计的数据。重复请求仅反映这个场景。"
    if not any(g["known_gate"] for g in groups.values()):
        note = "未收到模型答复，无法评估识别及选药表现。横线表示没有可统计的数据。"
        if any("QWEN_NETWORK" in g["status"] for g in groups.values()):
            note = "请求遇到网络错误。" + note
    text(50, height-54, note, 22, muted)
    img.save(path)


def merge_terminal(folder, plan, rows, truth):
    """Keep terminal-only decisions separate. Never infer the slot or the labels."""
    log = folder / "terminal_excerpt.log"
    if not log.exists():
        log = folder / "public" / log.name
    if not log.exists():
        return
    indexed = {r["id"]: r for r in rows}
    for line in log.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"(\d+) (\w+) QWEN_UNCERTAIN \['target_multiple'\] (\d+)", line)
        if not match:
            continue
        index, group, tokens = match.groups()
        idx = int(index)
        if not 1 <= idx <= len(plan) or group != plan[idx-1]:
            raise ValueError(f"终端记录与计划不符 {line}")
        fields = dict(id=idx, group=group, tokens=int(tokens), status="QWEN_UNCERTAIN",
                      issues=["target_multiple"])
        if idx in indexed:
            if any(indexed[idx][k] != v for k, v in fields.items()):
                raise ValueError(f"终端与单次记录不符 {line}")
        else:
            indexed[idx] = dict(score(dict(**fields, elapsed_s=None), truth),
                                source="终端摘要", fixed_first=None)
    rows[:] = [indexed[k] for k in sorted(indexed)]


def main(folder):
    from analyze_d2_trials import expected
    from qwen_select import normalize_items, parse_order, Refusal, selection_issues, validate

    base = ROOT / "output" / "qwen_replay"
    if not folder.is_relative_to(base) or folder.stat().st_dev != ROOT.stat().st_dev:
        raise ValueError(f"运行目录须在项目移动卷的 {base} 下，收到 {folder}")
    config = json.loads((folder / "protocol.json").read_bytes())
    truth = config["truth"]
    if config["seed"] != 3770 or truth != expected(3770)[1]:
        raise ValueError("实验配置与第 6 轮的物体排列不符")
    rows = []
    for path in sorted(folder.glob("trial_*.json")):
        record = json.loads(path.read_bytes())
        group = record["group"]
        idx = record["id"]
        if (path.name != f"trial_{idx:03d}.json" or not 1 <= idx <= len(config["plan"])
                or group != config["plan"][idx-1]):
            raise ValueError(f"记录与实验序列不符 {path}")
        fixed_first = None
        if record["status"] in ("QWEN_UNCERTAIN", "ACCEPTED"):
            # Re-check even the rejected replies, independently of the online score.
            reply = normalize_items(json.loads(record["raw_reply"]))
            target, bed = parse_order(config["groups"][group]["instruction"])
            status = "ACCEPTED"
            try:
                validate(reply, range(1, len(truth)+1), target, bed)
            except Refusal as exc:
                status = str(exc)
            if (reply != record["reply"] or status != record["status"] or
                    selection_issues(reply) != record["issues"]):
                raise ValueError(f"原始答复与在线记录不符 {path}")
            # Post-hoc control: change exactly one label on a COPY, no simulator commands.
            if status == "QWEN_UNCERTAIN" and reply["items"][0] != truth[0]:
                corrected = dict(reply, items=[truth[0], *reply["items"][1:]])
                try:
                    fixed_first = validate(corrected, range(1, len(truth)+1), target, bed)
                except Refusal as exc:
                    fixed_first = str(exc)
        rows.append(dict(score(record, truth), source="单次文件", fixed_first=fixed_first))
    merge_terminal(folder, config["plan"], rows, truth)
    groups = {}
    for key, spec in config["groups"].items():
        subset = [r for r in rows if r["group"] == key]
        groups[key] = dict(description=spec["description"], planned=spec["repeats"],
                           missing=spec["repeats"] - len(subset), **summarize(subset, truth))
    unknown = sorted(set(range(1, len(config["plan"])+1)) - {r["id"] for r in rows})
    report = dict(seed=3770, truth=truth, groups=groups, total=summarize(rows, truth), missing_ids=unknown)
    (folder / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                   allow_nan=False) + "\n", encoding="utf-8")
    with (folder / "trials.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        columns = ("请求编号 组别 种子 状态 留存原文 1号 2号 3号 4号 5号 返回编号 药品 床号 滴眼液数量 正确标签数 "
                   "返回5号 校验通过 通过且选对 问题 耗时_s 输入token数 输出token数 总token数 请求ID 依据 仅修正1号后的离线结果").split()
        writer.writerow(columns)
        for r in rows:
            writer.writerow([r["id"], r["group"], 3770, r["status"], int(r["received"]), *r["items"],
                             r["slot"], r["medicine"], r["bed"], r["drops"], r["correct"],
                             int(r["slot_ok"]) if r["received"] else None,
                             int(r["accepted"]) if r["status"] in ("ACCEPTED", "QWEN_UNCERTAIN") else None,
                             int(r["success"]) if r["received"] else None,
                             " | ".join(r["issues"]), r["elapsed_s"], r["prompt_tokens"],
                             r["completion_tokens"], r["tokens"], r["request_id"], r["source"], r["fixed_first"]])
        for idx in unknown:
            writer.writerow([idx, config["plan"][idx-1], 3770, "无记录"] + [None]*(len(columns)-6) + ["缺失", None])
    plot(folder / "replay.png", groups)
    for key, g in groups.items():
        print(f'{key}  记录 {g["n"]}/{g["planned"]}，留存原文 {g["received"]}，'
              f'校验通过 {g["accepted"]}，通过且选对 {g["success"]}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    use_project_environment()
    main(args.folder.resolve())
