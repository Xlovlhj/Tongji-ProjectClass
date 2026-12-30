"""Replay the exact wrist input for D2 trial 6. Only --run sends paid requests."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

from run_pick_place import ROOT, new_run_directory, use_project_environment
from run_qwen import load_api_key
import qwen_select as qs

SOURCE = ROOT / "output/dual_camera/20261229T071621_224558Z_3770_BED_02"
IMAGE_SHA = "bae4a88d1149452d80b9d7ce350e7d38417e86633d7b0964458e0b561351d557"
ORDER = "把滴眼液瓶送到2号床"
GROUPS = {
    "original": ("原始条件", 5, ORDER, qs.PROMPT),
    "bed": ("只改为 1 号床", 3, ORDER.replace("2", "1"), qs.PROMPT),
    "read": ("强调读取瓶身", 3, ORDER, "请逐一核对每个物体上的字母、英文单词与瓶形，再填写对应类别。\n" + qs.PROMPT),
    "index": ("强调编号核对", 3, ORDER, "请先独立填完 items，再核对 slot 是否对应 items 中唯一符合指令的条目，编号从 1 开始。\n" + qs.PROMPT),
}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@contextmanager
def durable_record(path):
    """Reserve the output before a paid call and sync it before the next one."""
    part = path.with_suffix(".part")
    try:
        if path.parent.stat().st_dev != ROOT.stat().st_dev:
            raise OSError("输出目录已离开项目移动卷")
        with part.open("x", encoding="utf-8") as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        part.replace(path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except OSError as exc:
        raise SystemExit(f"无法保存或同步 {path}，停止后续请求。{exc}") from None


def write_record(stream, data):
    json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
    stream.write("\n")


def verify_input():
    import cv2
    import numpy as np
    from analyze_d2_trials import expected, read
    from dual_vision import numbered_input

    jpeg = (SOURCE / "qwen_input.jpg").read_bytes()
    archived = read(SOURCE / "qwen_decision.json")
    if hashlib.sha256(jpeg).hexdigest() != IMAGE_SHA or (
            archived["model"], archived["instruction"]) != (qs.MODEL, ORDER):
        raise ValueError(f"原始图像或指令与存档不符：{SOURCE}")
    rgb = cv2.cvtColor(cv2.imread(str(SOURCE / "pickup_rgb.png")), cv2.COLOR_BGR2RGB)
    view, ordered = numbered_input(rgb, np.load(SOURCE / "pickup_rgb.npy", allow_pickle=False),
                                    read(SOURCE / "pickup_rgb.json"))
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(view, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 94])
    objects, truth = expected(3770)
    if not ok or buf.tobytes() != jpeg or len(ordered) != len(truth):
        raise ValueError(f"RGB-D 无法复原编号图：{SOURCE}")
    return jpeg, ordered, objects, truth


def trial(number, name, jpeg, ordered, key):
    _, _, instruction, prompt = GROUPS[name]
    target, bed = qs.parse_order(instruction)
    entry = dict(id=number, group=name, start_utc=now(), request_id=None,
                 reply=None, tokens=None, issues=[], status="ACCEPTED")
    start = time.monotonic()
    try:
        obj, entry["tokens"] = qs.request_once(jpeg, instruction, key, trace=entry, prompt=prompt)
        entry["reply"] = qs.normalize_items(obj)
        qs.validate(entry["reply"], ordered, target, bed)
    except qs.Refusal as exc:
        entry["status"] = str(exc)
        if str(exc) != "QWEN_UNCERTAIN":
            entry["issues"] = [str(exc)]
    entry.update(elapsed_s=round(time.monotonic()-start, 4), end_utc=now())
    if entry["status"] in ("ACCEPTED", "QWEN_UNCERTAIN"):
        r = entry["reply"]
        matches = [i for i, label in enumerate(r["items"], 1) if label == r["medicine"]]
        entry.update(issues=qs.selection_issues(r), target_slots=matches, target_count=len(matches),
                     selected_label=r["items"][r["slot"]-1] if 1 <= r["slot"] <= len(ordered) else None)
    return entry


def run_trials(out, plan, jpeg, ordered, key):
    for number, name in enumerate(plan, 1):
        with durable_record(out / f"trial_{number:03d}.json") as stream:
            entry = trial(number, name, jpeg, ordered, key)
            print(number, name, entry["status"], entry["issues"], entry["tokens"], flush=True)
            # Only these outcomes passed the strict four-field schema check.
            if entry["status"] in ("ACCEPTED", "QWEN_UNCERTAIN", "QWEN_ORDER_MISMATCH"):
                reply = entry["reply"]
                print(f"  items={reply['items']} slot={reply['slot']}", flush=True)
            write_record(stream, entry)
        if entry["status"].startswith(("QWEN_NETWORK", "QWEN_HTTP_", "QWEN_KEY_")):
            raise SystemExit("连接或服务异常，已保存本次状态，停止后续请求。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="按计划调用千问，消耗 API 额度")
    parser.add_argument("--groups", choices=tuple(GROUPS), nargs="+", default=list(GROUPS))
    args = parser.parse_args()
    use_project_environment()
    jpeg, ordered, objects, truth = verify_input()
    groups = {name: dict(description=desc, repeats=n, instruction=order, prompt=prompt)
              for name, (desc, n, order, prompt) in GROUPS.items() if name in args.groups}
    plan = [name for name, cfg in groups.items() for _ in range(cfg["repeats"])]
    print(f"原图复核通过，{len(ordered)} 个候选，计划 {len(plan)} 次请求。", flush=True)
    if not args.run:
        print("离线检查完成，未使用 API。")
        return
    key, _ = load_api_key()
    out = new_run_directory("3770", category="qwen_replay")
    print(out.relative_to(ROOT), flush=True)
    protocol = dict(
        start_utc=now(), source=str(SOURCE.relative_to(ROOT)), seed=3770,
        image_sha256=IMAGE_SHA, model=qs.MODEL, temperature=0, enable_thinking=False,
        max_tokens=160, response_format="json_object", groups=groups, plan=plan,
        objects=objects, truth=truth, rgbd_rebuilt_identical=True,
        hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (Path(__file__), Path(qs.__file__))})
    with durable_record(out / "protocol.json") as stream:
        write_record(stream, protocol)
    run_trials(out, plan, jpeg, ordered, key)


if __name__ == "__main__":
    main()
