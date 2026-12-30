"""核对单狗网页联调留存的两份浏览器文本、任务日志和录像。"""
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from run_pick_place import use_project_environment

BASE = ROOT / "output/dual_console/20261230_live_check"


def verify(job):
    import cv2

    folder = BASE / job
    record = json.loads((folder / "result.json").read_text(encoding="utf8"))
    assert record["run_id"] == job and (folder / "demo.html").stat().st_size
    # Always compare three files from the same capture, with identical path masking.
    source = folder if (folder / "terminal.log").is_file() else folder / "public"
    logs = [(source / name).read_bytes() for name in ("terminal.log", "preview.txt", "window.txt")]
    assert logs[0] == logs[1] == logs[2] and job.encode() in logs[0]
    clip = cv2.VideoCapture(str(folder / "dual.mp4"))
    try:
        count = 0
        while clip.grab():
            count += 1
        assert count > 0 and count == clip.get(cv2.CAP_PROP_FRAME_COUNT)
    finally:
        clip.release()
    return dict(job=job, seed=record["seed"], order=record["qwen"]["instruction"],
                passed=record["passed"], failure=record["failure"], sim_s=record["sim_s"],
                images=len(record["frames"]), video_frames=count, lines=len(logs[0].splitlines()),
                log_bytes=len(logs[0]), identical=True)


def summarize():
    from PIL import Image, ImageDraw, ImageFont

    jobs = json.loads((BASE / "verified.json").read_text())["jobs"]
    rows = [verify(job) for job in jobs]
    assert len(set(jobs)) == len(rows) == 2 and rows[0]["order"] == rows[1]["order"]
    assert rows[0]["passed"] and rows[1]["failure"] == "QWEN_UNCERTAIN"
    stats = {}
    for field in ("sim_s", "images", "video_frames", "lines", "log_bytes"):
        values = [row[field] for row in rows]
        stats[field] = dict(mean=statistics.mean(values), sd=statistics.stdev(values),
                             min=min(values), max=max(values))
    report = json.dumps(dict(runs=rows, stats=stats), indent=2, ensure_ascii=False)
    (BASE / "checks.json").write_text(report + "\n", encoding="utf8")
    print(report)

    canvas = Image.new("RGB", (900, 342), "#101923")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 21)
    draw.text((28, 18), "同一指令两次运行  /  输出行数与文件内容核对", font=font)
    for i, row in enumerate(rows):
        y = 76 + 130*i
        draw.text((28, y+24), "配送完成" if row["passed"] else "选药中止", font=font)
        for j, label in enumerate(("磁盘日志", "网页终端", "独立窗口")):
            top = y + j*31
            draw.text((152, top-4), label, font=font, fill="#c4cddd")
            right = 264 + round(470*row["lines"]/stats["lines"]["max"])
            draw.rectangle((264, top, right, top+19), fill=("#98abc1", "#65e3cf", "#c2fa76")[j])
            draw.text((right+10, top-5), f"{row['lines']} 行", font=font)
    canvas.save(BASE / "log-lines.png")


if __name__ == "__main__":
    use_project_environment()
    summarize()
