"""对齐两次单狗试验中同一订单的背筐相机存档，仅作离线复核。"""
from functools import lru_cache
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from run_pick_place import use_project_environment

if __name__ == "__main__":
    use_project_environment()

import cv2
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

ARCHIVE = ROOT / "output/dual_camera"
OLD = ARCHIVE / "20261225T023919_696046Z_7451_BED_01"
NEW = ARCHIVE / "20261229T071442_579676Z_7451_BED_01"
OUT = ROOT / "output/dual_benchmark/20261229T071442_413410Z_D2_ten/失败复核/第01轮_前后对照"
SIZE, FPS = (1280, 720), 10
INK, GRAY, RUST, TEAL = "#173349", "#496372", "#ad4918", "#006d63"


class Trial:
    def __init__(self, folder):
        r = self.raw = json.loads((folder / "result.json").read_bytes())
        assert r["seed"] == 7451 and r["qwen"]["instruction"] == "把片剂瓶送到1号床"
        assert r["qwen"]["decision"]["slot"] == 4 and r["bed"] == "BED_01"
        self.images = {round(f["t"]*1000): folder/f["b"] for f in r["frames"] if f.get("b")}
        self.dist = {round(n["t"]*1000): n["dist"] for n in r["navigation"]}
        self.end = round(r["sim_s"]*1000)
        self.last = max(self.images)
        self.misses = [round(c["stamp_s"]*1000) for c in r["checks"] if not c["ok"]]


@lru_cache
def font(size):
    return ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", size, index=2)


def compose(old, new, t):
    canvas = Image.new("RGB", SIZE, "#f5f8fa")
    pen = ImageDraw.Draw(canvas)

    def label(x, y, text, size=22, color=INK, anchor="lm"):
        pen.text((x, y), text, fill=color, font=font(size), anchor=anchor)

    label(44, 39, "第 1 轮    /    单狗配送中的背筐核验", 33)
    label(1236, 39, "种子 7451    ·    片剂瓶    ·    1 号床", 23, GRAY, "rm")
    for i, (run, name, color) in enumerate(((old, "12 月 25 日    原步态指令", RUST),
                                            (new, "12 月 29 日    速度斜坡", TEAL))):
        x = 44 + 616*i
        stamp = min(t, run.last)
        label(x, 95, name, 24, color)
        time = f"{stamp/1000:.3f} s" + ("  末帧冻结" if t > run.last else "")
        label(x+576, 95, time, 21, GRAY, "rm")
        with Image.open(run.images[stamp]) as frame:
            canvas.paste(frame.resize((576, 432), Image.Resampling.LANCZOS), (x, 123))
        failures = sum(v <= t for v in run.misses)
        if failures == 2:
            status = "连续两次未确认，运输中止"
        elif failures:
            status = "第一次未确认载荷"
        elif t >= run.end:
            status = "到床停稳，核验通过"
        else:
            status = "运输中，最近一次核验通过"
        label(x, 591, status, 23, RUST if failures else TEAL)
        label(x+576, 591, f"估计距目标 {run.dist[min(t, run.end)]:.2f} m", 20, GRAY, "rm")
    pen.line((44, 629, 1236, 629), "#d1dde4", 2)
    if t < old.misses[0]:
        note = "按仿真时刻同步播放两次背筐实录。两次均在 25.746 秒放行，行走进度可能不同。"
    elif t < old.end:
        note = "旧版在 81.746 秒首次未能确认瓶子状态，等待下一次核验。"
    else:
        note = "旧版在 82.746 秒中止。左侧保留中止前 0.1 秒的最后一帧，瓶身倾倒，仍可见于筐内。"
    label(44, 673, note, 22)
    return canvas


def main():
    old, new = Trial(OLD), Trial(NEW)
    assert old.raw["failure"] == "CARGO_LOST" and old.misses == [81746, 82746]
    assert old.last == 82646 and old.end == 82746 and old.raw["handoff_s"] == new.raw["handoff_s"]
    assert new.end == new.last == 94746 and new.raw["passed"] and not new.misses
    OUT.parent.mkdir(exist_ok=True)
    dest = OUT.with_suffix(".mp4")
    stream = imageio_ffmpeg.write_frames(str(dest), SIZE, fps=FPS, codec="libx264",
                                       pix_fmt_out="yuv420p", output_params=[
                                           "-crf", "17", "-preset", "fast", "-threads", "3",
                                           "-movflags", "+faststart"], quality=None)
    stream.send(None)
    try:
        for index in range(200):
            image = compose(old, new, 77046 + index*100)
            if index == 178:
                image.save(OUT.with_suffix(".png"))
            stream.send(image.tobytes())
    finally:
        stream.close()
    movie = cv2.VideoCapture(str(dest))
    assert movie.isOpened() and movie.get(cv2.CAP_PROP_FPS) == FPS
    count = 0
    while True:
        ok, pixels = movie.read()
        if not ok:
            break
        assert pixels.shape[:2] == SIZE[::-1]
        count += 1
    movie.release()
    assert count == 200
    print(dest.relative_to(ROOT), count, "frames", count/FPS, "seconds", dest.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
