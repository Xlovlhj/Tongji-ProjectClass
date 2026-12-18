"""Rebuild the four silent PowerPoint clips from the December 16 delivery runs.

Run python3 scripts/presentation_clips.py with imageio-ffmpeg==0.6.0 in .venv.
"""

from pathlib import Path
import os
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from project_env import PYTHON, project_environment

RUNS = ROOT / "output/delivery"
BLUE = RUNS / "20261216T074928_330250Z_normal_blue_BED_02_101"
RED = RUNS / "20261216T074928_883607Z_normal_red_BED_01_4601"
BLOCKED = RUNS / "20261216T075039_606768Z_blocked_blue_BED_02_101"
DEST = ROOT / "output/presentation/20261216/media"


def make_clip(source, name, start, end, fps):
    import cv2
    from imageio_ffmpeg import get_ffmpeg_exe

    # Frame offsets refer to the recordings, which start after initial settling.
    # Keep every source frame in [start,end) and change only its display time.
    target = DEST / f"{name}.mp4"
    filters = f"trim=start_frame={start}:end_frame={end},settb=1/{fps},setpts=N"
    subprocess.run([
        get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-y", "-i", source,
        "-an", "-vf", filters, "-r", str(fps), "-c:v", "libx264", "-threads", "4",
        "-pix_fmt", "yuv420p", "-profile:v", "high", "-level:v", "4.0",
        "-g", str(fps * 2), "-preset", "medium", "-crf", "14",
        "-movflags", "+faststart", target,
    ], check=True)

    video = cv2.VideoCapture(str(target))
    original = cv2.VideoCapture(str(source))
    try:
        if not video.isOpened() or not original.isOpened():
            raise OSError(target)
        fourcc = int(video.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").lower()
        if (fourcc not in (b"h264", b"avc1")
                or abs(video.get(cv2.CAP_PROP_FPS) - fps) > 0.01):
            raise ValueError(f"Unexpected codec or frame rate in {target}")
        original.set(cv2.CAP_PROP_POS_FRAMES, start)
        scores = []
        for i in range(start, end):
            ok, reference = original.read()
            decoded, frame = video.read()
            if not ok or not decoded or frame.shape != reference.shape:
                raise ValueError(f"Invalid frame at source index {i} in {target}")
            scores.append(cv2.PSNR(reference, frame))
        if video.read()[0]:
            raise ValueError(f"Extra frames in {target}")
        print(f"{name}.mp4 {frame.shape[1]}x{frame.shape[0]} {len(scores)} frames "
              f"{len(scores)/fps:.3f} s at {fps} fps, "
              f"mean PSNR {sum(scores)/len(scores):.2f} dB, minimum {min(scores):.2f} dB")
    finally:
        original.release()
        video.release()


def main():
    env = project_environment(installing=False)
    if Path(sys.prefix).resolve() != PYTHON.parent.parent.resolve():
        os.execve(PYTHON, [str(PYTHON), "-B", str(Path(__file__).resolve())], env)
    os.environ.update(env)
    if not DEST.resolve().is_relative_to(ROOT):
        raise OSError(DEST)
    DEST.mkdir(parents=True, exist_ok=True)
    if DEST.stat().st_dev != ROOT.stat().st_dev:
        raise OSError(DEST)
    # First map frame in blue is 258. Red switches from map to tracking at 277.
    make_clip(BLUE / "delivery.mp4", "pick", 0, 258, 20)
    make_clip(RED / "delivery.mp4", "walk", 277, 1221, 45)
    make_clip(BLUE / "slam.mp4", "scan", 0, 479, 30)
    make_clip(BLOCKED / "slam.mp4", "blocked", 0, 107, 10)


if __name__ == "__main__":
    main()
