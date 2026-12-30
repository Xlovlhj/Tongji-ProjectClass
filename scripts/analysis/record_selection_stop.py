"""Export the recorded single-dog selection stop. No simulation or API calls."""
import argparse
from bisect import bisect_right
from contextlib import closing
from functools import lru_cache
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
from analyze_d2_trials import rows_for, expected

SIZE = 1440, 864
FPS = 20
INK, MUTED, TEAL, RUST = "#153347", "#48697d", "#08796f", "#a54117"
PHASES = {"wait_dock": "交接位等待停稳", "scan_dock": "腕部相机观察背筐",
          "dock_settle": "复核背筐位置", "return_home": "机械臂回位",
          "scan_table": "转向药台", "table_settle": "等待药台图像稳定", "qwen": "请求选药"}


@lru_cache(maxsize=16)
def font(size):
    return ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",size,index=2)


def label(img, x, y, text, size=24, color=INK, anchor="lm"):
    ImageDraw.Draw(img).text((x,y),text,font=font(size),fill=color,anchor=anchor)


def canvas(spec):
    img = Image.new("RGB", SIZE, "#f1f5f7")
    ImageDraw.Draw(img).rectangle((0,0,SIZE[0],118), fill="#133448")
    label(img,46,39,"D2   /   单狗配送     ·     第 %02d 轮     ·     随机种子 %d"%(spec["id"],spec["seed"]),21,"#a9d8e5")
    label(img,46,83,spec["instruction"],34,"white")
    return img


def snapshot(spec, folder, r):
    img = canvas(spec)
    frame = r["frames"][-1]
    label(img,1392,66,f'仿真时刻  {frame["t"]:.3f} s',25,"#ffffff","rm")
    label(img,44,161,"腕部编号图  /  实际提交给千问的图像",25)
    img.paste(Image.open(folder/"qwen_input.jpg").resize((832,624),Image.Resampling.LANCZOS),(44,198))
    tag = expected(spec["seed"])[1].index(r["qwen"]["medicine"])+1
    if r["failure"] == "QWEN_UNCERTAIN":
        label(img,925,244,"选药中止",42,RUST)
        label(img,925,305,r["failure"],26,RUST)
        lines = [(390, "腕部相机找到 5 个候选物。"),
                 (437, f"按场景布置核对，目标是 {tag} 号瓶。"),
                 (484, "模型返回结果未通过选药校验。"),
                 (578, "机械臂未下探，机器狗未出发。"),
                 (625, "本轮计入整单失败。"),
                 (763, "此处为末帧定格和离线复核。")]
    else:
        # An incorrect non-target label can coexist with a successful delivery.
        assert r["passed"] and tag==r["qwen"]["decision"]["slot"]==2
        assert expected(spec["seed"])[0][3]=="jar" and r["qwen"]["decision"]["items"][3]=="syrup"
        label(img,925,244,"目标送达",42,TEAL)
        label(img,925,305,"发现 1 个干扰物标签错误",26,RUST)
        lines = [(390, "目标 2 号片剂瓶选对。"),(437,"4 号带盖罐被标为糖浆瓶。"),
                 (531,"该误判未改变抓取目标。"),(578,"本轮仍计入整单成功。"),
                 (763,"本图来自选药阶段，结果为事后核对。")]
    for y, line in lines:
        label(img,925,y,line,22 if y>700 else 25,MUTED if y>700 else INK)
    return img


def export(root):
    out = root/"失败复核"
    out.mkdir(exist_ok=True)
    trials = {s["id"]:(s,p,r) for s,_,p,r in rows_for(root)}
    spec, folder, r = trials[6]
    assert spec["seed"]==3770 and r["failure"]=="QWEN_UNCERTAIN" and not r["navigation"]
    frames = r["frames"]
    times = [f["t"] for f in frames]
    assert times==sorted(times) and times[-1]==r["sim_s"]
    still = snapshot(spec, folder, r)
    still.save(out/"第06轮_选药中止.png")
    if 10 in trials and trials[10][2]["qwen"].get("decision",{}).get("items",[])[3:4]==["syrup"]:
        snapshot(*trials[10]).save(out/"第10轮_干扰物误判.png")
    movie = out/"第06轮_选药中止.mp4"
    n = round((times[-1]-times[0])*FPS)
    stream = imageio_ffmpeg.write_frames(
        str(movie),SIZE,fps=FPS,codec="libx264",pix_fmt_out="yuv420p",quality=None,
        macro_block_size=1,output_params=["-crf","16","-preset","fast","-movflags","+faststart","-threads","4"])
    with closing(stream):
        stream.send(None)
        for k in range(n+1):
            # Reuse captured frames according to their simulation timestamps.
            t = times[0] + (times[-1]-times[0])*k/n
            f = frames[bisect_right(times,t+1e-8)-1]
            img = canvas(spec)
            label(img,1392,66,f'仿真时刻  {f["t"]:.3f} s',25,"#ffffff","rm")
            for x,field,title in [(48,"top","俯视画面  /  仅供展示"),(752,"w","腕部相机  /  识别输入")]:
                label(img,x,168,title,25,MUTED)
                img.paste(Image.open(folder/f[field]),(x,206))
            label(img,48,744,PHASES[f["phase"]],31,TEAL)
            label(img,48,805,"按原仿真时间回放，末尾定格展示编号图和中止原因。",22,MUTED)
            ImageDraw.Draw(img).rectangle((0,854,round(1440*k/n),864),fill=TEAL)
            stream.send(img.tobytes())
        for _ in range(5*FPS):
            stream.send(still.tobytes())
    video = cv2.VideoCapture(str(movie))
    try:
        count = 0
        while video.grab():
            count+=1
        assert count==n+1+5*FPS and video.get(cv2.CAP_PROP_FPS)==FPS
        print(movie, count, count/FPS)
    finally:
        video.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch",type=Path)
    export(parser.parse_args().batch.resolve())
