"""同一组前进、停步、转向、停步请求下，比较旧门槛和当前步态的响应。"""
import csv
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from run_pick_place import new_run_directory, use_project_environment

if __name__ == "__main__":
    use_project_environment()

import cv2
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import dispensary
import dual_mission
import go1_policy as policy

SEED = 101
DT = policy.POLICY_DT
FIG = ROOT / "logs/lab_journal/assets/2026-12-29_go1-ramp.png"
FONT = os.environ.get("GO1_PLOT_FONT", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")


class LegacyGait(policy.PretrainedGait):
    """Frozen 25 December joystick mapping for this comparison only."""

    def apply(self, v, w):
        if self.tick % self.stride == 0:
            v, w = min(.40, v), max(-.70, min(.70, w))
            self.forward_cmd = max(.31, v) if v > .06 else 0.
            turn = .93 if not self.forward_cmd and abs(w) > .25 else 0.
            self.yaw_cmd = math.copysign(max(turn, 1.35 * abs(w)), w)
            self.last_action = policy.predict(self.net, self.observation())
            self.targets = policy.HOME + .5 * self.last_action
        self.data.ctrl[self.motors] = self.targets
        self.tick += 1


def request(t):
    # Match the normal follower's acceleration ramps. Ask for immediate stops.
    if .5 <= t < 2.5:
        return min(.4, .85 * (t - .5)), 0.
    if 4.5 <= t < 6.5:
        return 0., min(.65, 2.2 * (t - 4.5))
    return 0., 0.


def measure(controller):
    m = dual_mission.build(SEED, 2, with_ward=False)
    d = dispensary.reset(m, SEED, distractors=2)
    basket = d.body("basket")
    bottle = d.joint("box_green_joint")
    bottle.qpos[:3] = basket.xpos + basket.xmat.reshape(3, 3) @ (0., 0., .001)
    bottle.qpos[3:] = basket.xquat
    bottle.qvel[:] = 0.
    mj.mj_step(m, d, nstep=round(.8 / m.opt.timestep))
    mj.mj_forward(m, d)
    gait = controller(m, d, policy.load_network())
    body = d.body("go1_trunk")
    rows = []
    for frame in range(-round(1 / DT), round(8 / DT) + 1):
        t = round(frame * DT, 6)
        v, w = request(t)
        for j in range(gait.stride):
            gait.apply(v, w)
            if j == 0 and t >= 0:
                # Same timestamp: gait input held from t, IMU state measured at t.
                rows.append(dict(t_s=t, request_v_mps=v, request_w_radps=w,
                                 cmd_v_mps=gait.forward_cmd, cmd_w_radps=gait.yaw_cmd,
                                 vx_mps=float(gait.speed[0]), wz_radps=float(gait.gyro[2]),
                                 x_m=float(body.xpos[0]), y_m=float(body.xpos[1]),
                                 yaw_rad=math.atan2(body.xmat[3], body.xmat[0])))
            mj.mj_step(m, d)
            mj.mj_forward(m, d)
    return rows, gait.metadata


def metrics(rows):
    series = {k: np.array([row[k] for row in rows]) for k in rows[0]}
    np.testing.assert_allclose(np.diff(series["t_s"]), DT)
    assert all(np.isfinite(a).all() for a in series.values())
    result = {}
    for name in ("cmd_v_mps", "cmd_w_radps", "vx_mps", "wz_radps"):
        delta = np.abs(np.diff(series[name]))
        t = series["t_s"][1:]
        start = .5 if name.endswith("_mps") else 4.5
        stop = start + 2.
        result[name] = dict(max_step=float(delta.max()), mean_step=float(delta.mean()),
                            max_step_at_s=float(t[np.argmax(delta)]),
                            start_step_max=float(delta[(t >= start) & (t < start+1.)].max()),
                            stop_step_max=float(delta[(t >= stop) & (t < stop+1.)].max()),
                            sd_step=float(delta.std(ddof=1)), min_step=float(delta.min()),
                            mean_without_largest=float(np.sort(delta)[:-1].mean()))
    a, b = [rows[round(t / DT)] for t in (2.5, 6.5)]
    result["max_braking_displacement_m"] = max(
        math.hypot(r["x_m"]-a["x_m"], r["y_m"]-a["y_m"]) for r in rows if 2.5 <= r["t_s"] <= 4.)
    result["max_braking_rotation_rad"] = max(
        abs(r["yaw_rad"]-b["yaw_rad"]) for r in rows if r["t_s"] >= 6.5)
    return result


def plot(trials):
    image = Image.new("RGB", (1440, 820), "white")
    pen = ImageDraw.Draw(image)
    ink, gray, old, new = "#18334a", "#536a7d", "#bf5c32", "#007974"

    def text(x, y, value, size=21, color=ink, anchor="lm"):
        pen.text((x, y), value, fill=color, anchor=anchor,
                 font=ImageFont.truetype(FONT, size, index=2))

    text(42, 45, "Go1 载药起停时的指令和机身响应", 34)
    for i, (label, color) in enumerate((("导航请求", gray), ("原门槛", old), ("速度斜坡", new))):
        x = 855 + 185*i
        pen.line((x, 45, x+43, 45), fill=color, width=4)
        text(x+54, 44, label, 22, color)
    axes = (("前进指令  (m/s)", "cmd_v_mps", "request_v_mps", .1),
            ("转向指令  (rad/s)", "cmd_w_radps", "request_w_radps", .25),
            ("机身前向速度  (m/s)", "vx_mps", None, .1),
            ("机身偏航角速度  (rad/s)", "wz_radps", None, .25))
    for i, (title, key, ref, step) in enumerate(axes):
        start = 4 * (i % 2)
        left, top = 108 + 694*(i % 2), 148 + 311*(i // 2)
        width, height = 580, 214
        text(left, top-36, title, 23)
        pair = [[r for r in rows if start <= r["t_s"] <= start+4] for rows in trials]
        ys = [r[key] for rows in pair for r in rows]
        lo, hi = math.floor(min(0., *ys) / step), math.ceil(max(ys) / step)

        def x(t):
            return round(left + (t-start)*width/4)

        def y(v):
            return round(top + height*(hi-v/step)/(hi-lo))

        for j in range(lo, hi+1):
            v = j * step
            pen.line((left, y(v), left+width, y(v)), "#d8e1e6", 2)
            text(left-12, y(v), f"{v:.2f}", 18, gray, "rm")
        for t in range(start, start+5):
            pen.line((x(t), top, x(t), top+height), "#e3eaee", 1)
            text(x(t), top+height+21, str(t), 20, gray, "mm")
        for rows, field, color in ((pair[0], ref, gray), (pair[0], key, old), (pair[1], key, new)):
            if field:
                pen.line([(x(r["t_s"]), y(r[field])) for r in rows], color,
                         3 if field == ref else 4, joint="curve")
    text(720, 745, "仿真时间（秒）", 23, anchor="mm")
    text(720, 787, "每 20 ms 采样一次，机身速度取自本体传感器，未做平滑。第 2.5 秒和第 6.5 秒发出停车请求。",
         21, gray, "mm")
    image.save(FIG)


def main():
    cv2.setNumThreads(1)
    folder = new_run_directory("ramp_101", category="go1_policy")
    result = dict(seed=SEED, cargo="green", sample_dt_s=DT, warmup_s=1.,
                  mujoco=mj.__version__, opencv=cv2.__version__)
    trials = []
    for name, cls in (("legacy", LegacyGait), ("ramp", policy.PretrainedGait)):
        rows, metadata = measure(cls)
        if name == "ramp":
            result["gait"] = metadata
        with (folder / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        trials.append(rows)
        result[name] = metrics(rows)
        print(name, result[name])
    (folder / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",
                                        encoding="utf-8")
    plot(trials)
    print(folder.relative_to(ROOT))


if __name__ == "__main__":
    main()
