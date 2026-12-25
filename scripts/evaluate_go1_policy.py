"""离线复核 Go1 预训练策略。用归档千问决定装药，再进行双相机配送。"""
import argparse
import csv
import hashlib
import json
import math
import sys
import time
from contextlib import ExitStack, closing

from run_pick_place import ROOT, new_run_directory, save_rgb, use_project_environment
from run_handoff import write_json
from qwen_select import Selector, validate

if __name__ == "__main__":
    use_project_environment()

import cv2
import numpy as np


ARCHIVE = ROOT / "output/dual_camera/20261223T073414_698390Z_101_BED_02"
INSTRUCTION = "把糖浆瓶送到2号床"
LEGS = ("FR", "FL", "RR", "RL")
FRAME_DT = .01
FPS = 20
NFRAMES = 140


class ArchivedSelector(Selector):
    """Reuse only the semantic decision. All coordinates come from the fresh wrist view."""

    def __init__(self, args):
        super().__init__(args, None)

    def choose(self, rgb, depth, calibration):
        from dual_vision import numbered_input

        self.info.update(replay=True, api_calls=0, source=ARCHIVE.relative_to(ROOT).as_posix(),
                         camera=calibration, status="REPLAY_REJECTED")
        try:
            archived = json.loads((ARCHIVE / "result.json").read_text(encoding="utf-8"))
            saved = json.loads((ARCHIVE / "qwen_decision.json").read_text(encoding="utf-8"))
            if (archived["run_id"] != ARCHIVE.name or archived["seed"] != 101
                    or archived["qwen"] != saved or saved["status"] != "ACCEPTED"
                    or saved["instruction"] != self.instruction or saved["bed"] != self.bed
                    or saved["model"] != self.model or saved["decision"]["slot"] != 4
                    or saved["colors"] != self.info["colors"]
                    or saved["distractors"] != self.extra_count):
                raise ValueError("ARCHIVE_ORDER_MISMATCH")

            self.input_frame, self.ordered = numbered_input(rgb, depth, calibration)
            bgr = cv2.cvtColor(self.input_frame, cv2.COLOR_RGB2BGR)
            path = self.output / "qwen_input.jpg"
            if not cv2.imwrite(str(path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 94]):
                raise OSError(path)
            self.info.update(candidate_count=len(self.ordered),
                             slots_xy_m=[o["center_xy_m"] for o in self.ordered])
            self.verify(path, rgb, archived["observations"])
            self.picked = validate(saved["decision"], self.ordered, self.target, self.bed)
            self.confirmed_label = self.target
            self.status = "OFFLINE_REPLAY"
            self.info.update(status=self.status, decision=saved["decision"],
                             elapsed_s=saved["elapsed_s"], latency_source="archive")
            print("离线复用千问记录，4 号糖浆瓶，2 号床。未调用 API。", flush=True)
            return self.picked
        finally:
            write_json(self.output / "qwen_decision.json", self.info)

    def verify(self, path, rgb, reference):
        # EGL implementations differ slightly in rasterization, even with identical fixtures.
        # Check individual objects as well as the whole image, including the numbered overlay.
        if len(reference) != len(self.ordered) or len(reference) != 5:
            raise ValueError("ARCHIVE_COUNT_MISMATCH")
        old = cv2.imread(str(ARCHIVE / path.name))
        current = cv2.imread(str(path))
        raw = cv2.imread(str(ARCHIVE / "pickup_rgb.png"))
        if old is None or raw is None or old.shape != current.shape or raw.shape != rgb.shape:
            raise ValueError("ARCHIVE_IMAGE_SHAPE")
        delta = cv2.absdiff(raw, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        errors = []
        for ref, obj in zip(reference, self.ordered):
            x, y, w, h = ref["box_px"]
            if ref["slot"] != obj["slot"]:
                raise ValueError("ARCHIVE_SLOT_MISMATCH")
            errors.append(dict(slot=obj["slot"], rgb_mae=float(delta[y:y+h, x:x+w].mean()),
                               xy_m=math.dist(ref["center_xy_m"], obj["center_xy_m"]),
                               height_m=abs(ref["height_m"] - obj["height_m"])))
        mae = float(cv2.absdiff(old, current).mean())
        archived_bytes = (ARCHIVE / path.name).read_bytes()
        self.info["input_check"] = dict(
            jpeg_identical=path.read_bytes() == archived_bytes,
            archive_jpeg_sha256=hashlib.sha256(archived_bytes).hexdigest(),
            jpeg_mae=mae, per_object=errors, max_jpeg_mae=3, max_object_mae=5,
            max_geometry_error_m=.001)
        if not (mae <= 3 and all(e["rgb_mae"] <= 5 and max(e["xy_m"], e["height_m"]) <= .001
                                 for e in errors)):
            raise ValueError("ARCHIVE_INPUT_MISMATCH")


class Diagnostics:
    """Read-only observer called after mj_forward. Body pose is for analysis and film only."""

    def __init__(self, session, output, clip):
        self.clip = clip
        self.dt = float(session.m.opt.timestep)
        self.stride = round(FRAME_DT / self.dt)
        if not math.isclose(self.stride * self.dt, FRAME_DT):
            raise ValueError("UNSUPPORTED_SAMPLE_INTERVAL")
        self.feet = [session.m.geom("go1_" + leg).id for leg in LEGS]
        self.knee = session.m.actuator("go1_FR_calf").id
        self.rows, self.poses = [], []
        self.writer = csv.writer(output)
        self.fields = ["sim_s", "v_cmd_mps", "w_cmd_radps", "FR_calf_target_rad",
                       "FR_calf_actual_rad", "FR_calf_servo_cmd_rad", "FR_calf_torque_Nm",
                       "body_x_m", "body_y_m", "body_z_m", "body_yaw_rad", "body_tilt_rad",
                       *[leg + "_contact" for leg in LEGS], "inference", "FR_calf_action"]
        self.writer.writerow(self.fields)
        self.controller = None
        self.count = 0
        self.max_tilt = 0.
        self.knee_squared_error = 0.
        self.support_steps = [0] * 5

    def __call__(self, session):
        gait, d = session.gait, session.d
        if self.controller is None:
            self.controller = type(gait).__module__ + "." + type(gait).__name__
            if (getattr(gait, "metadata", {}).get("mode") != "pretrained"
                    or gait.motors[2] != self.knee):
                raise ValueError("UNEXPECTED_POLICY_OR_JOINT_ORDER")
        body = d.body("go1_trunk")
        yaw = math.atan2(body.xmat[3], body.xmat[0])
        tilt = math.acos(max(-1., min(1., float(body.xmat[8]))))
        self.max_tilt = max(self.max_tilt, tilt)
        contacts = d.contact.geom
        on_floor = (d.contact.efc_address >= 0) & (contacts == session.floor).any(axis=1)
        support = set(contacts[on_floor].ravel())
        feet_down = [int(i in support) for i in self.feet]
        self.support_steps[sum(feet_down)] += 1
        target, actual = float(gait.targets[2]), float(d.qpos[gait.q[2]])
        self.knee_squared_error += (target - actual)**2
        row = [round(d.time, 6), gait.forward_cmd, gait.yaw_cmd, target, actual,
               d.ctrl[self.knee], d.actuator_force[self.knee], *body.xpos, yaw, tilt, *feet_down,
               gait.metadata["inferences"], float(gait.last_action[2])]
        self.writer.writerow(row)
        if self.clip and self.count % self.stride == 0:
            self.rows.append(row)
            self.poses.append(d.qpos.copy())
        self.count += 1

    def summary(self):
        return dict(controller=self.controller, csv="gait.csv", steps=self.count, dt_s=self.dt,
                    max_tilt_rad=self.max_tilt, steps_by_number_of_feet_down=self.support_steps,
                    FR_calf_rmse_rad=math.sqrt(self.knee_squared_error / self.count) if self.count else None,
                    pose_for_analysis_only=True)

    def segment(self):
        # Prefer the straight approach to the second ward, independent of arrival time.
        if len(self.rows) < NFRAMES:
            raise ValueError("CLIP_INSUFFICIENT_SAMPLES")
        rows = np.asarray(self.rows)
        candidates = []
        for i in range(0, len(rows) - NFRAMES + 1, 5):
            part = rows[i:i+NFRAMES]
            xy, yaw = part[:, 7:9], np.unwrap(part[:, 10])
            if (part[:, 1].min() < .15 or np.ptp(yaw) > .15 or part[:, 11].max() > .22
                    or np.linalg.norm(xy[-1]-xy[0]) < .2):
                continue
            score = np.linalg.norm(xy.mean(axis=0) - [8.65, -2.25]) + np.ptp(yaw)
            candidates.append((score, i))
        if not candidates:
            raise ValueError("CLIP_NO_STRAIGHT_SEGMENT")
        i = min(candidates)[1]
        return self.rows[i:i+NFRAMES], self.poses[i:i+NFRAMES]


def render_clip(model, out, log):
    """Use a fresh render context only after navigation and diagnostics have finished."""
    import imageio_ffmpeg
    import mujoco as mj
    from render_briefing import photo, setup_lighting

    rows, poses = log.segment()
    with (out / "gait_video.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["video_frame", *log.fields])
        writer.writerows([i, *row] for i, row in enumerate(rows))
    xy = np.asarray(rows)[:, 7:9]
    t = np.arange(NFRAMES)
    fit = np.polyfit(t, xy, 1)
    track = t[:, None] * fit[0] + fit[1]
    az = math.degrees(math.atan2(*fit[0, ::-1])) + 106
    setup_lighting(model)
    model.vis.headlight.ambient[:] = [.39, .39, .40]
    model.vis.headlight.diffuse[:] = [.38, .39, .39]
    model.light_dir[0] = [-.01, .35, -.94]
    model.light_diffuse[0] = [.30, .29, .26]
    model.vis.quality.shadowsize = 2048
    movie = out / "gait.mp4"
    width, height = 960, 720
    stream = imageio_ffmpeg.write_frames(
        str(movie), (width, height), fps=FPS, codec="libx264", pix_fmt_out="yuv420p",
        quality=None, macro_block_size=1,
        output_params=["-crf", "16", "-preset", "fast", "-movflags", "+faststart", "-threads", "4"])
    poster = int(np.argmin(np.asarray(rows)[:, 4]))
    with mj.Renderer(model, height=height, width=width) as renderer, closing(stream):
        stream.send(None)
        for i, pose in enumerate(poses):
            look = np.array([*track[i], .284])
            model.light_pos[0] = look + [.02, -.65, 1.72]
            frame = photo(model, renderer, pose, look, az, -24, 1.405, 32)
            if i == poster:
                save_rgb(out / "poster.png", frame)
            stream.send(frame.tobytes())
    video = cv2.VideoCapture(str(movie))
    try:
        if video.get(cv2.CAP_PROP_FPS) != FPS or not all(video.grab() for _ in rows):
            raise ValueError("CLIP_VERIFICATION_FAILED")
    finally:
        video.release()
    return dict(file=movie.name, csv="gait_video.csv", poster="poster.png", poster_frame=poster,
                start_sim_s=rows[0][0], end_exclusive_sim_s=round(rows[-1][0] + FRAME_DT, 6),
                frame_dt_s=FRAME_DT, frames=NFRAMES, fps=FPS, slowdown=1/(FPS * FRAME_DT),
                duration_s=NFRAMES/FPS, distance_m=float(np.linalg.norm(xy[-1]-xy[0])))


def save_result(out, result):
    # A numerical failure must not prevent the diagnostic record from being written.
    raw = json.dumps(result, default=lambda a: a.tolist())
    write_json(out / "result.json", json.loads(raw, parse_constant=lambda _: None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", action="store_true", help="输出平地行走片段，5 倍慢放")
    parser.add_argument("--web", action="store_true", help="记录双相机与建图帧，生成单文件回放 demo.html")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.seed, args.target, args.bed = 101, "green", "BED_02"
    args.gait, args.instruction, args.scenario = "pretrained", INSTRUCTION, "normal"
    args.distractors, args.colors = 2, ["white"] * 3
    args.handoff_only = args.video = args.view = False
    args.qwen_selector = ArchivedSelector(args)
    out = new_run_directory("pretrained_101_BED_02", category="go1_policy")
    print(out, flush=True)
    start = time.monotonic()
    stamps, poses = [], []
    r = dict(run_id=out.name, seed=args.seed, bed=args.bed, gait_requested=args.gait,
             handoff_only=False, passed=False, loading_ok=False, arrival_ok=False,
             failure=None, mode="offline_qwen_replay", api_calls=0,
             archive=ARCHIVE.relative_to(ROOT).as_posix(), clip_requested=args.clip, web_requested=args.web)
    session = log = None
    try:
        from dual_mission import Session
        with ExitStack() as stack:
            session = Session(args, out, r, stack)
            if args.web or args.clip:
                record = session.record

                def snapshot(*a, **kw):
                    # This buffer is used only for secondary presentation cameras.
                    t = round(session.d.time, 6)
                    if not stamps or t >= stamps[-1] + .1 - 1e-6 or (kw.get("force") and t > stamps[-1]):
                        stamps.append(t)
                        poses.append(session.d.qpos.copy())
                    return record(*a, **kw)

                session.record = snapshot
            session.load()
            f = stack.enter_context((out / "gait.csv").open("w", encoding="utf-8", newline=""))
            log = Diagnostics(session, f, args.clip)
            session.gait_observer = log
            session.navigate()
            if not log.count or not r["arrival_ok"]:
                raise ValueError("MISSING_POLICY_OBSERVATIONS_OR_ARRIVAL")
            r["passed"] = True
    except (Exception, KeyboardInterrupt) as exc:
        r.update(failure=str(exc) or type(exc).__name__, error_type=type(exc).__name__,
                 failed_stage=session.phase if session else "initialization")
    finally:
        r.update(wall_s=round(time.monotonic() - start, 3),
                 sim_s=round(session.d.time, 6) if session else 0.)
        if session:
            r["timing"] = session.clock.stats(session.d.time)
        if log is not None:
            r["diagnostics"] = log.summary()
        if poses:
            np.savez_compressed(out / "side_poses.npz", sim_s=stamps, qpos=poses)
            r["side_poses_for_display_only"] = "side_poses.npz"
        save_result(out, r)
    if args.web and r.get("frames"):
        try:
            from dual_web import export
            export(out, web=True, mp4=False)
            r["web"] = "demo.html"
        except Exception as exc:
            r["web_error"] = f"{type(exc).__name__}: {exc}"
        save_result(out, r)
    if r["passed"] and args.clip:
        try:
            r["clip"] = render_clip(session.m, out, log)
        except Exception as exc:
            r["clip_error"] = f"{type(exc).__name__}: {exc}"
        save_result(out, r)
    errors = [r[k] for k in ("web_error", "clip_error") if k in r]
    print("PASS" if r["passed"] else r["failure"], *errors, out, flush=True)
    return 0 if r["passed"] and not errors else 1


if __name__ == "__main__":
    sys.exit(main())
