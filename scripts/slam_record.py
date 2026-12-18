"""Live scan recording, independent pose error measurement and mapping replay."""
import math

import cv2
import numpy as np

from laser_slam import SCAN_PERIOD
from run_pick_place import save_rgb
from slam_navigation import GRID_M, ORIGIN, OccupancyGrid


class ScanLog:
    """The estimator never reads this logger, which also scores simulated poses."""

    def __init__(self, output, show, goal):
        self.output = output
        self.show = show
        self.goal = goal
        self.frames = []
        self.estimates = []
        self.paths = []
        self.last_scan = None
        self.video = None
        if show.args.video or getattr(show.args, "slam_video", False):
            self.video = cv2.VideoWriter(str(output / "slam.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                          1 / SCAN_PERIOD, (960, 640))
            if not self.video.isOpened():
                raise OSError("无法创建激光建图录像")
            show.stack.callback(self.video.release)

    def capture(self, t, front, scan, grid, nav, truth, *, final=False):
        angles, ranges, hits = scan
        self.estimates.append(tuple(front.pose[:2]))
        rest = nav.remaining(front.pose[:2])
        self.paths.append(rest)
        self.frames.append((t, front.pose, front.origin, front.odom_pose, front.matched,
                            ranges, hits, truth, len(nav.plans)))
        self.last_scan = angles
        self.render(grid, first=len(self.frames)==1, final=final)

    def render(self, grid, *, first=False, final=False):
        from slam_display import render_map
        t, pose, origin, _, _, ranges, hits, _, plans = self.frames[-1]
        args = (grid, pose, origin, self.last_scan, ranges, hits, self.paths[-1],
                self.estimates, self.goal)
        keys = dict(time_s=t, replans=plans)
        if self.show.video is not None or self.show.viewer is not None:
            self.show.laser_frame = render_map(*args, **keys, compact=True)
        half = len(self.frames) == 1 + round(25./SCAN_PERIOD)
        if first or half or final or self.video is not None:
            frame = render_map(*args, **keys)
            if first:
                save_rgb(self.output / "slam_first.png", frame)
            if half:
                save_rgb(self.output / "slam_corridor.png", frame)
            if final:
                save_rgb(self.output / "slam_final.png", frame)
            if self.video is not None and not final:
                self.video.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    def finish(self, grid, nav, result):
        if not self.frames:
            return
        self.render(grid, final=True)
        t, poses, origins, odometry, matched, ranges, hits, truth, plans = map(np.asarray, zip(*self.frames))
        np.savez_compressed(self.output / "slam_scans.npz", elapsed_s=t, pose=poses, origin=origins,
                            odometry=odometry, matched=matched, angles=self.last_scan,
                            ranges=ranges, hits=hits, plans=plans, goal=self.goal, grid=grid,
                            cell_m=GRID_M, grid_origin_m=ORIGIN,
                            path_lengths=np.array(list(map(len, self.paths))),
                            path_xy=np.array([xy for p in self.paths for xy in p]).reshape(-1, 2))
        error = np.linalg.norm(poses[:, :2] - truth[:, :2], axis=1)
        raw = np.linalg.norm(odometry[:, :2] - truth[:, :2], axis=1)
        yaw = abs(np.remainder(poses[:, 2] - truth[:, 2] + math.pi, math.tau) - math.pi)
        result["slam"] = dict(scans=len(t), beam_count=len(self.last_scan), matches=int(matched.sum()),
                              plans=nav.plans, replan_count=max(len(nav.plans)-1, 0),
                              known_free=int((grid==0).sum()), occupied=int((grid==1).sum()),
                              unknown=int((grid<0).sum()), initial_pose=poses[0].tolist(),
                              last_pose=poses[-1].tolist(), archive="slam_scans.npz")
        result["slam_evaluation_only"] = dict(
            mean_xy_mm=float(error.mean()*1000), max_xy_mm=float(error.max()*1000),
            last_xy_mm=float(error[-1]*1000), last_odom_xy_mm=float(raw[-1]*1000),
            max_yaw_deg=float(np.rad2deg(yaw.max())), last_scan_elapsed_s=float(t[-1]))


def replay_grid(record):
    """Reconstruct every grid from the persisted scans, without a hospital or MuJoCo state."""
    image = OccupancyGrid()
    angles = record["angles"]
    for n,(origin, pose, ranges, hits, matched) in enumerate(zip(
            record["origin"], record["pose"], record["ranges"], record["hits"],record["matched"])):
        if n == 0 or matched:
            image.update(origin, pose[2], angles, ranges, hits)
        yield image.grid
