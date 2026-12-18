"""2-D evidence grid and online navigation. No simulator or hospital layout inputs."""
import math

import cv2
import numpy as np

from hospital_nav import Follower, NoPath, EXIT_X_M
from navigation import GRID_M


SHAPE = (280, 400)
ORIGIN = np.array([-4., -7.])
UNSEEN, FREE, OCCUPIED = -1, 0, 1


def cells(xy):
    return np.rint((np.asarray(xy)-ORIGIN)/GRID_M).astype(np.int32)


class OccupancyGrid:
    """Inverse sensor model. One free or occupied vote per cell per scan."""

    def __init__(self):
        self.evidence = np.zeros(SHAPE, np.int16)
        self.grid = np.full(SHAPE, UNSEEN, np.int8)

    def update(self, origin, yaw, angles, ranges, hits):
        if not (np.isfinite([*origin, yaw]).all() and angles.shape == ranges.shape == hits.shape):
            raise ValueError("Invalid scan geometry")
        ok = np.isfinite(ranges) & np.isfinite(angles) & (ranges > .0)
        if ok.sum() < 3:
            raise NoPath("No valid range scan")
        angles, ranges, hits = angles[ok] + yaw, ranges[ok], hits[ok].astype(bool)
        endpoint = origin + ranges[:, None] * np.column_stack((np.cos(angles), np.sin(angles)))
        px, py = cells(origin)
        if not (0 <= px < SHAPE[1] and 0 <= py < SHAPE[0]):
            raise NoPath("Outside allocated SLAM grid")
        ends = cells(endpoint)
        free = np.zeros(SHAPE, np.uint8)
        occupied = np.zeros_like(free)
        # Rasterize *only* to the first return (or max range on a miss).
        # OpenCV clips lines at the grid boundaries. Close adjacent hits on
        # the same surface to avoid one-cell holes between long beams.
        rays = np.empty((len(ends), 2, 2), np.int32)
        rays[:, 0] = px, py
        rays[:, 1] = ends
        cv2.polylines(free, rays, False, 1, 1, cv2.LINE_8)
        continuous = hits & np.roll(hits, 1) & (np.linalg.norm(endpoint-np.roll(endpoint, 1, axis=0), axis=1) < .155)
        if continuous.any():
            edges = np.stack((ends, np.roll(ends, 1, axis=0)), axis=1)
            cv2.polylines(occupied, edges[continuous], False, 1, 1, cv2.LINE_8)
        u, v = ends.T
        keep = hits & (u >= 0) & (u < SHAPE[1]) & (v >= 0) & (v < SHAPE[0])
        occupied[v[keep], u[keep]] = 1
        self.evidence -= free
        self.evidence += 7*occupied
        np.clip(self.evidence, -4, 14, out=self.evidence)
        self.grid[:] = UNSEEN
        self.grid[self.evidence < 0] = FREE
        self.grid[self.evidence > 0] = OCCUPIED
        return self.grid


class OnlineRoute:
    """Commit only observed short motions. Distant path through unknown cells is tentative."""

    def __init__(self, goal, dt=.01):
        self.goal = tuple(goal)
        self.dt = dt
        self.follower = None
        self.committed = []
        self.plans = []
        self.path = []
        self.hold = False
        self.halted = False
        self.leaving_dock = True
        self.stalled_since = None

    def remaining(self, xy):
        if not self.follower or self.halted:
            return []
        return [tuple(xy), *self.follower.path[self.follower.index:]]

    def halt(self, pose):
        self.hold = self.halted = True
        if self.follower:
            self.path[:] = self.committed + self.follower.path[:self.follower.index] + [tuple(pose[:2])]

    def _install(self, path, t, reason):
        previous = self.follower
        follower = Follower(path, self.dt)
        if previous is not None:
            follower.forward, follower.yaw_rate = previous.forward, previous.yaw_rate
            self.committed.extend(previous.path[:previous.index])
        self.follower = follower
        self.plans.append(dict(elapsed_s=t, reason=reason, path_xy_m=path))
        self.path[:] = self.committed + path

    @staticmethod
    def _observed(grid, path, lookahead=.55):
        # Cells immediately ahead must have been traversed by at least one
        # beam. Allow a one-cell sampling gap, never an occupied cell.
        for a, b in zip(path, path[1:]):
            d = math.dist(a, b)
            for k in range(1, math.ceil(min(d, lookahead)/GRID_M)+1):
                point = np.array(a) + min(1., k*GRID_M/max(d, 1.e-9))*np.subtract(b, a)
                i, j = cells(point)
                area = grid[j-1:j+2, i-1:i+2]
                if area.shape != (3, 3) or (area == OCCUPIED).any() or not (area == FREE).any():
                    return False
            lookahead -= d
            if lookahead <= .0:
                break
        return True

    def update(self, grid, pose, t):
        import scan_planner
        xy = tuple(map(float, pose[:2]))
        if not self.follower:
            # Straight departure is local dock geometry, checked against the
            # first scan. Do not turn beside the manipulator.
            exit_point = (EXIT_X_M, xy[1])
            initial = [xy, exit_point]
            if not self._observed(grid, initial, 2.) or not scan_planner.is_clear(grid, initial):
                raise NoPath("Dock departure obstructed")
            self._install([xy, *scan_planner.plan(grid, exit_point, self.goal)], t, "first_scan")
        rest = self.remaining(xy)
        if len(rest) == 1:
            return
        if not scan_planner.is_clear(grid, rest):
            if self.leaving_dock:
                origin = self.follower.path[1]
                if not scan_planner.is_clear(grid, [xy, origin]):
                    raise NoPath("Departure lane obstructed")
                new = [xy, *scan_planner.plan(grid, origin, self.goal)]
            else:
                new = scan_planner.plan(grid, xy, self.goal)
            self._install(new, t, "new_obstacle")
        self.hold = not self._observed(grid, self.remaining(xy))
        if self.hold:
            if self.stalled_since is None:
                self.stalled_since = t
            if t-self.stalled_since > 1.:
                raise NoPath("Unobserved next segment")
        else:
            self.stalled_since = None

    def command(self, pose):
        if self.hold:
            self.follower.forward = self.follower.yaw_rate = 0.
            return 0., 0.
        speed = self.follower.command(*pose)
        if self.follower.index > 1:
            self.leaving_dock = False
        return speed
