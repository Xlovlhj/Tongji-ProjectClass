"""Plan around the actual hospital walls, steer a Go1 from its measured pose."""

import math

from navigation import GRID_M, NoPath, _astar, _clear, _approach


CLEARANCE_M = .60
EXIT_X_M = 1.45
# At the pharmacy table the legs can proceed straight but not turn. These
# extents include the swing of the feet and the four basket marker boards.
FRONT_M, REAR_M, HALF_WIDTH_M = .48, .38, .23
MAX_FORWARD = .40
MAX_YAW_RATE = .70
WAYPOINT_RADIUS = .105


def plan(start, goal, obstacles):
    """Validate the dock sweep, then search on the same 5 cm grid as module 4.

    Each obstacle is a world rectangle, including the solid side of each door.
    Preserve the straight exit even if the first corner is visible from the dock.
    """
    start, goal = tuple(map(float, start)), tuple(map(float, goal))
    if len(start) != 2 or len(goal) != 2 or not all(map(math.isfinite, start + goal)):
        raise ValueError("Expected finite XY positions")
    if start[0] >= EXIT_X_M or start == goal:
        raise NoPath("Expected a delivery from the pharmacy")
    exit_xy = (EXIT_X_M, start[1])
    inflated = []
    for left, bottom, right, top in obstacles:
        if not (left <= right and bottom <= top and all(map(math.isfinite, (left, bottom, right, top)))):
            raise ValueError("Invalid obstacle bounds")
        if (left <= EXIT_X_M + FRONT_M and right >= start[0] - REAR_M
                and bottom <= start[1] + HALF_WIDTH_M and top >= start[1] - HALF_WIDTH_M):
            raise NoPath("Blocked departure from the pharmacy")
        inflated.append((left - CLEARANCE_M, bottom - CLEARANCE_M,
                         right + CLEARANCE_M, top + CLEARANCE_M))
    if not _clear(exit_xy, exit_xy, inflated) or not _clear(goal, goal, inflated):
        raise NoPath("Insufficient turning room at exit or destination")
    path = [start, exit_xy]
    raw = _astar(exit_xy, goal, inflated)
    i = 0
    while i < len(raw) - 1:
        for j in range(len(raw) - 1, i, -1):
            if _clear(raw[i], raw[j], inflated):
                path.append(raw[j])
                i = j
                break
        else:
            raise NoPath("Insufficient clearance on a grid edge")
    return path


class Follower:
    """Turn before moving through the next doorway, slow down near the bed."""

    def __init__(self, path, dt=.01):
        if len(path) < 2 or not math.isfinite(dt) or dt <= 0:
            raise ValueError("Need a route and a positive controller period")
        self.path = path
        self.dt = dt
        self.index = 1
        self.forward = self.yaw_rate = 0.
        self.done = False

    def command(self, x, y, yaw):
        if not all(map(math.isfinite, (x, y, yaw))):
            raise ValueError("Invalid carrier pose")
        forward = rate = 0.
        while self.index < len(self.path):
            tx, ty = self.path[self.index]
            d = math.hypot(tx - x, ty - y)
            # Avoid orbiting an intermediate waypoint due to footfall motion.
            final = self.index == len(self.path) - 1
            if d <= (.085 if final else WAYPOINT_RADIUS):
                self.index += 1
                continue
            error = math.remainder(math.atan2(ty - y, tx - x) - yaw, math.tau)
            rate = max(-MAX_YAW_RATE, min(MAX_YAW_RATE, 2.1 * error))
            alignment = min(1., max(0., (.35 - abs(error)) / .22))
            forward = alignment * min(MAX_FORWARD, 1.3 * d)
            break
        self.forward = _approach(self.forward, forward, .85 * self.dt)
        self.yaw_rate = _approach(self.yaw_rate, rate, 2.2 * self.dt)
        self.done = self.index == len(self.path) and self.forward == self.yaw_rate == 0.
        return self.forward, self.yaw_rate
