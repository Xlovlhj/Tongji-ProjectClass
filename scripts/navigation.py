"""Module 4. Plan in world XY metres, command body forward m/s and yaw rad/s.

Algorithm reference: third_party/PythonRobotics/PathPlanning/AStar/a_star.py
(Atsushi Sakai and Nikos Kanargias, MIT). This implementation uses a heap,
closed AABBs, exact endpoint connectors and a separate dock departure check.
"""

import heapq
import math


GRID_M = .05
CLEARANCE_M = .32
EXIT_X_M = 1.0
# carrier_head extends 216 mm forward. The rear knee and toe pads also need
# room for their swing. At the table there is no space to rotate until exit.
FRONT_M, REAR_M, HALF_WIDTH_M = .24, .22, .13
MAX_FORWARD = .30
MAX_YAW_RATE = .75


class NoPath(Exception):
    """The vehicle must stay at the dock."""


def _clear(a, b, rectangles):
    """Slab intersection on the entire closed segment, including tangencies."""
    x, y = a
    dx, dy = b[0] - x, b[1] - y
    for left, bottom, right, top in rectangles:
        lo, hi = 0., 1.
        if dx:
            t0, t1 = (left - x) / dx, (right - x) / dx
            lo, hi = max(lo, min(t0, t1)), min(hi, max(t0, t1))
        elif not left <= x <= right:
            continue
        if dy:
            t0, t1 = (bottom - y) / dy, (top - y) / dy
            lo, hi = max(lo, min(t0, t1)), min(hi, max(t0, t1))
        elif not bottom <= y <= top:
            continue
        if lo <= hi:
            return False
    return True


def _astar(start, goal, inflated):
    """Use the exact exit as grid origin and connect the last cell to the bed."""
    x, y = start
    gx, gy = (goal[0] - x) / GRID_M, (goal[1] - y) / GRID_M
    xmin, xmax = min(0, math.floor(gx)), max(0, math.ceil(gx))
    ymin, ymax = min(0, math.floor(gy)), max(0, math.ceil(gy))
    blocked = set()
    for left, bottom, right, top in inflated:
        i0 = math.ceil((left - x) / GRID_M)
        i1 = math.floor((right - x) / GRID_M)
        j0 = math.ceil((bottom - y) / GRID_M)
        j1 = math.floor((top - y) / GRID_M)
        # Allow one free ring around the map, even on an unenclosed test map.
        xmin, xmax = min(xmin, i0 - 1), max(xmax, i1 + 1)
        ymin, ymax = min(ymin, j0 - 1), max(ymax, j1 + 1)
        blocked.update((i, j) for i in range(i0, i1 + 1) for j in range(j0, j1 + 1))

    def world(ij):
        return x + ij[0] * GRID_M, y + ij[1] * GRID_M

    cost = {(0, 0): 0.}
    parent = {}
    queue = [(math.hypot(gx, gy), 0., (0, 0))]
    while queue:
        _, distance, node = heapq.heappop(queue)
        if distance > cost[node]:
            continue
        i, j = node
        if max(abs(gx - i), abs(gy - j)) <= 1 and _clear(world(node), goal, inflated):
            reverse = [goal]
            if world(node) != goal:
                reverse.append(world(node))
            while node in parent:
                node = parent[node]
                reverse.append(world(node))
            return reverse[::-1]
        for di, dj in ((1, 0), (0, 1), (-1, 0), (0, -1),
                       (1, 1), (-1, 1), (-1, -1), (1, -1)):
            u, v = nxt = (i + di, j + dj)
            if nxt in blocked or not (xmin <= u <= xmax and ymin <= v <= ymax):
                continue
            # A diagonal requires both adjacent orthogonal moves to be free.
            if di and dj and ((u, j) in blocked or (i, v) in blocked):
                continue
            new = distance + math.hypot(di, dj)
            if new < cost.get(nxt, math.inf):
                cost[nxt] = new
                parent[nxt] = node
                heapq.heappush(queue, (new + math.hypot(gx - u, gy - v), new, nxt))
    raise NoPath("No connected route to the requested bed")


def plan(start, goal, obstacles):
    """Route from the +X facing handoff pose to an exact bed centre.

    Each obstacle is an axis-aligned (xmin, ymin, xmax, ymax) in metres.
    The swept rectangle at departure is narrower than the turning envelope.
    """
    start, goal = tuple(map(float, start)), tuple(map(float, goal))
    if len(start) != 2 or len(goal) != 2 or not all(map(math.isfinite, start + goal)):
        raise ValueError("Expected finite XY start and goal")
    if start[0] >= EXIT_X_M or start == goal:
        raise NoPath("Expected a delivery from the handoff dock")
    exit_xy = (EXIT_X_M, start[1])
    inflated = []
    for left, bottom, right, top in obstacles:
        if not (left <= right and bottom <= top and
                all(map(math.isfinite, (left, bottom, right, top)))):
            raise ValueError("Invalid obstacle bounds")
        if (left <= EXIT_X_M + FRONT_M and right >= start[0] - REAR_M
                and bottom <= start[1] + HALF_WIDTH_M and top >= start[1] - HALF_WIDTH_M):
            raise NoPath("Dock departure blocked")
        inflated.append((left - CLEARANCE_M, bottom - CLEARANCE_M,
                         right + CLEARANCE_M, top + CLEARANCE_M))
    if not _clear(exit_xy, exit_xy, inflated) or not _clear(goal, goal, inflated):
        raise NoPath("Insufficient turning room at exit or destination")
    path = [start, exit_xy]
    if exit_xy == goal:
        return path
    raw = _astar(exit_xy, goal, inflated)
    # Keep the exit mandatory. Only merge subsequent points when the whole
    # shortcut clears every expanded rectangle in continuous world space.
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


def _approach(value, target, step):
    return max(value - step, min(value + step, target))


class Follower:
    """Slow down before a corner and turn in place for large heading errors.

    'done' means the final zero command has been issued. Success additionally
    requires independent observations of the actual stop and payload.
    """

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
            if d <= .03:
                self.index += 1
                continue
            error = math.remainder(math.atan2(ty - y, tx - x) - yaw, math.tau)
            rate = max(-MAX_YAW_RATE, min(MAX_YAW_RATE, 2.2 * error))
            # Leave long straight segments at cruise, taper near each waypoint.
            alignment = min(1., max(0., (.20 - abs(error)) / .15))
            forward = alignment * min(MAX_FORWARD, 1.7 * d)
            break
        self.forward = _approach(self.forward, forward, .5 * self.dt)
        self.yaw_rate = _approach(self.yaw_rate, rate, 1.5 * self.dt)
        self.done = self.index == len(self.path) and self.forward == self.yaw_rate == 0.
        return self.forward, self.yaw_rate
