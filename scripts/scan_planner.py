"""Online A* on a SLAM occupancy grid. XY is in metres in the map frame.

Unknown space is traversable at extra cost for planning. The controller must
only execute the observed prefix and check for newly occupied cells en route.
"""
import heapq
import math

import cv2
import numpy as np

from navigation import GRID_M, NoPath


ORIGIN = (-4., -7.)
CLEARANCE_M = .525
PREFERRED_M = .85
UNKNOWN_PENALTY = .30
SQRT2 = math.sqrt(2.)
INF = math.inf


def _pixel(point):
    x, y = point
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("Expected finite map coordinates")
    return (x - ORIGIN[0]) / GRID_M, (y - ORIGIN[1]) / GRID_M


def _index(p, width, height):
    i, j = map(round, p)
    if not (0 <= i < width and 0 <= j < height):
        raise NoPath("Point outside the SLAM grid")
    return j*width + i


def _costs(grid, weighted):
    # Leave a solid border for the robot footprint and the eight-neighbour search.
    free = (grid != 1).astype(np.uint8)
    free[[0, -1], :] = free[:, [0, -1]] = 0
    dist = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * GRID_M
    if weighted:
        near = np.maximum(0., (PREFERRED_M - dist) / (PREFERRED_M - CLEARANCE_M))
        cost = 1. + .85 * near**2 + UNKNOWN_PENALTY * (grid < 0)
    else:
        cost = np.ones_like(dist)
    cost[dist <= CLEARANCE_M] = INF
    return cost.ravel()


def _line_cost(a, b, cost, w):
    """Traverse the line one cell at a time in pixel space.

    tx and ty are the fractions of the segment at the next vertical and
    horizontal cell boundaries. Charge for the length inside each cell.
    At a grid corner the two side neighbours must also be traversable.
    """
    i, j = map(round, a)
    end_i, end_j = map(round, b)
    k = j*w + i
    dx, dy = b[0] - a[0], b[1] - a[1]
    sx, sy = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
    ux, uy = (1/abs(dx) if dx else INF), (1/abs(dy) if dy else INF)
    tx = (i + .5*sx - a[0])/dx if dx else INF
    ty = (j + .5*sy - a[1])/dy if dy else INF
    t = total = 0.
    while True:
        if cost[k] == INF:
            return INF
        if i == end_i and j == end_j:
            return (total + (1.-t)*cost[k]) * math.hypot(dx, dy)
        if i == end_i:
            tx = INF
        if j == end_j:
            ty = INF
        new = min(tx, ty)
        total += (new - t) * cost[k]
        t = new
        if abs(tx-ty) < 1e-10 and (cost[k+sx] == INF or cost[k+sy*w] == INF):
            return INF
        if tx == new:
            i, k, tx = i+sx, k+sx, tx+ux
        if ty == new:
            j, k, ty = j+sy, k+sy*w, ty+uy


def is_clear(grid, path):
    """False if an inflated return blocks any part of the remaining polyline."""
    h, w = grid.shape
    points = [_pixel(p) for p in path]
    if not points:
        return True
    try:
        for p in points:
            _index(p, w, h)
    except NoPath:
        return False
    cost = _costs(grid, weighted=False)
    if len(points) == 1:
        return bool(cost[_index(points[0], w, h)] < INF)
    return all(_line_cost(a, b, cost, w) < INF for a, b in zip(points, points[1:]))


def _astar(start, goal, cost, w):
    """Eight-neighbour A* with octile distance, no diagonal corner cutting."""
    gj, gi = divmod(goal, w)
    distance = [INF] * len(cost)
    distance[start] = 0.
    parent = [-1] * len(cost)
    queue = [(0., 0., start)]
    moves = [(1, 1., 0, 0), (-1, 1., 0, 0), (w, 1., 0, 0), (-w, 1., 0, 0)]
    moves += [(dy+dx, SQRT2, dx, dy) for dx in (-1, 1) for dy in (-w, w)]
    while queue:
        _, g, k = heapq.heappop(queue)
        if g > distance[k]:
            continue
        if k == goal:
            path = []
            while k != -1:
                path.append((k % w, k // w))
                k = parent[k]
            return path[::-1]
        for step, length, side_x, side_y in moves:
            n = k + step
            if cost[n] == INF or (side_x and (cost[k+side_x] == INF or cost[k+side_y] == INF)):
                continue
            new = g + length * .5 * (cost[k]+cost[n])
            if new < distance[n]:
                distance[n], parent[n] = new, k
                dx, dy = abs(n % w - gi), abs(n // w - gj)
                heuristic = max(dx, dy) + (SQRT2 - 1.)*min(dx, dy)
                heapq.heappush(queue, (new + heuristic, new, n))
    raise NoPath("No route through the SLAM occupancy grid")


def plan(grid, start, goal):
    """Plan from the current SLAM estimate to the requested bed's parking point."""
    h, w = grid.shape
    start, goal = tuple(map(float, start)), tuple(map(float, goal))
    a, b = _pixel(start), _pixel(goal)
    s, g = _index(a, w, h), _index(b, w, h)
    cost = _costs(grid, weighted=True).tolist()
    if cost[s] == INF or cost[g] == INF:
        raise NoPath("Insufficient clearance at start or goal")
    raw = _astar(s, g, cost, w)
    # Keep exact end points. Include their cell centres in the candidate path
    # so even a fractional start cannot clip the corner of an occupied cell.
    pts = [a, *raw, b]
    cumulative = [0.]
    for p, q in zip(pts, pts[1:]):
        cumulative.append(cumulative[-1] + _line_cost(p, q, cost, w))
    # Pull straight segments without sacrificing the preference for wide gaps.
    result = [start]
    i = 0
    while i < len(pts)-1:
        for j in range(len(pts)-1, i, -1):
            shortcut = _line_cost(pts[i], pts[j], cost, w)
            if shortcut < INF and shortcut <= 1.02*(cumulative[j]-cumulative[i]) + .25:
                x, y = pts[j]
                result.append((ORIGIN[0]+x*GRID_M, ORIGIN[1]+y*GRID_M))
                i = j
                break
        else:
            raise NoPath("No clear shortcut along the grid route")
    result[-1] = goal
    return result
