"""Render a metric laser SLAM view from estimates alone. Output is RGB."""

import math

import cv2
import numpy as np


WIDTH, HEIGHT = 960, 640
TOP, BOTTOM = 60, 588
SCALE = 48  # pixels per metre
CELL = .05
GRID_SHAPE = (280, 400)
GRID_ORIGIN = np.array([-4., -7.])
OFFSET = np.array([192., (BOTTOM-TOP)/2])  # map coordinates of (0, 0)
PPM = np.array([SCALE, -SCALE])

PANEL = (9, 21, 33)
INK = (232, 242, 250)
MUTED = (154, 180, 200)
UNKNOWN, FREE, OCCUPIED = (19, 35, 52), (50, 83, 108), (216, 234, 248)
COLORS = np.array([FREE, OCCUPIED, UNKNOWN], np.uint8)  # grid value -1 indexes the last row
RAY, HIT = (79, 183, 238), (255, 122, 88)
PLAN, TRACK, GOAL = (255, 206, 72), (50, 244, 189), (255, 117, 204)
AA = cv2.LINE_AA

# Project cell centres, including the sign change between grid Y and image Y.
# The 20 m wide view spans y = +/- 5.5 m. No floor plan is used.
LOOKUP = np.empty((BOTTOM-TOP, WIDTH, 2), np.int16)
LOOKUP[:, :, 0] = np.rint(((np.arange(WIDTH) - OFFSET[0]) / SCALE - GRID_ORIGIN[0]) / CELL)
LOOKUP[:, :, 1] = np.rint(((OFFSET[1] - np.arange(BOTTOM-TOP)[:, None]) / SCALE - GRID_ORIGIN[1]) / CELL)
GUIDES = np.zeros((BOTTOM-TOP, WIDTH, 3), np.uint8)
GUIDES[:, ::SCALE] = 12
GUIDES[int(OFFSET[1]) % SCALE::SCALE] = 12


def _pixels(xy):
    return np.rint(np.asarray(xy) * PPM + OFFSET).astype(np.int32)


def _line(xy):
    # Avoid drawing the same pixels thousands of times on a long recorded track.
    points = (np.asarray(xy) * PPM + OFFSET).astype(np.float32)
    return np.rint(cv2.approxPolyDP(points, .45, False)).astype(np.int32)


def _label(canvas, s, x, y, size, ink=INK, weight=1):
    cv2.putText(canvas, s, (x, y), cv2.FONT_HERSHEY_DUPLEX, size, ink, weight, AA)


def _panels(frame, compact, time_s, replans, returns, count, mapped):
    frame[:TOP] = frame[BOTTOM:] = PANEL
    if compact:
        _label(frame, "LIDAR SLAM", 20, 42, 1.10, INK, 2)
        _label(frame, f"{time_s:.1f} s", 412, 42, 1.04, INK, 2)
        _label(frame, f"A* PLANS  {replans}", 722, 42, .92, PLAN, 2)
        keys = [(HIT, "Hit"), (PLAN, "A*"), (TRACK, "Track"), (GOAL, "Goal")]
    else:
        _label(frame, "2D LIDAR SLAM", 21, 28, .74)
        _label(frame, "Occupancy grid    /    5 cm per cell", 21, 48, .41, MUTED)
        for x, title, value in [(339, "ELAPSED", f"{time_s:.1f} s"),
                                (478, "LASER HITS", f"{returns} / {count}"),
                                (636, "MAPPED AREA", f"{mapped:.1f} m"),
                                (817, "A* PLANS", str(replans))]:
            cv2.line(frame, (x-24, 14), (x-24, 46), UNKNOWN, 2)
            _label(frame, title, x, 21, .39, MUTED)
            _label(frame, value, x, 46, .64, PLAN if title == "A* PLANS" else INK)
            if title == "MAPPED AREA":
                length = cv2.getTextSize(value, cv2.FONT_HERSHEY_DUPLEX, .64, 1)[0][0]
                _label(frame, "2", x+length, 38, .36)
        keys = [(UNKNOWN, "Unknown"), (FREE, "Free"), (OCCUPIED, "Occupied"),
                (HIT, "Lidar hit"), (PLAN, "A* path"), (PLAN, "Unseen"),
                (TRACK, "Est. track"), (GOAL, "Goal")]
    for k, (color, text) in enumerate(keys):
        slot = WIDTH // len(keys)
        size, weight = (.98, 2) if compact else (.48, 1)
        length = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, size, weight)[0][0]
        y = (HEIGHT+BOTTOM)//2
        r = 12 if compact else 7
        x = k*slot + (slot-length-r-3)//2
        if color in (UNKNOWN, FREE, OCCUPIED):
            cv2.rectangle(frame, (x-r, y-r), (x+r, y+r), color, -1)
            cv2.rectangle(frame, (x-r, y-r), (x+r, y+r), MUTED, 1)
        elif color in (HIT, GOAL):
            cv2.circle(frame, (x, y), r, color, -1 if color == HIT else r//3, AA)
        elif text == "Unseen":
            for dx in (-10, 3):
                cv2.line(frame, (x+dx, y), (x+dx+6, y), color, 3, AA)
        else:
            cv2.line(frame, (x-r-3, y), (x+r+3, y), color, r//2, AA)
        _label(frame, text, x+2*r+3, y+r-1, size, INK, weight)


def _scan(view, origin, yaw, angles, ranges, hits, compact):
    angles = np.asarray(angles, dtype=float)
    ranges = np.asarray(ranges, dtype=float)
    hits = np.asarray(hits, dtype=bool)
    valid = np.isfinite(angles) & np.isfinite(ranges) & (ranges > 0.)
    heading = angles[valid] + yaw
    endpoints = origin + ranges[valid, None] * np.column_stack((np.cos(heading), np.sin(heading)))
    tips = _pixels(endpoints)
    start = _pixels(origin)
    beams = np.stack((np.broadcast_to(start, tips.shape), tips), axis=1)
    if len(beams):
        layer = view.copy()
        cv2.polylines(layer, beams, False, RAY, 1)
        cv2.addWeighted(layer, .28, view, .72, 0, view)
        # Highlight every sixth beam so that a reduced-size inset still shows the fan.
        cv2.polylines(view, beams[::6], False, RAY, 1, AA)
    returns = tips[hits[valid]]
    for end in returns:
        cv2.circle(view, end, 2 if compact else 1, HIT, -1, AA)
    return len(returns)


def _route(grid, path, compact):
    """Split at observed/unobserved boundaries, even along a single long A* edge."""
    xy = np.asarray(path, dtype=float)
    if len(xy) < 2:
        return []
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))] * SCALE
    distance = np.arange(0., s[-1]+1.)
    points = np.column_stack([np.interp(distance, s, axis) for axis in xy.T])
    i, j = np.rint((points-GRID_ORIGIN)/CELL).astype(int).T
    inside = (0 <= i) & (i < grid.shape[1]) & (0 <= j) & (j < grid.shape[0])
    known = np.zeros_like(inside)
    known[inside] = grid[j[inside], i[inside]] != -1
    pitch = 44 if compact else 24
    drawn = known | (distance % pitch < pitch*.54)
    cuts = np.flatnonzero(np.diff(np.r_[False, drawn, False])).reshape(-1, 2)
    return [_line(points[a:b]) for a, b in cuts if b-a > 1]


def _markers(view, pose, origin, goal, compact):
    center = _pixels(goal)
    r = 22 if compact else 14
    for color, width in ((PANEL, 7), (GOAL, 4 if compact else 3)):
        cv2.circle(view, center, r, color, width, AA)
    cv2.circle(view, center, r//3, GOAL, -1, AA)
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    arrow = np.array([[1.25, 0], [-.85, .83], [-.48, 0], [-.85, -.83]])
    arrow = arrow @ np.array([[c, -s], [-s, -c]]) * r + _pixels([x, y])
    contour = np.rint(arrow).astype(np.int32)
    cv2.polylines(view, [contour], True, PANEL, 6, AA)
    cv2.fillPoly(view, [contour], INK, AA)
    cv2.circle(view, _pixels(origin), r//3+2, PANEL, -1, AA)
    cv2.circle(view, _pixels(origin), r//3, RAY, -1, AA)


def render_map(grid, pose, origin, angles, ranges, hits, path, track, goal, *,
               time_s, replans, compact=False):
    """Return a fresh 960 x 640 RGB frame. Angles are relative to the body, in radians."""
    grid = np.asarray(grid)
    if grid.shape != GRID_SHAPE or grid.min() < -1 or grid.max() > 1:
        raise ValueError("Expected a 280 x 400 grid with unknown, free or occupied cells")
    frame = np.empty((HEIGHT, WIDTH, 3), np.uint8)
    view = frame[TOP:BOTTOM]
    cv2.remap(COLORS[grid], LOOKUP, None, cv2.INTER_NEAREST, dst=view,
              borderMode=cv2.BORDER_REPLICATE)
    # Subtle 1 m reference lines stay behind the scan and both trajectories.
    cv2.add(view, GUIDES, dst=view)
    if not compact:
        for x in range(-2, 16, 2):
            _label(view, str(x), int(OFFSET[0])+x*SCALE-4, 18, .43, MUTED)
        for y in range(-4, 5, 2):
            _label(view, str(y), 9, int(OFFSET[1])-y*SCALE+5, .43, MUTED)
        cv2.line(view, (12, 504), (12+SCALE, 504), INK, 2)
        _label(view, "1 m", 23, 495, .45)
    returns = _scan(view, origin, pose[2], angles, ranges, hits, compact)
    trace = [_line(track)] if len(track) > 1 else []
    for lines, color in ((_route(grid, path, compact), PLAN), (trace, TRACK)):
        if lines:
            width = 7 if compact else 3
            cv2.polylines(view, lines, False, PANEL, width+3, AA)
            cv2.polylines(view, lines, False, color, width, AA)
    _markers(view, pose, origin, goal, compact)
    _panels(frame, compact, time_s, replans, returns, len(angles),
            np.count_nonzero(grid != -1) * CELL**2)
    return frame
