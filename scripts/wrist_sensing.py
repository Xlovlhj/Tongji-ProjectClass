"""Anonymous table geometry from one registered wrist RGB-D exposure.

Only camera calibration and the known work surface are inputs. No scene object
names, body poses, medicine dimensions or RGB class rules are used here.
"""
import math

import cv2
import numpy as np

from fixed_sensing import project
from station import PICK_BOUNDS, TABLE_Z


def _cloud(depth, origin, rotation, fovy):
    depth = np.asarray(depth, dtype=float)
    origin = np.asarray(origin, dtype=float)
    rotation = np.asarray(rotation, dtype=float).reshape(3, 3)
    if (depth.ndim != 2 or min(depth.shape) < 3 or origin.shape != (3,)
            or not np.isfinite(origin).all() or not np.isfinite(rotation).all()
            or not 0. < float(fovy) < 179.
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-5)):
        raise ValueError("WRIST_INVALID_CALIBRATION")
    h, w = depth.shape
    focal = .5 * h / math.tan(math.radians(float(fovy)) / 2.)
    valid = np.isfinite(depth) & (depth > 0.)
    optical_depth = np.where(valid, depth, 0.)
    u = np.arange(w)[None, :] - (w - 1) / 2.
    v = (h - 1) / 2. - np.arange(h)[:, None]
    # MuJoCo depth is distance along camera -Z, not Euclidean ray length.
    camera = np.stack(np.broadcast_arrays(u * optical_depth / focal,
                                         v * optical_depth / focal,
                                         -optical_depth), axis=-1)
    world = camera @ rotation.T + origin
    return world, valid, focal


def _top_center(points):
    """Area centroid in metres, avoiding perspective-weighted pixel means."""
    hull = cv2.convexHull(np.asarray(points, dtype=np.float32))
    moments = cv2.moments(hull)
    if len(hull) < 3 or moments["m00"] <= 1e-7:
        raise ValueError("WRIST_TOP_UNCERTAIN")
    return np.array([moments["m10"], moments["m01"]]) / moments["m00"]


def general_segments(depth, origin, rotation, fovy):
    """Backproject arbitrary wrist orientation and find raised table regions.

    Flat upper surfaces provide the grasp axis for upright objects. Top support
    that touches the image/work-area boundary or is cut by a higher foreground
    surface is refused. In such cases one depth view cannot recover the hidden
    footprint without assuming an object model, so the caller must observe again.
    """
    world, valid, _ = _cloud(depth, origin, rotation, fovy)
    x, y, z = np.moveaxis(world, -1, 0)
    z = z - TABLE_Z
    xa, xb, ya, yb = PICK_BOUNDS
    roi = (x > xa) & (x < xb) & (y > ya) & (y < yb)
    mask = (valid & roi & (z > .018)).astype(np.uint8)
    n, ids, stats, _ = cv2.connectedComponentsWithStats(mask)
    result = []
    for index in range(1, n):
        x0, y0, width, height, count = map(int, stats[index])
        if count < 25:
            continue
        part = ids == index
        if (x0 <= 0 or y0 <= 0 or x0 + width >= mask.shape[1]
                or y0 + height >= mask.shape[0]):
            raise ValueError("WRIST_OBJECT_CLIPPED")
        # A high percentile removes isolated depth outliers without using any
        # expected medicine height. The narrow band excludes vertical walls.
        peak = float(np.percentile(z[part], 99))
        cap = part & (z >= peak - .0008) & (z <= peak + .0008)
        if np.count_nonzero(cap) < 9:
            raise ValueError("WRIST_TOP_UNCERTAIN")
        # A higher foreground surface bordering a top can hide its far edge.
        # Reject instead of estimating the centroid of the visible fragment.
        border = cv2.dilate(cap.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if np.any(border & ~cap & valid & (z > peak + .002)):
            raise ValueError("WRIST_TOP_OCCLUDED")
        if np.any(cap & ((x < xa + .002) | (x > xb - .002)
                         | (y < ya + .002) | (y > yb - .002))):
            raise ValueError("WRIST_OBJECT_OUTSIDE_WORK_AREA")
        if np.any(border & ~valid):
            raise ValueError("WRIST_TOP_DEPTH_MISSING")
        cap_xy = np.column_stack((x[cap], y[cap]))
        center = _top_center(cap_xy)
        top = float(np.median(z[cap]))
        candidate = dict(center_xy_m=center.tolist(), center_px=None,
                         height_m=top, box_px=[x0, y0, width, height], area_px=count)
        pose = dict(origin=origin, rotation=rotation, fovy=fovy)
        top_px, _ = project(candidate, pose, mask.shape)
        candidate["center_px"] = list(map(float, top_px))
        result.append(candidate)
    return result


def numbered_input(rgb, depth, pose):
    """Number candidates directly in the exposure that supplied their depth."""
    rgb = np.asarray(rgb)
    if (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[:2] != np.shape(depth)
            or pose.get("camera") != "wrist_camera"):
        raise ValueError("WRIST_UNREGISTERED_INPUT")
    candidates = general_segments(depth, pose["origin"], pose["rotation"], pose["fovy"])
    if not candidates:
        raise ValueError("WRIST_NO_CANDIDATES")
    h, w = rgb.shape[:2]
    radius = max(12, round(min(h, w) * .029))
    gap = max(7, round(radius * .35))
    marked = []
    for item in candidates:
        top, base = project(item, pose, rgb.shape)
        marked.append(dict(item, top_px=top, base_px=base))
    marked.sort(key=lambda item: item["top_px"][0])
    view = rgb.copy()
    label_centers = []
    for slot, item in enumerate(marked, 1):
        item["slot"] = slot
        x, y = item["top_px"]
        label = (x, y - radius - 2 * gap)
        if not (radius + 2 <= x < w - radius - 2
                and radius + 2 <= label[1] < h - radius - 2
                and 0 <= item["base_px"][0] < w
                and 0 <= item["base_px"][1] < h):
            raise ValueError("WRIST_NUMBER_OUTSIDE_VIEW")
        if any(math.dist(label, other) < 2 * radius + gap for other in label_centers):
            raise ValueError("WRIST_NUMBER_OVERLAP")
        label_centers.append(label)
        cv2.line(view, (x, label[1] + radius), (x, y - 4), (255, 215, 70),
                 max(1, round(radius / 10)), cv2.LINE_AA)
        cv2.circle(view, label, radius, (255, 215, 70), -1, cv2.LINE_AA)
        cv2.circle(view, label, radius - 2, (16, 35, 53), -1, cv2.LINE_AA)
        scale = radius / 26.
        thickness = max(1, round(radius / 10))
        (text_w, text_h), _ = cv2.getTextSize(str(slot), cv2.FONT_HERSHEY_SIMPLEX,
                                            scale, thickness)
        cv2.putText(view, str(slot), (x - text_w // 2, label[1] + text_h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness,
                    cv2.LINE_AA)
    return view, marked
