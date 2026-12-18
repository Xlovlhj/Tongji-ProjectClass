"""Identify the carton in a carrier-mounted basket from registered RGB and metric depth."""

import math

import cv2
import numpy as np

from perception import HUE_BANDS
from station import BASKET_HALF_INNER, BOX_HALF_SIZE


CAMERA = "basket_camera"
MARKER_SIZE = np.array([.082, .044])
HALF_INNER = np.array(BASKET_HALF_INNER)
CARTON_HEIGHT = 2 * BOX_HALF_SIZE[2]


class BasketCamera:
    """Camera calibration relative to the top face of the rigid basket floor."""

    def __init__(self, model, data, width, height):
        floor_id = model.geom("basket_floor").id
        axes = data.geom_xmat[floor_id].reshape(3, 3)
        origin = data.geom_xpos[floor_id] + axes[:, 2] * model.geom_size[floor_id, 2]
        cam_id = model.camera(CAMERA).id
        self.center = axes.T @ (data.cam_xpos[cam_id] - origin)
        self.rotation = axes.T @ data.cam_xmat[cam_id].reshape(3, 3)
        self.pixel = np.array([(width - 1) / 2, (height - 1) / 2])
        self.focal = height / (2 * math.tan(math.radians(model.cam_fovy[cam_id]) / 2))

    def surface(self, depth):
        height, width = depth.shape
        u = (np.arange(width, dtype=np.float32)[None, :] - self.pixel[0]) / self.focal
        v = (self.pixel[1] - np.arange(height, dtype=np.float32)[:, None]) / self.focal
        return [np.float32(o) + depth * (np.float32(r[0]) * u + np.float32(r[1]) * v - np.float32(r[2]))
                for o, r in zip(self.center, self.rotation)]

    def project(self, points):
        relative = (np.asarray(points) - self.center) @ self.rotation
        uv = self.pixel + self.focal * relative[:, :2] * [1, -1] / -relative[:, 2:3]
        return np.int32(np.rint(uv))


def _find_markers(rgb, xyz, scan):
    x, y, z = xyz
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    channels = rgb.astype(np.int16)
    candidates = []
    for channel, color in enumerate(("red", "green", "blue")):
        mask = np.zeros(scan.shape, np.uint8)
        for low, high in HUE_BANDS[color]:
            mask |= cv2.inRange(hsv, (low, 100, 42), (high, 255, 255))
        # The dark teal basket and blue label sometimes share hue. Only the
        # printed label has a strongly dominant primary colour.
        other = np.maximum(channels[:, :, (channel + 1) % 3], channels[:, :, (channel + 2) % 3])
        mask[~(scan & (2 * channels[:, :, channel] > 3 * other))] = 0
        n, ids, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, n):
            left, top, width, height, size = stats[i]
            if size < 40:
                continue
            roi = np.s_[top:top + height, left:left + width]
            selected = ids[roi] == i
            points = np.column_stack((x[roi][selected], y[roi][selected])).astype(np.float32)
            rect = cv2.minAreaRect(points * 1000)
            corners = cv2.boxPoints(rect).astype(float) / 1000
            edge = corners[1:3] - corners[:2]
            lengths = np.linalg.norm(edge, axis=1)
            order = np.argsort(-lengths)
            lengths, edge = lengths[order], edge[order]
            if min(lengths) <= .001:
                continue
            axes = edge / lengths[:, None]
            center = np.asarray(rect[0]) / 1000
            lower, mid, upper = np.percentile(z[roi][selected], [5, 50, 95])
            # Point cloud is in metres. Deposit a bit for every measured label
            # pixel in the original image to reveal holes and partial occlusion.
            pixel_corners = cv2.boxPoints(cv2.minAreaRect(
                np.column_stack(np.nonzero(selected)[::-1]).astype(np.float32)))
            filled = np.zeros(selected.shape, np.uint8)
            cv2.fillConvexPoly(filled, np.rint(pixel_corners).astype(np.int32), 1)
            coverage = float(min(1., size / max(1, cv2.countNonZero(filled))))
            half_body = np.asarray(BOX_HALF_SIZE[:2])[:, None] * axes
            extent = abs(half_body).sum(axis=0)
            clearance = float(np.min(HALF_INNER - abs(center) - extent))
            valid_shape = (np.all(abs(lengths - MARKER_SIZE) < [.010, .007])
                           and coverage >= .88 and upper - lower < .008)
            candidates.append({
                "label": color, "center_basket_xy_m": center.tolist(), "top_above_floor_m": float(mid),
                "top_height_spread_m": float(upper - lower), "marker_lengths_m": lengths.tolist(),
                "marker_coverage": coverage, "shape_ok": bool(valid_shape),
                "inner_wall_clearance_m": clearance, "axes": axes.tolist(),
                "pixels": int(size), "screen_bounds": [int(k) for k in (left, top, width, height)],
            })
    return candidates


def inspect_basket(model, data, renderer, target):
    """Return (JSON observation, annotated RGB). Only the camera and basket are calibrated."""
    renderer.update_scene(data, camera=CAMERA)
    renderer.disable_depth_rendering()
    rgb = renderer.render()
    renderer.enable_depth_rendering()
    try:
        depth = renderer.render()
    finally:
        renderer.disable_depth_rendering()
    return classify_frame(model, data, target, rgb, depth)


def classify_frame(model, data, target, rgb, depth):
    """Evaluate synchronized RGB-D data using camera and basket calibration only."""
    if target not in HUE_BANDS:
        raise ValueError(f"Unknown target {target!r}")
    height, width = depth.shape
    camera = BasketCamera(model, data, width, height)
    ranges_ok = np.isfinite(depth) & (depth > 0)
    x, y, z = camera.surface(np.where(ranges_ok, depth, 0.))
    scan = (np.isfinite(depth) & (depth > 0) & (z > .008)
            & (abs(x) < HALF_INNER[0] + .045) & (abs(y) < HALF_INNER[1] + .045))
    candidates = _find_markers(rgb, (x, y, z), scan)
    valid = [item for item in candidates if item["shape_ok"]]
    visible_floor = (abs(z) < .003) & (abs(x) < HALF_INNER[0] - .004) & (abs(y) < HALF_INNER[1] - .004)
    hx, hy = HALF_INNER
    floor_poly = camera.project([(-hx, -hy, 0), (-hx, hy, 0), (hx, hy, 0), (hx, -hy, 0)])
    # The centre of the basket must be measurable even when a readable label
    # survives in a frame with missing depth elsewhere.
    aperture = np.zeros(depth.shape, np.uint8)
    cv2.fillConvexPoly(aperture, floor_poly, 1)
    inside = aperture.astype(bool)
    measured_fraction = float(np.mean(ranges_ok[inside] & (z[inside] >= -.004))) if inside.any() else 0.
    visible_fraction = float(np.mean(visible_floor[inside])) if inside.any() else 0.
    foreground = scan & (abs(x) < HALF_INNER[0] - .004) & (abs(y) < HALF_INNER[1] - .004)
    label = valid[0]["label"] if len(valid) == 1 else None
    center = None
    if measured_fraction < .98:
        reason = "occluded_or_uncertain"
    elif len(valid) > 1:
        reason = "multiple_boxes"
    elif not valid:
        # Opaque objects with no colour mark must not be reported as visible empty floor.
        empty = not candidates and visible_fraction > .6 and not np.any(foreground)
        reason = "empty_basket" if empty else "occluded_or_uncertain"
    else:
        item = valid[0]
        cx, cy = item["center_basket_xy_m"]
        center = [cx, cy]
        axes = np.array(item["axes"])
        in_body = np.ones(z.shape, bool)
        for axis, half in zip(axes, BOX_HALF_SIZE[:2]):
            in_body &= abs((x - cx) * axis[0] + (y - cy) * axis[1]) <= half + .003
        unknown = foreground & ~(in_body & (z <= CARTON_HEIGHT + .005))
        max_unknown_px = max(12, .006 * (np.count_nonzero(visible_floor) + np.count_nonzero(foreground)))
        if item["inner_wall_clearance_m"] < .001:
            reason = "on_rim_or_outside"
        elif abs(item["top_above_floor_m"] - CARTON_HEIGHT) > .004:
            reason = "incorrect_depth"
        elif visible_fraction < .3 or len(candidates) > 1 or np.count_nonzero(unknown) > max_unknown_px:
            reason = "occluded_or_uncertain"
        elif label != target:
            reason = "wrong_box"
        else:
            reason = "correct_box"

    obs = {"ok": reason == "correct_box", "reason": reason, "label": label, "target": target,
           "stamp_s": float(data.time), "source": "basket_camera_rgbd",
           "center_basket_xy_m": center, "candidates": candidates,
           "depth_measured_fraction": measured_fraction, "visible_floor_fraction": visible_fraction}
    marked = rgb.copy()
    cv2.polylines(marked, [floor_poly], True, (255, 202, 45), 2, cv2.LINE_AA)
    for item in candidates:
        u, v, w, h = item["screen_bounds"]
        color = (40, 225, 120) if obs["ok"] else (255, 130, 70)
        cv2.rectangle(marked, (u, v), (u + w - 1, v + h - 1), color, 2)
        label_text = f"{item['label']}  top {item['top_above_floor_m'] * 1000:.0f} mm"
        cv2.putText(marked, label_text, (max(4, u), max(20, v - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    .48, (15, 20, 25), 3, cv2.LINE_AA)
        cv2.putText(marked, label_text, (max(4, u), max(20, v - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    .48, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(marked, (0, 0), (width, 30), (18, 23, 28), -1)
    cv2.putText(marked, f"{target.upper()}  /  {reason}", (8, 21), cv2.FONT_HERSHEY_SIMPLEX,
                .55, (255, 255, 255), 1, cv2.LINE_AA)
    return obs, marked
