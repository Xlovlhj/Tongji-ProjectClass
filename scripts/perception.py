"""Locate the teaching boxes from RGB and fixed-camera calibration (metres, radians).

The coloured rectangle is on the known, horizontal box-top plane. MuJoCo supplies
the calibrated camera and UR mounting transforms; no box pose or object ID is read.
"""

import math

import cv2
import numpy as np


# OpenCV hue occupies [0, 179]. Red crosses the end of this interval.
HUE_BANDS = {
    "red": ((0, 11), (170, 179)),
    "green": ((38, 86),),
    "blue": ((97, 136),),
}
LABEL_RGB = {"red": (255, 130, 105), "green": (120, 255, 110), "blue": (110, 185, 255)}


class TopPlaneCamera:
    """Pinhole model of a MuJoCo perspective camera with a vertical field of view."""

    def __init__(self, model, data, name, width, height, plane_z):
        camera_id = model.camera(name).id
        self.origin = data.cam_xpos[camera_id].copy()
        self.rotation = data.cam_xmat[camera_id].reshape(3, 3).copy()
        self.principal = np.array([(width - 1) / 2, (height - 1) / 2])
        self.focal = 0.5 * height / math.tan(math.radians(model.cam_fovy[camera_id]) / 2)
        self.plane_z = plane_z

    def pixels_to_world(self, pixels):
        normalized = (np.asarray(pixels, dtype=float) - self.principal) / self.focal
        # MuJoCo camera looks along local -Z; pixel rows increase toward local -Y.
        rays_cam = np.column_stack((normalized[:, 0], -normalized[:, 1], -np.ones(len(pixels))))
        rays_world = rays_cam @ self.rotation.T
        if np.any(np.abs(rays_world[:, 2]) < 1e-8):
            raise ValueError("A calibration ray is parallel to the box-top plane.")
        depths = (self.plane_z - self.origin[2]) / rays_world[:, 2]
        if np.any(depths <= 0):
            raise ValueError("The box-top plane lies behind the camera.")
        return self.origin + depths[:, None] * rays_world

    def world_to_pixels(self, points):
        camera = (np.asarray(points) - self.origin) @ self.rotation
        if np.any(camera[:, 2] >= -1e-8):
            raise ValueError("The work area is behind the camera.")
        return self.principal + self.focal * camera[:, :2] * [1, -1] / (-camera[:, 2:3])


def _axis_yaw(axis):
    """A parallel-jaw gripper is symmetric under a half-turn."""
    return (math.atan2(axis[1], axis[0]) + math.pi / 2) % math.pi - math.pi / 2


def _candidate(contour, mask, camera, marker_size, roi):
    pixels = contour.reshape(-1, 2)
    # Fit in the physical plane; a rectangle generally projects to a quadrilateral.
    world_mm = np.float32(camera.pixels_to_world(pixels)[:, :2] * 1000)
    rect = cv2.minAreaRect(world_mm)
    corners_xy = cv2.boxPoints(rect).astype(float) / 1000
    edges = np.roll(corners_xy, -1, axis=0) - corners_xy
    lengths = np.linalg.norm(edges, axis=1)
    short = int(np.argmin(lengths[:2]))
    short_m, long_m = float(lengths[short]), float(lengths[1 - short])
    if min(short_m, long_m) <= 1e-7:
        return None
    fill = cv2.contourArea(world_mm) * 1e-6 / (short_m * long_m)
    expected_long, expected_short = marker_size
    x, y, w, h = cv2.boundingRect(contour)
    # An occluder inside the coloured label leaves a hole in the mask, but not
    # in the outline returned by RETR_EXTERNAL. Count those missing pixels too.
    inside = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(inside, [contour], -1, 255, thickness=-1, offset=(-x, -y))
    covered = np.count_nonzero(mask[y:y + h, x:x + w] & inside) / np.count_nonzero(inside)
    fill *= covered
    height, width = mask.shape
    clipped = x <= 0 or y <= 0 or x + w >= width or y + h >= height
    if roi is not None and not clipped:
        clipped = any(cv2.pointPolygonTest(roi, (float(px), float(py)), True) <= 1
                      for px, py in pixels)
    acceptable = (not clipped and fill >= 0.89 and
                  0.87 * expected_short <= short_m <= 1.15 * expected_short and
                  0.87 * expected_long <= long_m <= 1.15 * expected_long)
    center = [float(rect[0][0] / 1000), float(rect[0][1] / 1000), float(camera.plane_z)]
    screen = camera.world_to_pixels(np.column_stack((corners_xy, np.full(4, camera.plane_z))))
    return {
        "valid": bool(acceptable), "center_world_m": center,
        "center_px": camera.world_to_pixels([center])[0].tolist(),
        "corners_px": screen.tolist(), "close_yaw_world_rad": _axis_yaw(edges[short]),
        "quality": {"long_m": long_m, "short_m": short_m, "rectangle_fill": float(fill),
                    "touches_work_area_edge": bool(clipped), "contour_area_px2": cv2.contourArea(contour)},
    }


def perceive(rgb, model, data, target, *, camera_name, box_top_z, box_height,
             roi_world=None, base_body=None, marker_size_m=(0.082, 0.044)):
    """Return a JSON-ready observation and a labelled RGB image of this frame.

    `roi_world` is (xmin, xmax, ymin, ymax) on the top plane. `marker_size_m`
    gives the long and short side lengths of the coloured rectangle. The pickup
    station has equal-height horizontal boxes. `grasp_world_m` is the box centre
    at half height. `close_yaw_world_rad` is the short (closing) axis modulo pi.
    """
    if target not in HUE_BANDS:
        raise ValueError(f"Unknown box class {target!r}; choose red, green or blue.")
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an H x W x 3, uint8 RGB image.")
    height, width = rgb.shape[:2]
    camera = TopPlaneCamera(model, data, camera_name, width, height, box_top_z)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    annotated = rgb.copy()
    roi = None
    roi_mask = np.full((height, width), 255, np.uint8)
    if roi_world is not None:
        xmin, xmax, ymin, ymax = roi_world
        corners = [(xmin, ymin, box_top_z), (xmax, ymin, box_top_z),
                   (xmax, ymax, box_top_z), (xmin, ymax, box_top_z)]
        roi = np.rint(camera.world_to_pixels(corners)).astype(np.int32)
        roi_mask.fill(0)
        cv2.fillConvexPoly(roi_mask, roi, 255)
        cv2.polylines(annotated, [roi], True, (190, 190, 190), 1, cv2.LINE_AA)

    candidates = {}
    for label, bands in HUE_BANDS.items():
        mask = np.zeros_like(roi_mask)
        for low, high in bands:
            mask |= cv2.inRange(hsv, (low, 95, 48), (high, 255, 255))
        mask &= roi_mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates[label] = []
        for contour in contours:
            if cv2.contourArea(contour) < 18:
                continue
            item = _candidate(contour, mask, camera, marker_size_m, roi)
            if item is None:
                continue
            candidates[label].append(item)
            outline = np.rint(item["corners_px"]).astype(np.int32)
            color = LABEL_RGB[label] if item["valid"] else (255, 175, 50)
            stroke = 3 if label == target else 1
            cv2.polylines(annotated, [outline], True, (18, 23, 28), stroke + 2, cv2.LINE_AA)
            cv2.polylines(annotated, [outline], True, color, stroke, cv2.LINE_AA)
            center = tuple(np.rint(item["center_px"]).astype(int))
            title = label.upper() if item["valid"] else label.upper() + "?"
            label_size, _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, .48, 1)
            tx = int(np.clip(outline[:, 0].min(), 2, width - label_size[0] - 10))
            ty = int(np.clip(outline[:, 1].min() - 4, label_size[1] + 5, height - 4))
            cv2.rectangle(annotated, (tx, ty - label_size[1] - 5),
                          (tx + label_size[0] + 8, ty + 2), (18, 23, 28), -1)
            cv2.putText(annotated, title, (tx + 4, ty - 1), cv2.FONT_HERSHEY_SIMPLEX,
                        .48, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(annotated, center, 3, (18, 23, 28), -1, cv2.LINE_AA)
            cv2.circle(annotated, center, 2, (255, 255, 255), -1, cv2.LINE_AA)

    plausible = [item for item in candidates[target] if item["valid"]]
    result = {"ok": False, "label": target, "reason": None, "source": "rgb_fixed_camera",
              "camera": camera_name, "stamp_s": float(data.time), "base_frame": base_body,
              "candidate_counts": {label: sum(item["valid"] for item in items)
                                   for label, items in candidates.items()},
              "target_observations": candidates[target]}
    if not plausible:
        result["reason"] = "occluded_or_invalid_shape" if candidates[target] else "target_not_found"
    elif len(plausible) > 1:
        result["reason"] = "ambiguous_target"
    else:
        match = plausible[0]
        top = np.array(match["center_world_m"])
        grasp = top - [0, 0, box_height / 2]
        yaw = match["close_yaw_world_rad"]
        axis = np.array([math.cos(yaw), math.sin(yaw), 0])
        if base_body is None:
            base_position, base_rotation = np.zeros(3), np.eye(3)
            result["base_frame"] = "world"
        else:
            base = data.body(base_body)
            base_position, base_rotation = base.xpos, base.xmat.reshape(3, 3)
        result.update(ok=True, reason="ok", center_px=match["center_px"],
                      center_world_m=top.tolist(), grasp_world_m=grasp.tolist(),
                      center_base_m=((top - base_position) @ base_rotation).tolist(),
                      grasp_base_m=((grasp - base_position) @ base_rotation).tolist(),
                      close_yaw_world_rad=yaw, close_yaw_base_rad=_axis_yaw(axis @ base_rotation),
                      quality=match["quality"])
        jaw_line = camera.world_to_pixels([top - 0.018 * axis, top + 0.018 * axis])
        a, b = np.rint(jaw_line).astype(int)
        cv2.line(annotated, tuple(a), tuple(b), (18, 23, 28), 5, cv2.LINE_AA)
        cv2.line(annotated, tuple(a), tuple(b), (255, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(annotated, tuple(np.rint(match["center_px"]).astype(int)), 3, (18, 23, 28), -1)

    cv2.rectangle(annotated, (0, 0), (width, 30), (18, 23, 28), -1)
    cv2.putText(annotated, f"Target {target}: {result['reason']}", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (250, 250, 250), 2, cv2.LINE_AA)
    return result, annotated
