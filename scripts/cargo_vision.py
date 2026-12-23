"""Oblique cargo RGB-D verification using only visible basket fiducials.

No simulator dependency or camera-to-basket installation transform is used.
The known marker board supplies the basket frame in each exposure.
"""
import math

import cv2
import numpy as np

import tray_vision as tv
from fixed_sensing import in_tray, overlay


def localize(rgb, depth, fovy):
    """Estimate basket-to-OpenCV-camera pose from markers and optical depth."""
    if (rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[:2] != depth.shape
            or not 0 < float(fovy) < 179):
        raise ValueError("Unregistered cargo RGB-D or invalid intrinsics")
    h, w = depth.shape
    focal = .5*h / math.tan(math.radians(float(fovy))/2)
    u, v = (w-1)/2, (h-1)/2
    K = np.array([[focal, 0., u], [0., focal, v], [0., 0., 1.]])
    corners, codes, _ = tv.DETECTOR.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    result = dict(ok=False, ids=[], ignored_ids=[], reason="markers_missing",
                  camera_matrix=K.tolist(), optical_convention="right_down_forward")
    known = []
    if codes is not None:
        for code, quad in zip(codes.ravel().tolist(), corners):
            if code not in tv.TAG_CENTERS:
                result["ignored_ids"].append(code)
                continue
            points = quad.reshape(4, 2)
            if (cv2.isContourConvex(points) and abs(cv2.contourArea(points)) > 36
                    and np.linalg.norm(np.roll(points, -1, axis=0)-points, axis=1).min() > 4):
                known.append((code, points))
                result["ids"].append(code)
    if len(set(result["ids"])) != len(result["ids"]):
        return dict(result, reason="invalid_ids"), None, None
    if len(known) < 2:
        return result, None, None
    obj, pixels, cloud = [], [], []
    for code, quad in known:
        x, y = tv.TAG_CENTERS[code]
        square = np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]]) * tv.TAG_SIZE/2
        obj.extend(np.column_stack([square+[x, y], np.zeros(4)]))
        pixels.extend(quad)
        for px, py in quad.mean(axis=0)*.4 + quad*.6:
            j, i = round(float(px)), round(float(py))
            if not (1 <= i < h-1 and 1 <= j < w-1):
                return dict(result, reason="missing_depth"), None, None
            patch = depth[i-1:i+2, j-1:j+2]
            if not np.isfinite(patch).all() or np.any(patch <= 0):
                return dict(result, reason="missing_depth"), None, None
            z = float(np.median(patch))
            cloud.append([(j-u)*z/focal, (i-v)*z/focal, z])
    obj, pixels, cloud = np.asarray(obj), np.asarray(pixels), np.asarray(cloud)
    solved, rvec, tvec = cv2.solvePnP(obj, pixels, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not solved or tvec[2, 0] <= 0:
        return dict(result, reason="pnp_failed"), None, None
    projected = cv2.projectPoints(obj, rvec, tvec, K, None)[0].reshape(-1, 2)
    reprojection = float(np.sqrt(np.mean(np.sum((projected-pixels)**2, axis=1))))
    rotation = cv2.Rodrigues(rvec)[0]
    center = cloud.mean(axis=0)
    normal = np.linalg.svd(cloud-center, full_matrices=False)[2][-1]
    if normal @ center > 0:
        normal *= -1
    discrepancy = abs(float(normal @ (tvec.ravel()-center)))
    plane_residual = float(np.max(abs((cloud-center) @ normal)))
    result.update(reprojection_px=reprojection, depth_discrepancy_m=discrepancy,
                  plane_residual_m=plane_residual)
    if (not np.isfinite([reprojection, discrepancy, plane_residual]).all()
            or reprojection > 1.5 or discrepancy > .009 or plane_residual > .0015
            or normal @ rotation[:, 2] < .98):
        return dict(result, reason="inconsistent_geometry"), None, None
    # Depth gives a stable plane normal; retain the marker-derived in-plane heading.
    y_axis = np.cross(normal, rotation[:, 0])
    y_axis /= np.linalg.norm(y_axis)
    rotation = np.column_stack([np.cross(y_axis, normal), y_axis, normal])
    ray = tvec.ravel()
    denominator = float(normal @ ray)
    if abs(denominator) < 1e-6:
        return dict(result, reason="inconsistent_geometry"), None, None
    tag_origin = ray * float(normal @ center) / denominator
    floor = tag_origin - tv.TAG_Z*normal
    result.update(ok=True, reason="ok", camera_from_basket_rotation=rotation.tolist(),
                  camera_from_basket_translation_m=floor.tolist())
    return result, rotation, floor


def _cloud(depth, matrix, rotation, floor):
    h, w = depth.shape
    focal, u, v = matrix[0, 0], matrix[0, 2], matrix[1, 2]
    valid = np.isfinite(depth) & (depth > 0.)
    z = np.where(valid, depth, 0.)
    pc = np.stack(np.broadcast_arrays((np.arange(w)[None, :]-u)*z/focal,
                                     (np.arange(h)[:, None]-v)*z/focal, z), axis=-1)
    return (pc-floor) @ rotation, valid


def segments(points, valid):
    """Anonymous objects above the basket floor, in the marker-estimated frame."""
    x, y, z = np.moveaxis(points, -1, 0)
    roi = ((abs(x) < .103) & (abs(y) < .078)
           & ~((abs(x) > .081) & (abs(y) > .058)))
    mask = valid & roi & (z > .018)
    # Image silhouettes can overlap despite objects being far apart in the
    # basket. Cluster measured XY occupancy instead, without object templates.
    cell = .002
    cols = np.floor((x+.12)/cell).astype(int).clip(0, 120)
    rows = np.floor((y+.10)/cell).astype(int).clip(0, 100)
    occupied = np.zeros((101, 121), np.uint8)
    occupied[rows[mask], cols[mask]] = 1
    occupied = cv2.dilate(occupied, np.ones((5, 5), np.uint8))
    n, xy_ids = cv2.connectedComponents(occupied)
    found, masks, uncertain = [], [], False
    for i in range(1, n):
        part = mask & (xy_ids[rows, cols] == i)
        count = int(part.sum())
        if count < 25:
            continue
        # Even a small dropout can remove most of a narrow bottle cap while
        # leaving >98% of the full basket view valid. Never infer a centroid
        # from an object fragment bordering missing depth.
        neighborhood = cv2.dilate(part.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if np.any(neighborhood & ~valid):
            uncertain = True
        yy, xx = np.nonzero(part)
        col, row = int(xx.min()), int(yy.min())
        width, height = int(xx.max()-col+1), int(yy.max()-row+1)
        peak = float(np.percentile(z[part], 99))
        cap = part & (z >= peak-.001) & (z <= peak+.001)
        if cap.sum() < 8:
            uncertain = True
            continue
        hull = cv2.convexHull(np.column_stack([x[cap], y[cap]]).astype(np.float32))
        moments = cv2.moments(hull)
        if len(hull) < 3 or moments["m00"] <= 1e-7:
            uncertain = True
            continue
        center = [float(moments["m10"]/moments["m00"]),
                  float(moments["m01"]/moments["m00"])]
        # A distant raised surface in the same cluster cannot be explained by
        # one object resting in the 74 mm seat. Refuse merged or hidden cargo.
        if np.any((x[part]-center[0])**2 + (y[part]-center[1])**2 > .039**2):
            uncertain = True
        cap_rows, cap_cols = np.nonzero(cap)
        found.append(dict(center_xy_m=center, center_px=[float(cap_cols.mean()), float(cap_rows.mean())],
                          height_m=float(np.median(z[cap])), box_px=[col, row, width, height],
                          area_px=count))
        masks.append(cap)
    return found, masks, uncertain


def measured_coverage(depth, matrix, rotation, floor):
    """Require depth over the projected inner cargo volume, not only the tags."""
    corners = np.array([[x, y, z] for x in (-.103, .103) for y in (-.078, .078)
                        for z in (0., .12)])
    pc = corners @ rotation.T + floor
    if np.any(pc[:, 2] <= 0):
        return 0.
    pixels = pc[:, :2]/pc[:, 2, None] * matrix[0, 0] + matrix[:2, 2]
    h, w = depth.shape
    if np.any((pixels[:, 0] < 1) | (pixels[:, 0] >= w-1)
              | (pixels[:, 1] < 1) | (pixels[:, 1] >= h-1)):
        return 0.
    hull = cv2.convexHull(np.rint(pixels).astype(np.int32))
    window = np.zeros(depth.shape, dtype=np.uint8)
    cv2.fillConvexPoly(window, hull, 1)
    valid = np.isfinite(depth) & (depth > 0.)
    return float(valid[window > 0].mean())


def observe(rgb, depth, target, *, fovy, selector=None):
    """Verify cargo using observed markers; Qwen identity is carried from its slot."""
    pose, rotation, floor = localize(rgb, depth, fovy)
    result = dict(ok=False, label=None, target=target, source="basket_camera_rgbd",
                  method="aruco_oblique_rgbd_v1", center_basket_xy_m=None, candidates=[],
                  basket_pose=pose, reason="occluded_or_uncertain")
    if not pose["ok"]:
        result["localization_reason"] = pose["reason"]
        return result, overlay(rgb, [], message="Cargo / "+pose["reason"])
    matrix = np.asarray(pose["camera_matrix"])
    coverage = measured_coverage(depth, matrix, rotation, floor)
    result["depth_measured_fraction"] = coverage
    if coverage < .98:
        return result, overlay(rgb, [], message="Cargo / missing cargo depth")
    points, valid = _cloud(depth, matrix, rotation, floor)
    found, caps, uncertain = segments(points, valid)
    result["candidates"] = found
    if uncertain:
        return result, overlay(rgb, found, message="Cargo / occluded_or_uncertain")
    if selector is not None:
        status = in_tray(found, selector.confirmed_label, selector.picked, selector.removal_ok)
        result.update(status)
    elif not found:
        result["reason"] = "empty_basket"
    elif len(found) != 1:
        result["reason"] = "multiple_bottles"
    else:
        import bottles
        from perception import HUE_BANDS
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        item, cap = found[0], caps[0]
        labels = []
        for label, bands in HUE_BANDS.items():
            color = np.zeros(depth.shape, dtype=np.uint8)
            for low, high in bands:
                color |= cv2.inRange(hsv, (low, 105, 50), (high, 255, 255))
            if np.count_nonzero(color & cap) >= 8 and abs(item["height_m"]-bottles.HEIGHT[label]) < .006:
                labels.append(label)
        if len(labels) == 1:
            label = labels[0]
            item["label"] = label
            x, y = item["center_xy_m"]
            clearance = min(bottles.INNER[0]-abs(x), bottles.INNER[1]-abs(y))-bottles.RADIUS[label]
            result.update(label=label, center_basket_xy_m=[x, y], inner_wall_clearance_m=clearance)
            if clearance < .001:
                result["reason"] = "on_rim_or_outside"
            elif label != target:
                result["reason"] = "wrong_box"
            else:
                result.update(ok=True, reason="correct_box")
    return result, overlay(rgb, found, message="Cargo / "+result["reason"])
