"""Calibrated fixed and eye-in-hand RGB-D localization. No simulator dependency.

Rotations map local axes into the parent frame. The fixed optical frame is
(right, down, forward). The wrist optical frame is parallel to grip_pinch.
"""
import math

import cv2
import numpy as np


FIXED = "dock_camera"
WRIST = "wrist_camera"
FIXED_ORIGIN = np.array([.55, .02, 1.025])
FIXED_ROT = np.diag([1., -1., -1.])
WRIST_OFFSET = np.array([.091, 0., -.097])
FOVY = {FIXED: 44., WRIST: 65.}
TAG_SIZE = .048
TAG_Z = .069
TAG_CENTERS = {0: (-.118, .094), 1: (.118, .094), 2: (.118, -.094), 3: (-.118, -.094)}
DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
PARAMS = cv2.aruco.DetectorParameters()
PARAMS.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
PARAMS.cornerRefinementWinSize = 4
DETECTOR = cv2.aruco.ArucoDetector(DICTIONARY, PARAMS)


def camera_extrinsics(camera, pinch=None):
    if camera == FIXED:
        return FIXED_ORIGIN, FIXED_ROT
    if camera != WRIST or pinch is None:
        raise ValueError("Wrist calibration requires a measured UR end-effector pose")
    xyz, rotation = pinch
    return xyz + rotation @ WRIST_OFFSET, rotation


def square_candidate(quad):
    """Both inspection poses look nearly straight down at horizontal labels."""
    points = np.asarray(quad, dtype=float).reshape(4, 2)
    edges = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(edges, axis=1)
    if lengths.min() < 8 or lengths.min() < .75 * lengths.max():
        return False
    unit = edges / lengths[:, None]
    cosines = (unit * np.roll(unit, 1, axis=0)).sum(axis=1)
    return bool(np.max(abs(cosines)) < .5)


def localize(rgb, depth, camera, *, pinch=None):
    """Use multi-marker PnP, independently check and refine the plane with depth."""
    origin, axes = camera_extrinsics(camera, pinch)
    height, width, _ = rgb.shape
    focal = .5 * height / math.tan(math.radians(FOVY[camera]) / 2)
    u, v = (width - 1) / 2, (height - 1) / 2
    K = np.array([[focal, 0., u], [0., focal, v], [0., 0., 1.]])
    corners, codes, _ = DETECTOR.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    frame = rgb.copy()
    ids, rejected = [], []
    if codes is not None:
        # Reject non-square patterns on a cylindrical bottle before decoding
        # board membership. A plausible square with an unknown ID still fails.
        kept = []
        for code, quad in zip(codes.ravel().tolist(), corners):
            if square_candidate(quad):
                kept.append(quad)
                ids.append(code)
            else:
                rejected.append(code)
        corners = kept
        codes = np.asarray(ids, dtype=np.int32).reshape(-1, 1)
    result = dict(ok=False, source=camera, ids=ids, optical_origin_m=origin.tolist(),
                  rejected_shapes=rejected, optical_to_world=axes.tolist())

    def finish(reason):
        result.update(reason=reason, ok=reason == "ok")
        cv2.rectangle(frame, (0, 0), (width, 29), (20, 30, 42), -1)
        cv2.putText(frame, f"{camera}   /   {len(ids)} tags   /   {reason}", (9, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (240, 245, 245), 1, cv2.LINE_AA)
        return result, frame

    if len(set(ids)) != len(ids) or not set(ids) <= TAG_CENTERS.keys():
        return finish("invalid_ids")
    if ids:
        cv2.aruco.drawDetectedMarkers(frame, corners, codes, (0, 220, 142))
    if len(ids) < 2:
        return finish("markers_missing")

    pts, pixels, cloud = [], [], []
    for code, detected in zip(ids, corners):
        x, y = TAG_CENTERS[code]
        square = np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]]) * TAG_SIZE / 2
        pts.extend(square + [x, y])
        quad = detected.reshape(4, 2)
        pixels.extend(quad)
        # Depth samples inside the code, away from the rim and tag boundaries.
        for px, py in quad.mean(axis=0) * .4 + quad * .6:
            i, j = round(float(py)), round(float(px))
            z = float(np.median(depth[i-1:i+2, j-1:j+2]))
            if not math.isfinite(z) or z <= 0:
                return finish("missing_depth")
            cloud.append([(j - u) * z/focal, (i - v) * z/focal, z])
    obj = np.column_stack([pts, np.zeros(len(pts))])
    uv = np.array(pixels, dtype=float)
    solved, rvec, tvec = cv2.solvePnP(obj, uv, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not solved or tvec[2, 0] <= 0:
        return finish("pnp_failed")
    proj = cv2.projectPoints(obj, rvec, tvec, K, None)[0].reshape(-1, 2)
    err = float(np.sqrt(np.mean(np.sum((proj-uv)**2, axis=1))))
    R = cv2.Rodrigues(rvec)[0]
    cloud = np.asarray(cloud)
    center = cloud.mean(axis=0)
    normal = np.linalg.svd(cloud-center, full_matrices=False)[2][-1]
    if normal[2] > 0:
        normal *= -1
    mismatch = abs(float(normal @ (tvec.ravel()-center)))
    result.update(reprojection_px=err, depth_discrepancy_m=mismatch)
    if (not np.isfinite([err, mismatch]).all() or err > 1.4 or mismatch > .009
            or np.max(abs((cloud-center) @ normal)) > .0015
            or normal @ R[:, 2] < .98):
        return finish("inconsistent_geometry")
    # Correct the weakly constrained normal of fronto-parallel planar PnP.
    y_axis = np.cross(normal, R[:, 0])
    y_axis /= np.linalg.norm(y_axis)
    rotation = np.column_stack([np.cross(y_axis, normal), y_axis, normal])
    ray = tvec.ravel()
    t = ray * ((normal @ center) / (normal @ ray))
    floor_cam = t - TAG_Z * normal
    floor = origin + axes @ floor_cam
    world_axes = axes @ rotation
    if not np.isfinite(floor).all() or world_axes[2, 2] < math.cos(math.radians(5)):
        return finish("unstable_tray")
    result.update(floor_world_m=floor.tolist(), rotation_world=world_axes.tolist(),
                  yaw_rad=math.atan2(world_axes[1, 0], world_axes[0, 0]))
    cv2.drawFrameAxes(frame, K, None, cv2.Rodrigues(rotation)[0], floor_cam, .056, 2)
    return finish("ok")


def agree(a, b):
    if not a["ok"] or not b["ok"]:
        return False
    tilt = np.asarray(a["rotation_world"]).T @ b["rotation_world"]
    return (math.dist(a["floor_world_m"], b["floor_world_m"]) <= .005
            and np.trace(tilt) >= 1 + 2 * math.cos(math.radians(3)))
