"""Rigid Go1 equipment mounts; all positions are in the trunk frame, in metres.

These are simulation assembly parameters, not parameters estimated by a camera.
The cargo vision pipeline estimates the basket pose from its printed markers.
"""
import mujoco as mj
import numpy as np

LIDAR_X = .22
LIDAR_Z = .205
CARGO_EYE = np.array([LIDAR_X, 0., .30])
CARGO_LOOK_AT = np.array([0., 0., .14])
CARGO_FOVY = 78.
_forward = CARGO_LOOK_AT-CARGO_EYE
_forward /= np.linalg.norm(_forward)
_right = np.cross(_forward, [0., 0., 1.])
_right /= np.linalg.norm(_right)
CARGO_ROTATION = np.column_stack([_right, np.cross(-_forward, _right), -_forward])

METAL = [.31, .39, .41, 1.]
DARK = [.08, .16, .19, 1.]
TEAL = [.10, .53, .52, 1.]
VISUAL = dict(mass=0., contype=0, conaffinity=0, group=1)


def add_carrier_sensors(trunk):
    """Install a small camera bracket above the lidar without obstructing its scan plane."""
    # Separate rigid bodies retain their added inertia despite the trunk's
    # explicit upstream inertial element. None has a joint.
    lidar = trunk.add_body(name="carrier_lidar_mount", pos=[LIDAR_X, 0., 0.])
    for name, z, radius, half, mass, color in (
            ("lidar_base", .055, .029, .006, .012, METAL),
            ("lidar_mast", .120, .009, .062, .012, DARK),
            ("lidar_bottom", .190, .030, .009, .016, DARK),
            ("lidar_scanner", LIDAR_Z, .026, .006, .012, [.02, .70, .73, 1]),
            ("lidar_top", .216, .030, .005, .008, METAL)):
        lidar.add_geom(name=name, type=mj.mjtGeom.mjGEOM_CYLINDER, pos=[0., 0., z],
                       size=[radius, half, 0.], mass=mass, rgba=color, group=1, margin=0.)
    lidar.add_geom(name="cargo_camera_post", type=mj.mjtGeom.mjGEOM_CAPSULE,
                   fromto=[0., 0., .221, .028, 0., .302], size=[.006, 0., 0.],
                   mass=.008, rgba=METAL, group=1, margin=0.)
    lidar.add_geom(name="cargo_camera_yoke", type=mj.mjtGeom.mjGEOM_BOX,
                   pos=[.028, 0., .302], size=[.010, .023, .005], mass=.006,
                   rgba=METAL, group=1, margin=0.)
    quat = np.empty(4)
    mj.mju_mat2Quat(quat, CARGO_ROTATION.ravel())
    camera_body = trunk.add_body(name="cargo_sensor", pos=CARGO_EYE, quat=quat)
    # Positive camera Z is behind its optical centre. All real shell geometry
    # stays there, leaving the lens's forward hemisphere unobstructed.
    camera_body.add_geom(name="cargo_camera_shell", type=mj.mjtGeom.mjGEOM_BOX,
                          pos=[0., 0., .024], size=[.023, .015, .017],
                          mass=.026, rgba=TEAL, group=1, margin=0.)
    camera_body.add_geom(name="cargo_camera_lens", type=mj.mjtGeom.mjGEOM_CYLINDER,
                          pos=[0., 0., .006], size=[.010, .004, 0.],
                          mass=.003, rgba=DARK, group=1, margin=0.)
    camera_body.add_geom(name="cargo_camera_glass", type=mj.mjtGeom.mjGEOM_CYLINDER,
                          pos=[0., 0., .0015], size=[.008, .0005, 0.],
                          rgba=[.045, .21, .29, 1.], **VISUAL)
    trunk.add_camera(name="basket_camera", pos=CARGO_EYE,
                     xyaxes=[*CARGO_ROTATION[:, 0], *CARGO_ROTATION[:, 1]], fovy=CARGO_FOVY)


def add_basket_support(tray):
    """Visible rigid rails join the rack underside to the trunk's curved back."""
    for side in (-1, 1):
        tray.add_geom(name=f"basket_support_rail_{side}", type=mj.mjtGeom.mjGEOM_BOX,
                      pos=[0., side*.049, -.045], size=[.090, .009, .017],
                      mass=.014, rgba=METAL, group=1, margin=0.)
        for end in (-1, 1):
            tray.add_geom(name=f"basket_support_foot_{side}_{end}", type=mj.mjtGeom.mjGEOM_BOX,
                          pos=[end*.071, side*.049, -.060], size=[.018, .014, .005],
                          mass=.003, rgba=DARK, group=1, margin=0.)
            tray.add_geom(name=f"basket_support_bolt_{side}_{end}", type=mj.mjtGeom.mjGEOM_CYLINDER,
                          pos=[end*.071, side*.049, -.026], size=[.003, .002, 0.],
                          rgba=[.67, .73, .73, 1.], **VISUAL)
