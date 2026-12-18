"""Dynamic quadruped standing fixture for the handoff workcell (SI units)."""

import math

import mujoco
import numpy as np

import station


DOCK_XY = np.array(station.BASKET_XY)
DOCK_XY_TOLERANCE = .018
DOCK_YAW_TOLERANCE = math.radians(4)
DOCK_TILT_TOLERANCE = math.radians(4)
DOCK_LINEAR_TOLERANCE = .025
DOCK_ANGULAR_TOLERANCE = .08
ARM_CLEARANCE = .025


def handoff_spec():
    spec = station.workstation_spec("handoff_workstation.xml")
    # The free carrier stands on the floor in front of the narrower medicine table.
    table = spec.geom("worktop")
    table.pos[1], table.size[1] = .508, .186
    for name in ("bench_leg_sw", "bench_leg_se"):
        spec.geom(name).pos[1] = .37
    spec.worldbody.add_geom(name="ur_pedestal", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                            pos=[0, 0, .15], size=[.087, .15, 0], rgba=[.27, .31, .33, 1])
    # Dock paint is visual only; the feet rest directly on the physical floor plane.
    for y in (-.129, .129):
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                                pos=[DOCK_XY[0], DOCK_XY[1] + y, .0003], size=[.217, .004, .0003],
                                rgba=[.85, .67, .26, 1], contype=0, conaffinity=0)
    spec.camera("overview").pos = [1.09, -1.3, 1.03]
    spec.body("overview_focus").pos = [.10, .23, .42]
    return spec


def build_model():
    return handoff_spec().compile()


def reset(model, seed, arrival_speed=.10):
    """Start in the dock with residual forward velocity; the four planted feet brake the torso."""
    data = station.reset(model, seed)
    data.joint("carrier_free").qvel[0] = arrival_speed
    mujoco.mj_forward(model, data)
    return data


def dock_sample(model, data):
    body = data.body("carrier")
    rot = body.xmat.reshape(3, 3)
    yaw = math.atan2(rot[1, 0], rot[0, 0])
    tilt = math.acos(float(np.clip(rot[2, 2], -1, 1)))
    speed = np.empty(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body.id, speed, 0)
    angular = float(np.linalg.norm(speed[:3]))
    linear = float(np.linalg.norm(speed[3:]))
    xy_error = float(np.linalg.norm(body.xpos[:2] - DOCK_XY))
    floor_id = model.geom("floor").id
    feet = set()
    contact_force = np.empty(6)
    for i, contact in enumerate(data.contact):
        a, b = contact.geom
        if b == floor_id:
            a, b = b, a
        if a == floor_id and contact.efc_address >= 0 and model.geom(b).name.startswith("toe"):
            mujoco.mj_contactForce(model, data, i, contact_force)
            if contact_force[0] >= .1:
                feet.add(int(b))
    return {
        "docked": (xy_error <= DOCK_XY_TOLERANCE and abs(yaw) <= DOCK_YAW_TOLERANCE
                   and tilt <= DOCK_TILT_TOLERANCE and linear <= DOCK_LINEAR_TOLERANCE
                   and angular <= DOCK_ANGULAR_TOLERANCE and len(feet) == 4),
        "xy_error_m": xy_error, "yaw_error_rad": abs(yaw), "roll_pitch_rad": tilt,
        "linear_speed_m_s": linear, "angular_speed_rad_s": angular, "supported_feet": len(feet),
        "carrier_world_xyz_m": body.xpos.tolist(), "stamp_s": float(data.time),
    }


def arm_clearance(model, data):
    """Check all UR/gripper collision surfaces against the tray's departure volume."""
    carrier = model.geom("departure_envelope").id
    root = model.body("base").id
    robot = model.body_rootid[model.geom_bodyid] == root
    collision = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    nearest = 1.
    closest = ""
    for geom in np.flatnonzero(robot & collision):
        distance = mujoco.mj_geomDistance(model, data, int(geom), carrier, nearest, None)
        if distance < nearest:
            nearest = float(distance)
            closest = model.body(model.geom_bodyid[geom]).name
    return {"clear": nearest >= ARM_CLEARANCE, "min_clearance_m": nearest,
            "required_m": ARM_CLEARANCE, "nearest_arm_body": closest, "stamp_s": float(data.time)}
