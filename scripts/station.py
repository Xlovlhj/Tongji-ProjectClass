"""Assemble the pharmacy bench and reproducibly place three free cartons."""

from pathlib import Path

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TABLE_Z = 0.30
BOX_HALF_SIZE = (0.045, 0.025, 0.020)
BOX_TOP_Z = TABLE_Z + 2 * BOX_HALF_SIZE[2]
PICK_BOUNDS = (-0.325, 0.325, 0.345, 0.58)
BASKET_XY = (0.37, 0.16)
BASKET_HALF_INNER = (0.093, 0.075)
BASKET_FLOOR_Z = 0.312
BASKET_RIM_Z = 0.374
COLORS = ("red", "green", "blue")
ARM_AXES = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")


def workstation_spec(scene_name="pharmacy_workstation.xml"):
    """Assemble the workcell, keeping the editable spec for the handoff variant."""
    arm_dir = ROOT / "robots" / "universal_robots_ur5e"
    gripper_path = ROOT / "robots" / "robotiq_2f85" / "2f85.xml"
    spec = mujoco.MjSpec.from_file(str(ROOT / "scene" / scene_name))
    # The included UR XML supplies a meshdir relative to its own source.
    for mesh in spec.meshes:
        mesh.file = str(arm_dir / "assets" / Path(mesh.file).name)
    spec.body("base").pos = spec.site("ur_mount").pos.copy()
    gripper = mujoco.MjSpec.from_file(str(gripper_path))
    spec.attach(gripper, prefix="grip_", site=spec.site("attachment_site"))
    return spec


def build_model():
    return workstation_spec().compile()


def reset(model, seed):
    """Return settled physics data with colors permuted among separated lanes."""
    rng = np.random.default_rng(seed)
    data = mujoco.MjData(model)
    park = (0.0, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0)
    for name, angle in zip(ARM_AXES, park):
        joint = model.joint(name + "_joint").id
        data.qpos[model.jnt_qposadr[joint]] = angle
        data.ctrl[model.actuator(name).id] = angle

    for color, lane in zip(COLORS, rng.permutation([-0.22, 0.0, 0.22])):
        x = lane + rng.uniform(-0.018, 0.018)
        y = 0.46 + rng.uniform(-0.042, 0.042)
        yaw = rng.uniform(-np.pi / 2, np.pi / 2)
        joint = model.joint(f"box_{color}_joint").id
        q = model.jnt_qposadr[joint]
        data.qpos[q:q + 7] = (
            x, y, TABLE_Z + BOX_HALF_SIZE[2] + 0.001,
            np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2),
        )
    mujoco.mj_forward(model, data)
    mujoco.mj_step(model, data, nstep=200)
    mujoco.mj_forward(model, data)
    return data
