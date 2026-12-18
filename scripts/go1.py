"""Unitree Go1 from MuJoCo Menagerie. Joint control only, SI units."""
import math
from pathlib import Path
from weakref import WeakKeyDictionary

import mujoco
import numpy as np


SOURCE = Path(__file__).resolve().parents[1] / "robots" / "unitree_go1" / "go1.xml"
LEGS = ("FR", "FL", "RR", "RL")
MOTORS = tuple(f"go1_{leg}_{joint}" for leg in LEGS for joint in ("hip", "thigh", "calf"))
STAND = (0., .90, -1.80)
PERIOD = .22
STANCE = .63
STEP_HEIGHT = .028
LINK = .213
HIP_OFFSET = .080
LEG_LENGTH = 2. * LINK * math.cos(STAND[1])
_FOOT_IDS = WeakKeyDictionary()


def add_go1(spec, xy=(.54, .02)):
    """Attach the Go1 from the pinned XML. Adjust only the in-memory scene."""
    if not SOURCE.is_file():
        raise FileNotFoundError(f"缺少 {SOURCE}，请运行 python3 scripts/go1_assets.py 恢复模型")
    dog = mujoco.MjSpec.from_file(str(SOURCE))
    dog.body("trunk").joints[0].name = "free"
    dog.body("trunk").pos = [*xy, .289]
    dog.option.impratio = spec.option.impratio
    dog.option.cone = spec.option.cone
    # Use firmer foot pads on the hospital floor. Stock solimp gives >1 cm
    # compression in quiet stance and the calf can reach the floor in trot.
    for name in LEGS:
        dog.geom(name).solimp = [.9, .95, .023, .5, 2.]
        dog.geom(name).solref = [.009, 1.]
    dog.delete(dog.key("home"))
    spec.attach(dog, prefix="go1_", frame=spec.worldbody.add_frame())
    return spec.body("go1_trunk")


def foot_ids(model):
    """Cache per compiled scene without prolonging its lifetime between trials."""
    ids = _FOOT_IDS.get(model)
    if ids is None:
        ids = frozenset(model.geom("go1_" + leg).id for leg in LEGS)
        _FOOT_IDS[model] = ids
    return ids


def init_pose(model, data):
    """Only call at scene reset, before the first physics step."""
    for name, angle in zip(MOTORS, STAND * 4):
        data.joint(name + "_joint").qpos[0] = angle
        data.actuator(name).ctrl[0] = angle


def _foot_angles(phase, x_hip, y_foot, offset, forward, yaw_rate, lift):
    """Solve the 3R chain for a stance arc followed by a smooth swing."""
    t = STANCE / 2. - phase
    height = LEG_LENGTH
    if phase > STANCE:
        u = (phase - STANCE) / (1. - STANCE)
        t += u * u * (3. - 2. * u)
        height -= lift * math.sin(math.pi * u)**2
    t *= PERIOD
    sn, cm = math.sin(yaw_rate * t), math.cos(yaw_rate * t) - 1.
    dx, dy = forward * t, 0.
    if abs(yaw_rate) > 1e-6:
        dx, dy = forward * sn / yaw_rate, -forward * cm / yaw_rate
    x = cm * x_hip - sn * y_foot + dx
    y = offset + sn * x_hip + cm * y_foot + dy
    # The physical thigh attaches 80 mm to the side of the hip joint.
    h = math.sqrt(height**2 + y**2 - offset**2)
    hip = math.atan2(y, height) - math.atan2(offset, h)
    flex = math.acos(math.hypot(x, h) / (2. * LINK))
    return hip, flex - math.atan2(x, h), -2. * flex


def _slew(current, target, step):
    return current + min(step, max(-step, target - current))


class Gait:
    """Trot on level floors. Call once per MuJoCo step after dispatch."""

    def __init__(self, model, data):
        self.dt = model.opt.timestep
        self.data = data
        self.phase = .05
        self.speed = self.turn = self.gain = 0.
        self.legs = []
        for leg in LEGS:
            x, y, _ = model.body(f"go1_{leg}_hip").pos
            offset = HIP_OFFSET if leg.endswith("L") else -HIP_OFFSET
            phase = .5 if leg in ("FL", "RR") else 0.
            self.legs.append((phase, float(x), float(y) + offset, offset))
        self.motors = np.array([model.actuator(n).id for n in MOTORS])
        joints = model.actuator_trnid[self.motors, 0]
        self.q = model.jnt_qposadr[joints]
        self.v = model.jnt_dofadr[joints]
        self.targets = np.empty(12)

    def apply(self, forward_mps, yaw_rate_rad_s):
        if not (math.isfinite(forward_mps) and math.isfinite(yaw_rate_rad_s)):
            raise ValueError("Go1 requires finite speed commands")
        v = max(0., min(.40, forward_mps))
        w = max(-.75, min(.75, yaw_rate_rad_s))
        # Account for the measured backward drift during swing and in-place turns.
        drift = .055 * min(1., math.hypot(v, .22*w) / .04)
        self.speed = _slew(self.speed, v + drift, self.dt * .8)
        self.turn = _slew(self.turn, w, self.dt * 2.)
        self.phase = (self.phase + self.dt / PERIOD) % 1.
        lift = STEP_HEIGHT * min(1., math.hypot(self.speed, .24 * self.turn) / .05)
        for index, (offset_phase, x, y, offset) in enumerate(self.legs):
            self.targets[3*index:3*index+3] = _foot_angles(
                (self.phase + offset_phase) % 1., x, y, offset, self.speed, self.turn, lift)
        # Phase in PD feedback via the original 100 Nm/rad position servos.
        # All motor forces still obey the XML limits. No force on trunk or cargo.
        self.gain = min(1., self.gain + self.dt / .30)
        error = self.targets - self.data.qpos[self.q]
        feedback = 2. * error - .012 * self.data.qvel[self.v]
        self.data.ctrl[self.motors] = self.targets + self.gain * feedback
