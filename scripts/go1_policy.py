"""Deploy the MuJoCo Playground Go1 joystick policy in the two-camera ward.

Observation/action contract adapted from Google LLC's play_go1_joystick.py
(Apache-2.0, attribution and pinned sources in robots/go1_policy/README.md).
Navigation supplies velocity commands in place of a handheld gamepad.
"""
import hashlib
import math
from pathlib import Path

import cv2
import numpy as np

from go1 import MOTORS


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "robots/go1_policy/go1_policy.onnx"
COMMIT = "d59156e099a8785dd58fbce2e25a6ee1f7b5800c"
SHA256 = "386cde6a1eac679e2f2a313ade2b395d9f26905b151ee3b019c2c4163d49b6f2"
POLICY_DT = .020
HOME = np.array([.10, .9, -1.8, -.10, .9, -1.8] * 2)
IMU_OFFSET = np.array([-.01592, -.06659, -.00617])
KP = 35.
DAMPING = .5
# Joystick dead zone measured with this loaded robot. These are commands
# to the network, not measured velocities or lower bounds on body speed.
WALK_MIN = .31
TURN_MIN = .93
YAW_SCALE = 1.35


def load_network(path=WEIGHTS):
    """Validate the actual bytes passed to OpenCV before any paid image request."""
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"无法读取 Go1 运控权重 {path}") from exc
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError(f"Go1 运控权重校验失败 {path}")
    try:
        net = cv2.dnn.readNetFromONNX(np.frombuffer(payload, dtype=np.uint8))
        predict(net, np.zeros((1, 48), np.float32))
    except cv2.error as exc:
        raise ValueError(f"OpenCV 无法执行 Go1 运控权重 {path}") from exc
    return net


def predict(net, observation):
    if observation.shape != (1, 48) or not np.isfinite(observation).all():
        raise ValueError("INVALID_GO1_OBSERVATION")
    net.setInput(observation)
    result = net.forward()
    if result.shape != (1, 12) or not np.isfinite(result).all() or np.max(np.abs(result)) > 1.00001:
        raise ValueError("INVALID_GO1_ACTION")
    return result[0].copy()


class PretrainedGait:
    """One policy and action history per mission. Construct only after release."""

    def __init__(self, model, data, net):
        self.data = data
        self.net = net
        self.stride = round(POLICY_DT / model.opt.timestep)
        if not math.isclose(self.stride * model.opt.timestep, POLICY_DT):
            raise ValueError("GO1_POLICY_TIMESTEP")
        self.motors = np.array([model.actuator(name).id for name in MOTORS])
        joints = model.actuator_trnid[self.motors, 0]
        self.q = model.jnt_qposadr[joints]
        self.v = model.jnt_dofadr[joints]
        self.speed = data.sensor("local_speed").data
        self.gyro = data.sensor("local_gyro").data
        self.rotation = data.site("odom_sensor").xmat.reshape(3, 3)
        self.last_action = np.zeros(12, dtype=np.float32)
        self.targets = data.ctrl[self.motors].copy()
        self.forward_cmd = self.yaw_cmd = 0.
        self.tick = 0
        self.metadata = dict(mode="pretrained", source="google-deepmind/mujoco_playground",
                             commit=COMMIT, file=WEIGHTS.relative_to(ROOT).as_posix(), sha256=SHA256,
                             engine="OpenCV DNN", policy_dt_s=POLICY_DT, kp=KP,
                             damping=DAMPING, walk_min=WALK_MIN, turn_min=TURN_MIN,
                             yaw_scale=YAW_SCALE, motors=list(MOTORS), action_scale=.5, inferences=0)
        # Match the upstream servo and joint damping at release. The ward
        # model retains its masses, rotor inertias, contacts and torque limits.
        model.actuator_gainprm[self.motors, 0] = KP
        model.actuator_biasprm[self.motors, 1] = -KP
        model.dof_damping[self.v] = DAMPING

    def observation(self):
        # Translate velocity from the odometer at the trunk origin to the
        # training IMU using rigid body kinematics, all in trunk coordinates.
        velocity = self.speed + np.cross(self.gyro, IMU_OFFSET)
        return np.concatenate((velocity, self.gyro, -self.rotation[2],
                               self.data.qpos[self.q] - HOME, self.data.qvel[self.v],
                               self.last_action, (self.forward_cmd, 0., self.yaw_cmd)),
                              dtype=np.float32).reshape(1, 48)

    def apply(self, forward_mps, yaw_rate_rad_s):
        if not (math.isfinite(forward_mps) and math.isfinite(yaw_rate_rad_s)):
            raise ValueError("Go1 requires finite speed commands")
        if self.tick % self.stride == 0:
            # The follower slows near each waypoint. A small nonzero command
            # can leave all four feet planted indefinitely. Preserve true stops.
            v = min(.40, forward_mps)
            w = max(-.70, min(.70, yaw_rate_rad_s))
            self.forward_cmd = max(WALK_MIN, v) if v > .06 else 0.
            turn = TURN_MIN if not self.forward_cmd and abs(w) > .25 else 0.
            self.yaw_cmd = math.copysign(max(turn, abs(w)*YAW_SCALE), w)
            self.last_action = predict(self.net, self.observation())
            self.targets = HOME + .5 * self.last_action
            self.metadata["inferences"] += 1
        self.data.ctrl[self.motors] = self.targets
        self.tick += 1
