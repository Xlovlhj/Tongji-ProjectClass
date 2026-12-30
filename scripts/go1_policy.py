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

from go1 import MOTORS, _slew
from hospital_nav import MAX_FORWARD, MAX_YAW_RATE


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "robots/go1_policy/go1_policy.onnx"
COMMIT = "d59156e099a8785dd58fbce2e25a6ee1f7b5800c"
SHA256 = "386cde6a1eac679e2f2a313ade2b395d9f26905b151ee3b019c2c4163d49b6f2"
POLICY_DT = .020
HOME = np.array([.10, .9, -1.8, -.10, .9, -1.8] * 2)
IMU_OFFSET = np.array([-.01592, -.06659, -.00617])
KP = 35.
DAMPING = .5
# The joystick policy can keep all feet planted at small inputs. Compensate
# continuously from zero, then bound changes at the policy's own sample rate.
WALK_BOOST = 5.
TURN_BOOST = 2.5
YAW_SCALE = 1.35
ACCEL = .85       # m/s²
BRAKE = 1.25      # m/s²
YAW_ACCEL = 3.    # rad/s²


def _response(x, boost):
    """Monotone joystick curve on [0, 1], with no threshold or flat section."""
    return x * (1. + boost) / (1. + boost * x)


def joystick_target(forward, yaw_rate):
    """Keep the original endpoints and fade out turning assistance in cruise."""
    v = max(0., min(1., forward / MAX_FORWARD))
    w = min(1., abs(yaw_rate) / MAX_YAW_RATE)
    speed = MAX_FORWARD * _response(v, WALK_BOOST)
    turn = MAX_YAW_RATE * YAW_SCALE * _response(w, TURN_BOOST * (1. - v)**2)
    return speed, math.copysign(turn, yaw_rate)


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
                             damping=DAMPING, walk_boost=WALK_BOOST, turn_boost=TURN_BOOST,
                             accel_mps2=ACCEL, brake_mps2=BRAKE, yaw_accel_rad_s2=YAW_ACCEL,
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

    def apply(self, forward_mps, yaw_rate_rad_s, *, protective_stop=False):
        if not (math.isfinite(forward_mps) and math.isfinite(yaw_rate_rad_s)):
            raise ValueError("Go1 requires finite speed commands")
        if self.tick % self.stride == 0:
            if protective_stop:
                # A lost scan or unobserved lane must not incur ramp delay.
                self.forward_cmd = self.yaw_cmd = 0.
            else:
                v, w = joystick_target(forward_mps, yaw_rate_rad_s)
                rate = ACCEL if v > self.forward_cmd else BRAKE
                self.forward_cmd = _slew(self.forward_cmd, v, rate * POLICY_DT)
                self.yaw_cmd = _slew(self.yaw_cmd, w, YAW_ACCEL * POLICY_DT)
            self.last_action = predict(self.net, self.observation())
            self.targets = HOME + .5 * self.last_action
            self.metadata["inferences"] += 1
        self.data.ctrl[self.motors] = self.targets
        self.tick += 1
