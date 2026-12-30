"""Two independent, physically actuated Go1 carriers sharing one MuJoCo clock.

Only set_pose/init_second_dog set joint state at simulation reset. Each FleetDog
reads its own sensors and writes its 12 position servos. The caller owns mj_step.
"""
import math

import mujoco as mj
import numpy as np

import dispensary
import go1
import go1_policy
import laser_slam
from hospital_nav import WAYPOINT_RADIUS

STAND = np.array(go1.STAND*4)


def _prefix(which):
    if which not in ("A", "B"):
        raise ValueError("Expected dog A or B")
    return "" if which == "A" else "b_"


def add_second_dog(spec, xy, yaw=0., offset=(0., 0., 0.), tray_yaw=0.):
    """Add B to a dispensary scene. Call laser_slam.add_sensors(spec) once for A."""
    child = mj.MjSpec()
    child.option.impratio = spec.option.impratio
    child.option.cone = spec.option.cone
    trunk = go1.add_go1(child, xy)
    trunk.quat = [math.cos(yaw/2), 0., 0., math.sin(yaw/2)]
    dispensary.add_tray(trunk, offset, tray_yaw)
    dispensary.add_carrier_sensors(trunk)
    laser_slam.add_sensors(child)
    spec.attach(child, prefix="b_", frame=spec.worldbody.add_frame())
    return spec.body("b_go1_trunk")


def init_second_dog(model, data):
    if data.time != 0.:
        raise ValueError("Initialize both carriers before the first physics step")
    for name, angle in zip(go1.MOTORS, go1.STAND * 4):
        data.joint("b_" + name + "_joint").qpos[0] = angle
        data.actuator("b_" + name).ctrl[0] = angle


def set_pose(model, data, which, x, y, yaw):
    """Initial condition only, before the first mj_step."""
    if data.time != 0. or not all(math.isfinite(v) for v in (x, y, yaw)):
        raise ValueError("Invalid pose or attempted to relocate a running dog")
    joint = data.joint(_prefix(which) + "go1_free")
    joint.qpos[:2] = (x, y)
    joint.qpos[3:] = (math.cos(yaw/2), 0., 0., math.sin(yaw/2))
    (go1.init_pose if which == "A" else init_second_dog)(model, data)


class _Names:
    """Redirect named lookups for existing single-robot controllers only."""

    def __init__(self, obj, prefix):
        self.obj = obj
        self.prefix = prefix

    def __getattr__(self, key):
        value = getattr(self.obj, key)
        if key in ("site", "body", "sensor", "actuator"):
            return lambda name: value(self.prefix + name)
        return value


def _foot(phase, hip_x, foot_y, offset, vx, vy, w, lift):
    """3R inverse kinematics like go1._foot_angles, with a lateral component."""
    t = go1.STANCE / 2 - phase
    height = go1.LEG_LENGTH
    if phase > go1.STANCE:
        u = (phase - go1.STANCE) / (1 - go1.STANCE)
        t += u*u*(3-2*u)
        height -= lift * math.sin(math.pi*u)**2
    t *= go1.PERIOD
    sn, cm = math.sin(w*t), math.cos(w*t)-1.
    dx, dy = vx*t, vy*t
    if abs(w) > 1.e-6:
        dx, dy = (vx*sn + vy*cm)/w, (vy*sn - vx*cm)/w
    x = cm*hip_x - sn*foot_y + dx
    y = offset + sn*hip_x + cm*foot_y + dy
    h = math.sqrt(height**2 + y**2 - offset**2)
    hip = math.atan2(y, height) - math.atan2(offset, h)
    flex = math.acos(math.hypot(x, h) / (2 * go1.LINK))
    return hip, flex - math.atan2(x, h), -2 * flex


class _Maneuver(go1.Gait):
    """Controlled reverse, side steps and final heading at an unloading station."""
    lateral = 0.

    def move(self, vx, vy, w):
        dt = self.dt
        self.speed = go1._slew(self.speed, vx, dt*.8)
        self.lateral = go1._slew(self.lateral, vy, dt*.7)
        self.turn = go1._slew(self.turn, w, dt*2.)
        self.phase = (self.phase + dt/go1.PERIOD) % 1.
        intensity = min(1., math.hypot(self.speed, self.lateral, .24*self.turn)/.025)
        lift = go1.STEP_HEIGHT * intensity
        # A small forward bias cancels the swing-induced drift observed on the Go1.
        for i, (phase, x, y, offset) in enumerate(self.legs):
            self.targets[3*i:3*i+3] = _foot(
                (self.phase+phase) % 1., x, y, offset, self.speed + .055*intensity,
                self.lateral, self.turn, lift)
        self.gain = min(1., self.gain + dt/.30)
        error = self.targets - self.data.qpos[self.q]
        feedback = 2.*error - .012*self.data.qvel[self.v]
        self.data.ctrl[self.motors] = self.targets + self.gain*feedback


def _clip(value, bound):
    return max(-bound, min(bound, value))


class FleetDog:
    """One waypoint at a time. net=None selects the analytical gait throughout."""

    def __init__(self, model, data, which, net=None):
        self.model, self.data, self.which = model, data, which
        self.prefix = _prefix(which)
        self._m, self._d = _Names(model, self.prefix), _Names(data, self.prefix)
        self.body = self._d.body("go1_trunk")
        self.local_speed = self._d.sensor("local_speed").data
        self.local_gyro = self._d.sensor("local_gyro").data
        self.dt = model.opt.timestep
        self.net, self.policy = net, None
        self.trim = _Maneuver(self._m, self._d)
        self.motors = self.trim.motors
        self._kp = model.actuator_gainprm[self.motors, 0].copy()
        self._damping = model.dof_damping[self.trim.v].copy()
        self.feet = frozenset(model.geom(self.prefix+"go1_"+leg).id for leg in go1.LEGS)
        self.goal = None
        self.done, self.paused = True, False
        self.mode = "stand"
        self.odom_pose = None
        self.inferences = 0
        self._settled = 0.
        self._blend_end = 0.

    @property
    def pose(self):
        """Simulator reference, for scoring or controller debugging."""
        b = self.body
        return float(b.xpos[0]), float(b.xpos[1]), math.atan2(b.xmat[3], b.xmat[0])

    @property
    def speed(self):
        return math.hypot(*self.local_speed)

    @property
    def omega(self):
        return math.hypot(*self.local_gyro)

    def make_slam(self, seed, initial_pose):
        slam = laser_slam.LaserSlam(self._m, seed, initial_pose)
        # mj_multiRay expects the actual C++ model, after sensor lookup is complete.
        slam.sensors.model = self.model
        return slam

    def odometry(self, initial_pose):
        """Initialize ideal onboard 3-D gyro/velocity integration at a known pose."""
        self.odom_pose = tuple(map(float, initial_pose))
        x, y, yaw = self.odom_pose
        self._q = np.array([math.cos(yaw/2), 0., 0., math.sin(yaw/2)])
        self._rot = np.empty(9)
        self._stamp = self.data.time

    def _measure(self):
        dt = self.data.time - self._stamp
        if dt > 0.:
            self._stamp = self.data.time
            mj.mju_quatIntegrate(self._q, self.local_gyro, dt)
            mj.mju_quat2Mat(self._rot, self._q)
            vx, vy, _ = self._rot.reshape(3, 3) @ self.local_speed
            x, y, _ = self.odom_pose
            self.odom_pose = (float(x + vx*dt), float(y + vy*dt),
                              math.atan2(self._rot[3], self._rot[0]))

    def goto(self, x, y, yaw=None, reverse=False, precise=True):
        if not all(math.isfinite(v) for v in (x, y, yaw if yaw is not None else 0.)):
            raise ValueError("Invalid waypoint")
        self.goal = (x, y, yaw)
        self.reverse, self.precise = reverse, precise
        self.done, self.paused = False, False
        self._settled = 0.
        self._approach = False

    def pause(self):
        self.paused = True

    def resume(self):
        self.paused = False

    def _drive(self, vx, w):
        if self.policy is None:
            self._blend_end = 0.
            self.policy = go1_policy.PretrainedGait(self._m, self._d, self.net)
        self.mode = "pretrained"
        if self.policy.tick % self.policy.stride == 0:
            self.inferences += 1
        self.policy.apply(vx, w)

    def _position(self, vx, vy, w):
        if self.policy is not None:
            # Preserve servo torque while changing gains, then ease all four
            # feet back into the neutral stance before taking short steps.
            q = self.data.qpos[self.trim.q]
            self._blend_from = q + (self.data.ctrl[self.motors] - q)*go1_policy.KP/self._kp
            self._blend_end = self.data.time + .60
            self.model.actuator_gainprm[self.motors, 0] = self._kp
            self.model.actuator_biasprm[self.motors, 1] = -self._kp
            self.model.dof_damping[self.trim.v] = self._damping
            self.policy = None
            self.trim = _Maneuver(self._m, self._d)
        if self.data.time < self._blend_end:
            u = (self._blend_end - self.data.time) / .6
            weight = u*u*(3-2*u)
            self.data.ctrl[self.motors] = weight*self._blend_from + (1-weight)*STAND
            self.mode = "transition"
            return
        self.mode = "analytic"
        self.trim.move(vx, vy, w)

    def step(self, pose=None):
        """Call immediately before every shared mj_step, including while paused."""
        if self.odom_pose is not None:
            self._measure()
        if self.goal is None:
            return
        if self.done or self.paused:
            if self.policy is not None:
                self._drive(0., 0.)
            else:
                self._position(0., 0., 0.)
            return
        if pose is None:
            pose = self.odom_pose if self.odom_pose is not None else self.pose
        x, y, yaw = pose
        gx, gy, heading = self.goal
        dx, dy = gx-x, gy-y
        dist = math.hypot(dx, dy)
        if not math.isfinite(dist) or not math.isfinite(yaw):
            raise ValueError("Invalid estimated pose")
        error = math.remainder(math.atan2(dy, dx) - yaw + (math.pi if self.reverse else 0.), math.tau)
        turn = 0. if heading is None else math.remainder(heading-yaw, math.tau)
        cruise = self.net is not None and not self.reverse and not self._approach
        through = not self.precise and heading is None
        if cruise and dist > (.085 if through else .27):
            alignment = max(0., min(1., (.35-abs(error))/.22))
            self._drive(min(.40, 1.3*dist)*alignment, _clip(2.1*error, .7))
            return
        self._approach = True
        if self.policy is not None:
            # A footfall can momentarily look stationary during braking.
            # Finish the command ramp before accepting a stop or changing gait.
            if self.policy.forward_cmd or self.policy.yaw_cmd:
                self._settled = 0.
                self._drive(0., 0.)
                return
            if through and dist <= WAYPOINT_RADIUS:
                self._drive(0., 0.)
                self._settled = self._settled+self.dt if self.speed <= .03 and self.omega <= .08 else 0.
                self.done = self._settled >= .35
                return
            if self.speed > .035 or self.omega > .1:
                self._drive(0., 0.)
                return
        if dist > .28:
            vx = (-.29 if self.reverse else .38) * max(0., min(1., (.35-abs(error))/.22))
            self._position(vx, 0., _clip(2.1*error, .70))
            return
        c, s = math.cos(yaw), math.sin(yaw)
        tol = .012 if self.precise else .065
        if dist <= tol and abs(turn) < .030:
            self._position(0., 0., 0.)
            at_rest = self.mode != "transition" and self.speed <= .022 and self.omega <= .065
            self._settled = self._settled+self.dt if at_rest else 0.
            self.done = self._settled >= .35
            return
        self._settled = 0.
        vx = _clip(1.8*(dx*c + dy*s), .20)
        vy = _clip(1.8*(-dx*s + dy*c), .14)
        self._position(vx, vy, _clip(2.1*turn, .65))
