"""Physical UR5e / 2F-85 pick-and-place control for the medicine workcell.

The damped Jacobian solve follows the UR5e example in third_party/mjctrl
(Apache-2.0). Workcell motion, joint mapping and contact checks are project code.
"""

import itertools

import mujoco
import numpy as np

import station


GRIP_CLOSED = 255.0
POSITION_TOLERANCE = 0.0035
ANGLE_TOLERANCE = 0.035


def tool_orientation(yaw):
    """The fingers close along local Y and the jaw points down along local Z."""
    y = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    return np.column_stack([np.cross(y, z), y, z])


def rotation_error(target, current):
    """Shortest rotation taking the current site axes to the target, in world axes."""
    current_q, target_q, inverse, delta = (np.empty(4) for _ in range(4))
    mujoco.mju_mat2Quat(current_q, current.ravel())
    mujoco.mju_mat2Quat(target_q, target.ravel())
    mujoco.mju_negQuat(inverse, current_q)
    mujoco.mju_mulQuat(delta, target_q, inverse)
    error = np.empty(3)
    mujoco.mju_quat2Vel(error, delta, 1.0)
    return error


class MotionFailure(Exception):
    """An action failed its physical or numerical completion condition."""


class Arm:
    def __init__(self, model, data, target_class, on_step):
        self.model = model
        self.data = data
        self.on_step = on_step
        joints = [model.joint(name + "_joint").id for name in station.ARM_AXES]
        self.qaddr = model.jnt_qposadr[joints]
        self.dofs = model.jnt_dofadr[joints]
        self.limits = model.jnt_range[joints]
        self.act = np.array([model.actuator(name).id for name in station.ARM_AXES])
        self.kp = model.actuator_gainprm[self.act, 0]
        self.kd = -model.actuator_biasprm[self.act, 2]
        self.grip = model.actuator("grip_fingers_actuator").id
        self.site = model.site("grip_pinch").id
        self.box = model.geom(f"box_{target_class}_geom").id if target_class else None
        self.pads = {
            model.geom(f"grip_{side}_pad{number}").id: side
            for side in ("left", "right") for number in (1, 2)
        }
        base = model.body("base").id
        self.robot_geoms = set(np.flatnonzero(model.body_rootid[model.geom_bodyid] == base))
        # In the RGB-D workcell the pads may touch a payload, without a
        # privileged colour-to-object binding. Verify identity using the image.
        self.payloads = ({self.box} if target_class else {
            model.geom(f"box_{label}_{part}").id
            for label in station.COLORS for part in ("geom", "cap")})
        self.forbidden = set(range(model.ngeom)) - self.robot_geoms - self.payloads
        self.scratch = mujoco.MjData(model)
        self.dt = model.opt.timestep
        self.stage = None
        self.stages = []
        self.held_q = data.qpos[self.qaddr].copy()
        self.fingers = 0.0
        self.initial_z = float(data.geom_xpos[self.box, 2]) if target_class else None
        self.lift_m = 0.0
        self.lift_verified = False
        self.pinch_verified = False
        self.released = False
        self.retracted = False

    def begin(self, name):
        self.stage = {"name": name, "start_s": float(self.data.time), "success": False}
        self.stages.append(self.stage)

    def end(self):
        self.stage.update(success=True, end_s=float(self.data.time))

    def tick(self, q, velocity=0.0):
        # Feed forward robot bias through the XML position servos, preserving force limits.
        torque = self.data.qfrc_bias[self.dofs] - self.data.qfrc_gravcomp[self.dofs]
        command = q + (torque + self.kd * velocity) / self.kp
        lo, hi = self.model.actuator_ctrlrange[self.act].T
        self.data.ctrl[self.act] = np.clip(command, lo, hi)
        self.data.ctrl[self.grip] = self.fingers
        mujoco.mj_step(self.model, self.data)
        if self.on_step is not None:
            self.on_step(self.stage["name"], self.model, self.data)
        for contact in self.data.contact:
            first, second = contact.geom
            if first in self.forbidden and second in self.robot_geoms:
                first, second = second, first
            if first in self.robot_geoms and second in self.forbidden and contact.efc_address >= 0:
                self.stage["collision"] = {
                    "robot_body": self.model.body(self.model.geom_bodyid[first]).name,
                    "contact_geom": self.model.geom(second).name,
                }
                raise MotionFailure("UNEXPECTED_CONTACT")

    def solve(self, position, orientation, initial):
        """Damped site-Jacobian IK in scratch data. Only six UR hinge joints participate."""
        model, work = self.model, self.scratch
        q = initial.copy()
        jp = np.empty((3, model.nv))
        jr = np.empty_like(jp)
        damping = 0.012**2 * np.eye(6)
        for _ in range(140):
            work.qpos[self.qaddr] = q
            mujoco.mj_kinematics(model, work)
            mujoco.mj_comPos(model, work)
            delta = position - work.site_xpos[self.site]
            rotation = rotation_error(orientation, work.site_xmat[self.site].reshape(3, 3))
            if np.linalg.norm(delta) < 0.0003 and np.linalg.norm(rotation) < 0.002:
                return q
            mujoco.mj_jacSite(model, work, jp, jr, self.site)
            jac = np.vstack([jp[:, self.dofs], jr[:, self.dofs]])
            correction = jac.T @ np.linalg.solve(jac @ jac.T + damping, np.r_[delta, rotation])
            q += correction / max(1.0, np.max(np.abs(correction)) / 0.16)
            q = np.clip(q, self.limits[:, 0], self.limits[:, 1])
        return None

    def move(self, name, point, axes, duration, q_goal=None):
        self.begin(name)
        self.stage["target_pinch_world_m"] = point.tolist()
        q0 = self.data.qpos[self.qaddr].copy()
        if q_goal is None:
            q_goal = self.solve(point, axes, q0)
        if q_goal is None:
            raise MotionFailure("IK_UNREACHABLE")
        delta = q_goal - q0
        # Smooth cubic interpolation, capped at roughly 1.5 rad/s on the fastest axis.
        duration = max(duration, float(np.max(abs(delta))))
        steps = max(1, int(np.ceil(duration / self.dt)))
        for i in range(1, steps + 1):
            u = i / steps
            self.tick(q0 + (3 - 2 * u) * u**2 * delta,
                      6 * u * (1 - u) / (steps * self.dt) * delta)
        self.held_q = q_goal
        for _ in range(int(1.0 / self.dt)):
            self.tick(q_goal)
            pos_err = float(np.linalg.norm(point - self.data.site_xpos[self.site]))
            angle_err = float(np.linalg.norm(rotation_error(
                axes, self.data.site_xmat[self.site].reshape(3, 3))))
            if pos_err <= POSITION_TOLERANCE and angle_err <= ANGLE_TOLERANCE:
                break
        self.stage.update(error_m=pos_err, angle_error_rad=angle_err)
        if pos_err > POSITION_TOLERANCE or angle_err > ANGLE_TOLERANCE:
            raise MotionFailure("POSE_TIMEOUT")
        self.end()

    def hold(self, seconds):
        for _ in range(int(np.ceil(seconds / self.dt))):
            self.tick(self.held_q)

    def contacts(self, pad_bodies=None):
        """Only a contact with positive normal load counts as a supporting contact."""
        touching = set()
        force = np.empty(6)
        for i, contact in enumerate(self.data.contact):
            if contact.geom1 in self.payloads:
                payload, other = contact.geom1, contact.geom2
            elif contact.geom2 in self.payloads:
                payload, other = contact.geom2, contact.geom1
            else:
                continue
            if contact.efc_address < 0:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, force)
            if force[0] > 0.005:
                touching.add(other)
                if pad_bodies is not None and other in self.pads:
                    pad_bodies.add(self.model.geom_bodyid[payload])
        return touching

    def grip_sides(self):
        bodies = set()
        sides = {self.pads[g] for g in self.contacts(bodies) if g in self.pads}
        if len(bodies) > 1:
            raise MotionFailure("MULTIPLE_PAYLOADS_TOUCHED")
        return sides

    def check_basket(self):
        """Independent physical outcome check after release; never used to select grab pose."""
        half = self.model.geom_size[self.box, :3]
        local_corners = np.array(list(itertools.product(*[(-x, x) for x in half])))
        axes = self.data.geom_xmat[self.box].reshape(3, 3)
        corners = self.data.geom_xpos[self.box] + local_corners @ axes.T
        basket_floor = self.model.geom("basket_floor").id
        floor_axes = self.data.geom_xmat[basket_floor].reshape(3, 3)
        in_basket = (corners - np.array([*station.BASKET_XY, station.BASKET_FLOOR_Z])) @ floor_axes
        sides_clear = bool(np.all(abs(in_basket[:, :2]) <= np.asarray(station.BASKET_HALF_INNER) + 0.001))
        contacts = self.contacts()
        return {
            "whole_box_inside": bool(sides_clear and in_basket[:, 2].min() >= -0.002
                                     and in_basket[:, 2].max() <= station.BASKET_RIM_Z - station.BASKET_FLOOR_Z + 0.002),
            "on_basket_floor": basket_floor in contacts,
            "clear_of_pads": not bool(contacts.intersection(self.pads)),
            "box_center_world_m": self.data.geom_xpos[self.box].tolist(),
        }

    def pick(self, grasp, yaw):
        pre = grasp + [0, 0, 0.14]
        current = self.data.qpos[self.qaddr].copy()
        park_position = self.data.site_xpos[self.site].copy()
        park_axes = self.data.site_xmat[self.site].reshape(3, 3).copy()
        candidates = []
        for angle in (yaw, yaw + np.pi):
            axes = tool_orientation(angle)
            q = self.solve(pre, axes, current)
            if q is not None:
                candidates.append((np.linalg.norm(q - current), axes, q))
        if not candidates:
            self.begin("pregrasp")
            raise MotionFailure("IK_UNREACHABLE")
        _, axes, q = min(candidates, key=lambda choice: choice[0])
        self.move("pregrasp", pre, axes, 1.30, q)
        self.move("approach", grasp, axes, 1.20)
        self.begin("close")
        self.fingers = GRIP_CLOSED
        self.hold(0.65)
        sides = self.grip_sides()
        self.stage["target_pad_contacts"] = sorted(sides)
        if len(sides) != 2:
            raise MotionFailure("TWO_SIDED_CONTACT_MISSING")
        self.pinch_verified = True
        self.end()
        self.move("test_lift", grasp + [0, 0, 0.06], axes, 0.80)
        self.begin("verify_lift")
        self.hold(0.22)
        if self.initial_z is None:
            self.lift_m = float(self.data.site_xpos[self.site, 2] - grasp[2])
            self.stage["lift_source"] = "pinch_fk_and_pad_contact"
        else:
            self.lift_m = float(self.data.geom_xpos[self.box, 2] - self.initial_z)
        sides = self.grip_sides()
        self.stage.update(lift_m=self.lift_m, target_pad_contacts=sorted(sides))
        if self.lift_m < 0.040 or len(sides) != 2:
            raise MotionFailure("TEST_LIFT_FAILED")
        self.lift_verified = True
        self.end()
        self.park_pose = park_position, park_axes, current
        return pre, axes

    def place(self, point, high_z, pre, axes, park_after_release):
        self.move("carry", np.r_[point[:2], high_z], axes, 1.60)
        self.move("lower", point, axes, 1.15)
        self.begin("release")
        if len(self.grip_sides()) != 2:
            raise MotionFailure("LOST_BEFORE_RELEASE")
        self.fingers = 0.0
        self.hold(0.60)
        self.released = not self.grip_sides()
        if not self.released:
            raise MotionFailure("RELEASE_FAILED")
        self.end()
        self.move("retreat", np.r_[point[:2], high_z], axes, 1.0)
        self.move("clear_basket", pre, axes, 1.60)
        if park_after_release:
            park_position, park_axes, current = self.park_pose
            self.move("park_arm", park_position, park_axes, 1.6, current)
        self.retracted = True

    def execute(self, grasp, yaw, drop_surface, verify_placement, park_after_release):
        """Legacy fixed-bench experiment only. Never target a moving rack here."""
        if self.model.body("basket").parentid[0] != 0:
            raise ValueError("Mounted trays require the vision-guided routine")
        pre, axes = self.pick(grasp, yaw)
        floor = ([*station.BASKET_XY, station.BASKET_FLOOR_Z]
                 if drop_surface is None else np.asarray(drop_surface))
        rim_height = station.BASKET_RIM_Z - station.BASKET_FLOOR_Z
        high_z = max(grasp[2] + 0.18, floor[2] + rim_height + 0.12)
        self.move("raise", np.r_[grasp[:2], high_z], axes, 0.90)
        point = np.r_[floor[:2], floor[2] + station.BOX_HALF_SIZE[2] + .020]
        self.place(point, high_z, pre, axes, park_after_release)
        if not verify_placement:
            return
        self.begin("verify_placement")
        self.hold(0.35)
        outcome = self.check_basket()
        self.stage.update(outcome)
        if not (outcome["whole_box_inside"] and outcome["on_basket_floor"] and outcome["clear_of_pads"]):
            raise MotionFailure("PLACEMENT_FAILED")
        self.end()


def run_pick_place(model, data, target_class, grasp_xyz, closing_yaw, *, on_step=None,
                   drop_surface=None, verify_placement=True, park_after_release=False):
    """Pick at a vision-derived world pose. on_step(stage, model, data) follows every mj_step."""
    arm = Arm(model, data, target_class, on_step)
    error = None
    try:
        arm.execute(np.asarray(grasp_xyz, dtype=float), float(closing_yaw), drop_surface, verify_placement,
                    park_after_release)
    except MotionFailure as exc:
        error = str(exc)
        arm.stage.update(failure_reason=error, end_s=float(data.time))
    return {
        "success": error is None,
        "failure_reason": error,
        "stages": arm.stages,
        "lift_m": arm.lift_m,
        "two_sided_grasp": arm.pinch_verified,
        "lift_verified": arm.lift_verified,
        "released": arm.released,
        "retracted": arm.retracted,
        "assisted_grasp": False,
        "placement": arm.check_basket() if verify_placement else None,
    }
