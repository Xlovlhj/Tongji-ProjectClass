"""Per-bed UR5e, 2F-85 and wrist RGB-D. The fleet owns the physics clock."""

import math

import cv2
import mujoco as mj
import numpy as np

import bottles
import cargo_vision
import dispensary
import hospital
import station
import tray_vision as tv
from arm_control import (ANGLE_TOLERANCE, GRIP_CLOSED, POSITION_TOLERANCE,
                         Arm, MotionFailure, rotation_error, tool_orientation)
from run_pick_place import save_rgb
from visual_loading import capture

TABLE_Z = .585
MOUNT_Z = .555
# Clear the syrup cap with the palm while both pads remain on the cylinder.
GRIP_FRACTION = .435
HOME = (math.pi / 2, -math.pi / 2, math.pi / 2, -math.pi / 2, -math.pi / 2, 0.)


def prefix(bed):
    return bed + "_ur_"


def camera(bed):
    return prefix(bed) + tv.WRIST


def slot(bed, target):
    x, y = hospital.GOALS[bed]
    return np.array([x + .85, y - .79 + .145 * (bottles.COLORS.index(target) - 1), TABLE_Z])


def install(spec):
    """Add solid medicine cabinets beside the foot of each bed and two independent arms."""
    for bed, (x, y) in hospital.GOALS.items():
        name = prefix(bed)
        base = [x + .39, y - .57, MOUNT_Z]
        spec.worldbody.add_geom(name="ward_" + name + "stand", type=mj.mjtGeom.mjGEOM_CYLINDER,
                                pos=[*base[:2], MOUNT_Z / 2], size=[.075, MOUNT_Z / 2, 0.],
                                rgba=[.26, .39, .42, 1])
        spec.worldbody.add_geom(name="ward_" + name + "cabinet", type=mj.mjtGeom.mjGEOM_BOX,
                                pos=[x + .90, y - .79, TABLE_Z / 2], size=[.24, .25, TABLE_Z / 2],
                                rgba=[.78, .88, .89, 1], friction=[1., .008, .001])
        for color in bottles.COLORS:
            spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_CYLINDER,
                                    pos=slot(bed, color) + [0, 0, .0001], size=[.056, .0001, 0.],
                                    rgba=[.13, .48, .54, 1], **dispensary.PAINT)
        robots = station.ROOT / "robots"
        arm = mj.MjSpec.from_file(str(robots / "universal_robots_ur5e/ur5e.xml"))
        arm.delete(arm.key("home"))
        arm.option.impratio = spec.option.impratio
        arm.option.cone = spec.option.cone
        gripper = mj.MjSpec.from_file(str(robots / "robotiq_2f85/2f85.xml"))
        arm.attach(gripper, prefix="grip_", site=arm.site("attachment_site"))
        dispensary.add_cameras(arm)
        for cam in list(arm.cameras):
            if cam.name != tv.WRIST:
                arm.delete(cam)
        arm.body("base").pos = base
        spec.attach(arm, prefix=name, frame=spec.worldbody.add_frame())


def reset(model, data):
    """Call only at initialisation, before the first integration step."""
    if data.time != 0.:
        raise ValueError("Cannot reposition bedside arms while simulation is running")
    for bed in hospital.GOALS:
        for axis, angle in zip(station.ARM_AXES, HOME):
            name = prefix(bed) + axis
            data.joint(name + "_joint").qpos[0] = angle
            data.actuator(name).ctrl[0] = angle


class Unloader(Arm):
    """Use Arm's IK, orientation and contact checks on the selected joint set."""

    def __init__(self, model, data, bed, target, renderer, *, output=None):
        self.model, self.data = model, data
        self.bed, self.target, self.renderer = bed, target, renderer
        self.output = output
        self.name = p = prefix(bed)
        axes = [p + n for n in station.ARM_AXES]
        joints = [model.joint(n + "_joint").id for n in axes]
        self.qaddr = model.jnt_qposadr[joints]
        self.dofs = model.jnt_dofadr[joints]
        self.limits = model.jnt_range[joints]
        self.act = np.array([model.actuator(n).id for n in axes])
        self.kp = model.actuator_gainprm[self.act, 0]
        self.kd = -model.actuator_biasprm[self.act, 2]
        self.grip = model.actuator(p + "grip_fingers_actuator").id
        self.site = model.site(p + "grip_pinch").id
        self.pads = {model.geom(p + f"grip_{side}_pad{number}").id: side
                     for side in ("left", "right") for number in (1, 2)}
        base = model.body(p + "base").id
        self.robot_geoms = set(np.flatnonzero(model.body_rootid[model.geom_bodyid] == base))
        self.payloads = {model.geom(f"box_{target}_{part}").id for part in ("geom", "cap")}
        self.cabinet = model.geom("ward_" + p + "cabinet").id
        self.scratch = mj.MjData(model)
        self.dt = model.opt.timestep
        self.held_q = data.qpos[self.qaddr].copy()
        self.fingers = 0.
        self.stage = None
        self.stages = []
        self.result = dict(bed=bed, target=target, stages=self.stages, camera=camera(bed),
                           success=False, assisted_grasp=False)

    def _tick(self, q, velocity=0.):
        # Compensate gravity through the same bounded servo commands as the pharmacy.
        torque = self.data.qfrc_bias[self.dofs] - self.data.qfrc_gravcomp[self.dofs]
        command = q + (torque + self.kd * velocity) / self.kp
        lo, hi = self.model.actuator_ctrlrange[self.act].T
        self.data.ctrl[self.act] = np.clip(command, lo, hi)
        self.data.ctrl[self.grip] = self.fingers
        yield self.stage["name"]
        for pair, addr in zip(self.data.contact.geom, self.data.contact.efc_address):
            if addr < 0:
                continue
            g, other = pair
            if g not in self.robot_geoms:
                g, other = other, g
            if g not in self.robot_geoms or other in self.robot_geoms:
                continue
            if g in self.pads and other in self.payloads:
                continue
            self.stage["contact"] = [self.model.body(self.model.geom_bodyid[g]).name,
                                     self.model.geom(other).name]
            raise MotionFailure("BEDSIDE_ARM_COLLISION")

    def _wait(self, seconds):
        for _ in range(math.ceil(seconds / self.dt)):
            yield from self._tick(self.held_q)

    def _move(self, stage, point, axes, duration, q=None):
        self.begin(stage)
        self.stage["target_pinch_world_m"] = point.tolist()
        start = self.data.qpos[self.qaddr].copy()
        if q is None:
            q = self.solve(point, axes, start)
        if q is None:
            raise MotionFailure("BEDSIDE_IK_UNREACHABLE")
        delta = q - start
        steps = math.ceil(max(duration, float(np.max(np.abs(delta)))) / self.dt)
        for i in range(1, steps + 1):
            u = i / steps
            yield from self._tick(start + (3 - 2*u) * u**2 * delta,
                                  6*u*(1-u) / (steps*self.dt) * delta)
        self.held_q = q
        for _ in range(math.ceil(1. / self.dt)):
            yield from self._tick(q)
            err = float(np.linalg.norm(point - self.data.site_xpos[self.site]))
            rot = self.data.site_xmat[self.site].reshape(3, 3)
            angle = float(np.linalg.norm(rotation_error(axes, rot)))
            if err <= POSITION_TOLERANCE and angle <= ANGLE_TOLERANCE:
                self.stage.update(error_m=err, angle_error_rad=angle)
                self.end()
                return
        raise MotionFailure("BEDSIDE_POSE_TIMEOUT")

    def _cloud(self, depth, floor, rotation):
        """Project measured depths into the chosen tray or cabinet frame."""
        axes = self.data.site_xmat[self.site].reshape(3, 3)
        eye = self.data.site_xpos[self.site] + axes @ tv.WRIST_OFFSET
        h, w = depth.shape
        f = .5*h / math.tan(math.radians(tv.FOVY[tv.WRIST])/2)
        K = np.array([[f, 0, (w-1)/2], [0, f, (h-1)/2], [0, 0, 1]])
        points, valid = cargo_vision._cloud(depth, K, axes.T @ rotation, axes.T @ (floor - eye))
        return points, valid, f

    def _inspect(self):
        rgb, depth = capture(self.renderer, self.data, camera(self.bed))
        origin = self.data.site_xpos[self.site]
        axes = self.data.site_xmat[self.site].reshape(3, 3)
        view, marked = tv.localize(rgb, depth, tv.WRIST, pinch=(origin, axes))
        view.update(source=camera(self.bed), stamp_s=float(self.data.time))
        self.result.setdefault("observations", []).append(view)
        if not view["ok"]:
            if self.output is not None:
                save_rgb(self.output / "bedside_tray.png", marked)
            return None
        # Project only observed depth pixels into the measured marker frame.
        rotation = np.array(view["rotation_world"])
        floor = np.array(view["floor_world_m"])
        points, valid, _ = self._cloud(depth, floor, rotation)
        items, _, uncertain = cargo_vision.segments(points, valid)
        view.update(candidates=items, uncertain=uncertain)
        if self.output is not None:
            for item in items:
                x, y, w, h = item["box_px"]
                cv2.rectangle(marked, (x-3, y-3), (x+w+3, y+h+3), (255, 209, 55), 2)
            save_rgb(self.output / "bedside_tray.png", marked)
        if uncertain or len(items) != 1:
            return None
        item = items[0]
        if abs(item["height_m"] - bottles.HEIGHT[self.target]) > .006:
            return None
        offset = [*item["center_xy_m"], GRIP_FRACTION * bottles.HEIGHT[self.target]]
        return floor + rotation @ offset, view["yaw_rad"]

    def _on_slot(self, surface):
        """Check the seal, height and upright silhouette from the retracted wrist."""
        rgb, depth = capture(self.renderer, self.data, camera(self.bed))
        points, valid, focal = self._cloud(depth, surface, np.eye(3))
        x, y, z = np.moveaxis(points, -1, 0)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        items = bottles._caps(hsv, (x, y, z), depth, valid & (x*x + y*y < .055**2), focal)
        self.result["cabinet_view"] = dict(slot_world_m=surface.tolist(), candidates=items,
                                           frame="slot", stamp_s=float(self.data.time))
        if self.output is not None:
            for item in items:
                center = tuple(map(round, item["center_px"]))
                cv2.circle(rgb, center, 44, (255, 209, 55), 2, cv2.LINE_AA)
            save_rgb(self.output / "bedside_cabinet.png", rgb)
        return (len(items) == 1 and items[0]["label"] == self.target
                and math.hypot(*items[0]["center_xy_m"]) <= .018)

    def _unload(self):
        x, y = hospital.GOALS[self.bed]
        axes = tool_orientation(0.)
        self.result.update(start_s=float(self.data.time), grasp_source="wrist_rgbd_aruco_depth")
        park = self.data.site_xpos[self.site].copy()
        park_axes = self.data.site_xmat[self.site].reshape(3, 3).copy()
        park_q = self.held_q.copy()
        for dx, dy in ((-.05, 0.), (-.11, .06), (.02, -.06)):
            eye = np.array([x + dx, y + dy, .84])
            point = eye - axes @ tv.WRIST_OFFSET
            if self.solve(point, axes, self.held_q) is None:
                continue
            yield from self._move("scan_basket", point, axes, 1.75)
            self.begin("locate_bottle")
            yield from self._wait(.20)
            observation = self._inspect()
            self.end()
            if observation is not None:
                break
        else:
            raise MotionFailure("BEDSIDE_CARGO_UNCONFIRMED")
        grasp, yaw = observation
        axes = tool_orientation(yaw)
        self.result.update(grasp_world_m=grasp.tolist(), yaw_rad=yaw)
        yield from self._move("pregrasp", grasp + [0, 0, .13], axes, 1.2)
        yield from self._move("approach", grasp, axes, 1.2)
        self.begin("close")
        self.fingers = GRIP_CLOSED
        yield from self._wait(.65)
        if len(self.grip_sides()) != 2:
            raise MotionFailure("BEDSIDE_TWO_SIDED_CONTACT_MISSING")
        self.result["two_sided_grasp"] = True
        self.end()
        yield from self._move("test_lift", grasp + [0, 0, .06], axes, .80)
        self.begin("verify_lift")
        yield from self._wait(.22)
        lift = float(self.data.site_xpos[self.site, 2] - grasp[2])
        self.stage.update(lift_m=lift, target_pad_contacts=sorted(self.grip_sides()))
        if lift < .04 or len(self.grip_sides()) != 2:
            raise MotionFailure("BEDSIDE_TEST_LIFT_FAILED")
        self.result.update(lift_verified=True, lift_m=lift)
        self.end()
        yield from self._move("raise", np.r_[grasp[:2], .715], axes, 1.25)
        # Pass on the aisle side of the stand, without swinging over the bed.
        yield from self._move("transfer", np.array([x-.12, y-.76, .818]), axes, 2.20)
        surface = slot(self.bed, self.target)
        above = surface + [0, 0, .24]
        point = surface + [0, 0, GRIP_FRACTION * bottles.HEIGHT[self.target] + .008]
        self.result["release_world_m"] = point.tolist()
        # Seed IK on the cabinet side of the pedestal. Solving from the
        # opposite side can put the elbow under the worktop.
        axes = tool_orientation(math.pi)
        above_q = self.solve(above, axes, np.array(HOME))
        if above_q is None:
            raise MotionFailure("BEDSIDE_CABINET_UNREACHABLE")
        yield from self._move("carry", above, axes, 2.65, above_q)
        yield from self._move("lower", point, axes, 1.40)
        self.begin("release")
        if len(self.grip_sides()) != 2:
            raise MotionFailure("BEDSIDE_LOST_BEFORE_RELEASE")
        self.fingers = 0.
        yield from self._wait(.60)
        if self.grip_sides():
            raise MotionFailure("BEDSIDE_RELEASE_FAILED")
        self.result["released"] = True
        self.end()
        yield from self._move("retreat", above, axes, 1.20)
        self.begin("verify_cabinet")
        yield from self._wait(.20)
        if not self._on_slot(surface):
            raise MotionFailure("BEDSIDE_VISUAL_CHECK_FAILED")
        if self.cabinet not in self.contacts() or self.grip_sides():
            raise MotionFailure("BEDSIDE_PLACEMENT_FAILED")
        self.result["on_cabinet"] = True
        self.end()
        yield from self._move("park", park, park_axes, 1.55, park_q)
        self.result["retracted"] = True

    def run(self):
        """Advance once per fleet step, raising MotionFailure on a failed guard."""
        try:
            yield from self._unload()
            self.result["success"] = True
        except MotionFailure as exc:
            self.result["failure_reason"] = str(exc)
            if self.stage and not self.stage["success"]:
                self.stage.update(failure_reason=str(exc), end_s=float(self.data.time))
            raise
        finally:
            self.result["end_s"] = float(self.data.time)
