"""Independent measurements for the two-module workcell acceptance run."""

import math

import numpy as np

import station


def box_state(model, data, color):
    geom = data.geom(f"box_{color}_geom")
    rotation = geom.xmat.reshape(3, 3)
    axis = rotation[:, 1]  # Local Y is the narrow dimension of the rectangular box.
    return {"center_m": geom.xpos.tolist(),
            "closing_yaw_rad": math.atan2(axis[1], axis[0])}


def vision_error(prediction, truth):
    delta = np.asarray(prediction["grasp_world_m"])[:2] - truth["center_m"][:2]
    yaw_diff = prediction["close_yaw_world_rad"] - truth["closing_yaw_rad"]
    angle = abs((yaw_diff + math.pi / 2) % math.pi - math.pi / 2)
    return {"xy_error_mm": float(np.linalg.norm(delta) * 1000),
            "closing_axis_error_deg": math.degrees(angle)}


class PickPlaceEvaluation:
    """Observe geometry and contact after each step. No feedback to the arm."""

    def __init__(self, model, data, color):
        self.geom_id = model.geom(f"box_{color}_geom").id
        self.floor_id = model.geom("basket_floor").id
        names = {model.geom(i).name: i for i in range(model.ngeom)}
        self.pads = [
            {i for name, i in names.items()
             if name.endswith((f"{side}_pad1", f"{side}_pad2"))}
            for side in ("left", "right")]
        if any(len(ids) != 2 for ids in self.pads):
            raise ValueError("工位缺少用于双侧接触检测的指垫碰撞体")
        self.initial_z = float(data.geom_xpos[self.geom_id, 2])
        self.max_held_rise = 0.0
        self.bilateral_seen = False
        self.in_basket_since = None
        self.settled_s = 0.0
        self.final_inside = False
        self.final_on_floor = False
        self.joint = int(model.body_jntadr[model.geom_bodyid[self.geom_id]])

    def observe(self, model, data):
        pairs = data.contact.geom
        touched = set(pairs[pairs[:, 0] == self.geom_id, 1])
        touched.update(pairs[pairs[:, 1] == self.geom_id, 0])
        held = all(touched.intersection(ids) for ids in self.pads)
        center = data.geom_xpos[self.geom_id]
        if held:
            self.bilateral_seen = True
            self.max_held_rise = max(self.max_held_rise, float(center[2]) - self.initial_z)

        # Exact world-axis extent of the rotated box, including all eight corners.
        half = abs(data.geom_xmat[self.geom_id].reshape(3, 3)) @ model.geom_size[self.geom_id]
        xy_extent = np.abs(center[:2] - station.BASKET_XY) + half[:2]
        self.final_inside = bool(np.all(xy_extent <= station.BASKET_HALF_INNER)
                                 and center[2] - half[2] >= station.BASKET_FLOOR_Z - .002
                                 and center[2] + half[2] <= station.BASKET_RIM_Z + .002)
        self.final_on_floor = self.floor_id in touched
        vel = data.joint(self.joint).qvel
        still = np.linalg.norm(vel[:3]) < .02 and np.linalg.norm(vel[3:]) < .12
        clear_of_pads = all(not touched.intersection(ids) for ids in self.pads)
        if self.final_inside and self.final_on_floor and still and clear_of_pads:
            if self.in_basket_since is None:
                self.in_basket_since = float(data.time)
            self.settled_s = float(data.time) - self.in_basket_since
        else:
            self.in_basket_since = None
            self.settled_s = 0.0

    def result(self):
        return {"source": "simulator_geometry_and_contacts_for_evaluation_only",
                "both_pads_touched_target": self.bilateral_seen,
                "max_rise_while_both_pads_touch_m": self.max_held_rise,
                "required_held_rise_m": .03,
                "all_corners_inside_basket": self.final_inside,
                "touching_basket_floor": self.final_on_floor,
                "released_and_settled_s": self.settled_s,
                "required_settled_s": .4,
                "passed": self.max_held_rise >= .03 and self.settled_s >= .4}
