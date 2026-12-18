"""Independent, read-only MuJoCo measurements from dispatch to the bedside."""

from copy import deepcopy
import math

import numpy as np

from station import BASKET_FLOOR_Z, BASKET_HALF_INNER, BASKET_RIM_Z, COLORS


BED_RADIUS = .22
HOLD_S = .75
MAX_SPEED = .04
MAX_ANGULAR_SPEED = .10
MAX_TILT = math.radians(10)
MAX_BOTTLE_TILT = math.radians(30)
CORNER_TOLERANCE = .002
RIM_HEIGHT = BASKET_RIM_Z - BASKET_FLOOR_Z


class DeliveryAudit:
    """Sample every physics tick. Success and the first failure are terminal."""

    carrier_name = "carrier"
    joint_name = "carrier_free"

    def __init__(self, model, target, bed, goals):
        if target not in COLORS or bed not in goals:
            raise ValueError("验收目标药品或床位无效")
        self.target, self.bed = target, bed
        self.goals = {name: tuple(map(float, xy)) for name, xy in goals.items()}
        if any(len(xy) != 2 or not all(map(math.isfinite, xy)) for xy in self.goals.values()):
            raise ValueError("床位停靠点必须为有限的平面坐标")
        self.model = model
        self.carrier = model.body(self.carrier_name).id
        self.basket = model.body("basket").id
        self.boxes = {c: model.geom(f"box_{c}_geom").id for c in COLORS}
        self.cargo = self.boxes[target]
        self.cargo_geoms = {self.cargo}
        self.bottom = model.geom("basket_floor").id
        self.ground = model.geom("floor").id
        self.tray = set(np.flatnonzero(model.geom_bodyid == self.basket))
        roots = model.body_rootid[model.geom_bodyid]
        self.vehicle = set(np.flatnonzero(roots == self.carrier))
        self.toes = {g for g in self.vehicle if model.geom(g).name.startswith("toe")}
        self.shin_to_toe = {
            g: model.geom("toe" + model.geom(g).name.removeprefix("lower_leg")).id
            for g in self.vehicle if model.geom(g).name.startswith("lower_leg")
        }

        self.failure = self.first_failure = None
        self.passed = self.collision = self.cargo_lost = False
        self.actual_bed = self.holding_at = self.hold_start = None
        self.first_time = self.last_time = self.start_center = None
        self.count = self.wall_contact_ticks = self.airborne_ticks = 0
        self.hold_s = self.max_tilt = self.max_shift = self.peak_speed = 0.
        self.min_margin = None
        self.last = {}

    def _contacts(self, data):
        """Only active contacts involving the carrier or the selected carton matter."""
        bottom = wall = ground = False
        collision = None
        for index, (pair, address) in enumerate(zip(data.contact.geom, data.contact.efc_address)):
            if address < 0:
                continue
            a, b = pair
            if a in self.cargo_geoms or b in self.cargo_geoms:
                other = b if a in self.cargo_geoms else a
                if other in self.tray:
                    bottom |= other == self.bottom
                    wall |= other != self.bottom
                    continue
                if other == self.ground:
                    ground = True
                    continue
            elif a in self.vehicle or b in self.vehicle:
                if b in self.vehicle:
                    a, b = b, a
                if a in self.toes and b == self.ground:
                    continue
                # The rounded end of each shin shares its centre with a larger toe
                # sphere. Compression can create a second contact directly under
                # that toe. Never exempt a contact elsewhere on the shin.
                if a in self.shin_to_toe and b == self.ground:
                    toe = self.shin_to_toe[a]
                    center, point = data.geom_xpos[toe], data.contact[index].pos
                    if (math.dist(center[:2], point[:2]) <= 1e-7
                            and math.dist(center, point) <= self.model.geom_size[toe, 0]):
                        continue
            else:
                continue
            if collision is None:
                collision = [self.model.geom(i).name or f"geom_{i}" for i in (a, b)]
        return bool(bottom), bool(wall), ground, collision

    def _cargo(self, data):
        basis = data.xmat[self.basket].reshape(3, 3)
        origin = data.xpos[self.basket]
        center = (data.geom_xpos[self.cargo] - origin) @ basis
        # Project all eight corners onto each basket axis using the exact
        # support function of an oriented box. Negative margin means outside.
        relative = basis.T @ data.geom_xmat[self.cargo].reshape(3, 3)
        half = abs(relative) @ self.model.geom_size[self.cargo]
        margin = min(BASKET_HALF_INNER[0] - abs(center[0]) - half[0],
                     BASKET_HALF_INNER[1] - abs(center[1]) - half[1],
                     center[2] - half[2], RIM_HEIGHT - center[2] - half[2])
        extras = []
        for color, geom in self.boxes.items():
            if geom == self.cargo:
                continue
            x, y, z = (data.geom_xpos[geom] - origin) @ basis
            if (abs(x) <= BASKET_HALF_INNER[0] and abs(y) <= BASKET_HALF_INNER[1]
                    and 0 <= z <= RIM_HEIGHT):
                extras.append(color)
        return center.tolist(), float(margin), extras, {}

    def _fail(self, reason, now, **detail):
        self.failure = reason
        self.first_failure = {"reason": reason, "sim_s": now, **self.last, **detail}

    def observe_loading(self, data):
        """From the first physical touchdown, also cover withdrawal and RGB-D checks."""
        if self.last_time == data.time:
            return
        if self.count or self._contacts(data)[0]:
            self.update(data)

    def update(self, data):
        if self.failure or self.passed:
            return
        now = float(data.time)
        if (not math.isfinite(now) or not np.isfinite(data.qpos).all()
                or not np.isfinite(data.qvel).all()):
            self._fail("INVALID_STATE", now if math.isfinite(now) else None)
            return
        if self.last_time is not None and not 0 <= now - self.last_time <= self.model.opt.timestep + 1e-9:
            self._fail("AUDIT_GAP", now, previous_sim_s=self.last_time)
            return
        first = self.count == 0
        if first:
            self.first_time = now
        self.last_time = now
        self.count += 1

        bottom, wall, ground, pair = self._contacts(data)
        center, margin, extras, details = self._cargo(data)
        if first:
            self.start_center = center
        self.min_margin = margin if first else min(self.min_margin, margin)
        self.max_shift = max(self.max_shift, math.dist(self.start_center, center))
        self.wall_contact_ticks += wall
        self.airborne_ticks += not bottom
        position = data.xpos[self.carrier].tolist()
        tilt = math.acos(max(-1., min(1., float(data.xmat[self.carrier, 8]))))
        velocity = data.joint(self.joint_name).qvel
        speed, angular = math.hypot(*velocity[:3]), math.hypot(*velocity[3:])
        self.max_tilt = max(self.max_tilt, tilt)
        self.peak_speed = max(self.peak_speed, speed)
        distances = {name: math.dist(position[:2], xy) for name, xy in self.goals.items()}
        nearest = min(distances, key=distances.get)
        zone = nearest if distances[nearest] <= BED_RADIUS else None
        self.last = {
            "carrier_world_xyz_m": position, "linear_speed_m_s": speed,
            "angular_speed_rad_s": angular, "tilt_rad": tilt, "zone": zone,
            "distance_to_goal_m": distances[self.bed], "cargo_center_basket_m": center,
            "corner_margin_m": margin, "extra_boxes": extras, "on_basket_floor": bottom,
            "touching_basket_wall": wall, "touching_ground": ground,
            **details,
        }
        tipped = details.get("bottle_tilt_rad", 0.) > MAX_BOTTLE_TILT
        outside = margin < -CORNER_TOLERANCE or ground or tipped
        if extras or (first and (outside or not bottom)):
            self._fail("WRONG_CARGO", now)
            return
        self.cargo_lost = outside
        self.collision = pair is not None
        if outside or pair:
            self._fail("CARGO_LOST" if outside else "COLLISION", now, contact_pair=pair)
            return

        stable = (zone is not None and speed <= MAX_SPEED and angular <= MAX_ANGULAR_SPEED
                  and tilt <= MAX_TILT and bottom)
        if not stable:
            self.holding_at = self.hold_start = None
            self.hold_s = 0.
            return
        if zone != self.holding_at:
            self.holding_at, self.hold_start = zone, now
        self.hold_s = now - self.hold_start
        if self.hold_s + 1e-9 >= HOLD_S:
            self.actual_bed = zone
            if zone != self.bed:
                self._fail("WRONG_BED", now, actual_bed=zone)
            else:
                self.passed = True

    def report(self):
        return deepcopy({
            "source": "simulator_geometry_and_contacts_for_evaluation_only",
            "target": self.target, "bed": self.bed, "passed": self.passed,
            "failure": self.failure, "first_failure": self.first_failure,
            "collision": self.collision, "cargo_lost": self.cargo_lost,
            "actual_bed": self.actual_bed, "hold_s": self.hold_s,
            "start_sim_s": self.first_time, "last_sim_s": self.last_time,
            "sample_count": self.count, "max_tilt_rad": self.max_tilt,
            "max_linear_speed_m_s": self.peak_speed, "max_cargo_shift_m": self.max_shift,
            "min_corner_margin_m": self.min_margin, "basket_wall_ticks": self.wall_contact_ticks,
            "off_basket_floor_ticks": self.airborne_ticks, **self.last,
            "limits": {"bed_radius_m": BED_RADIUS, "hold_s": HOLD_S,
                       "linear_speed_m_s": MAX_SPEED, "angular_speed_rad_s": MAX_ANGULAR_SPEED,
                       "tilt_rad": MAX_TILT, "corner_tolerance_m": CORNER_TOLERANCE},
        })


class BottleAudit(DeliveryAudit):
    """Separate physical scoring. Never used to generate a grasp or deposit pose."""

    carrier_name = "go1_trunk"
    joint_name = "go1_free"

    def __init__(self, model, target, bed, goals):
        import go1
        from dispensary import INNER, RIM
        super().__init__(model, target, bed, goals)
        self.toes = go1.foot_ids(model)
        self.cargo_geoms.add(model.geom(f"box_{target}_cap").id)
        self.body_id = model.body("box_"+target).id
        self.inner = INNER
        self.rim = RIM
        self.peak_bottle_tilt = 0.

    def _cargo(self, data):
        axes, origin = data.xmat[self.basket].reshape(3, 3), data.xpos[self.basket]
        foot = (data.xpos[self.body_id] - origin) @ axes
        axis = data.xmat[self.body_id].reshape(3, 3)[:, 2] @ axes
        self.bottle_tilt = math.acos(max(-1., min(1., float(axis[2]))))
        self.peak_bottle_tilt = max(self.peak_bottle_tilt, self.bottle_tilt)
        self.seat_offset = math.hypot(*foot[:2])
        # A tall neck can extend above the rim. Test the cylindrical hulls
        # horizontally and the base vertically, including all tilt directions.
        margin = min(.034 - self.seat_offset, .012 - foot[2])
        radial = np.sqrt(np.maximum(0., 1. - axis**2))
        for geom in self.cargo_geoms:
            x, y, z = (data.geom_xpos[geom] - origin) @ axes
            radius, h = self.model.geom_size[geom, :2]
            rx, ry, rz = abs(axis)*h + radial*radius
            margin = min(margin, z-rz, self.inner[0]-abs(x)-rx, self.inner[1]-abs(y)-ry)
        center = (data.geom_xpos[self.cargo]-origin) @ axes
        extras = []
        for color, geom in self.boxes.items():
            if geom != self.cargo:
                x, y, z = (data.geom_xpos[geom]-origin) @ axes
                if abs(x) <= self.inner[0] and abs(y) <= self.inner[1] and 0 <= z <= self.rim:
                    extras.append(color)
        metrics = dict(bottle_tilt_rad=self.bottle_tilt, max_bottle_tilt_rad=self.peak_bottle_tilt,
                       seat_offset_m=self.seat_offset, containment_margin_m=float(margin))
        return center.tolist(), float(margin), extras, metrics

    def report(self):
        report = super().report()
        report["limits"].update(bottle_tilt_rad=MAX_BOTTLE_TILT, seat_radius_m=.034, seat_height_m=.012)
        return report


def tray_error(data, view):
    """Record current pose errors separately after each camera decision."""
    if not view["ok"]:
        return None
    body = data.body("basket")
    rotation = body.xmat.reshape(3, 3)
    delta = np.asarray(view["floor_world_m"]) - body.xpos
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    return dict(xy_error_mm=1000*math.hypot(*delta[:2]), height_error_mm=1000*abs(float(delta[2])),
                yaw_error_deg=abs(math.degrees(math.remainder(yaw-view["yaw_rad"], math.tau))),
                stamp_s=view["stamp_s"])
