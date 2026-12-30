"""A* on the known ward layout, with exclusive, bidirectional aisle reservations."""
import math

import cv2
import numpy as np

import hospital
import scan_planner
from hospital_nav import FRONT_M, REAR_M, HALF_WIDTH_M
from slam_navigation import SHAPE, cells


# The pharmacy approach is reversible. No turning next to the UR base.
HOMES = {"A": (1.24, 1.10, -math.pi/2), "B": (1.24, -1.10, math.pi/2)}
TURN = (1.24, .02)
EXIT = (2.64, .02)
HOLD = (3., 1.30)


def forecast_gap(first, second, horizon=.6):
    """Conservative separating-axis gap for the two loaded body envelopes.

    Each sample is (x, y, heading, world_vx, world_vy, yaw_rate). Project a
    short constant-velocity motion, rechecking orientation at each sample.
    This supplements the exclusive lane permit, it cannot grant one.
    """
    half = (FRONT_M + REAR_M) / 2
    offset = (FRONT_M - REAR_M) / 2

    def box(state, dt):
        x, y, yaw, vx, vy, omega = state
        angle = yaw + dt*omega
        c, s = math.cos(angle), math.sin(angle)
        return x + dt*vx + offset*c, y + dt*vy + offset*s, c, s

    gap = math.inf
    for i in range(7):
        t = horizon*i/6
        x, y, c, s = box(first, t)
        u, v, a, b = box(second, t)
        dx, dy = u-x, v-y
        cos_diff, sin_diff = abs(c*a+s*b), abs(c*b-s*a)
        along = half*(1+cos_diff) + HALF_WIDTH_M*sin_diff
        across = HALF_WIDTH_M*(1+cos_diff) + half*sin_diff
        gap = min(gap, max(abs(dx*c+dy*s)-along, abs(dx*a+dy*b)-along,
                           abs(dy*c-dx*s)-across, abs(dy*a-dx*b)-across))
    return gap


def routes(seed=101):
    """Keep the room doors and the last straight docking leg in the reservation."""
    objects = hospital.layout(seed)
    for bed, (x, y) in hospital.GOALS.items():
        objects[bed + "_drop"] = (x+.66, y-1.04, x+1.14, y-.54)
        objects[bed + "_arm"] = (x+.315, y-.645, x+.465, y-.495)
    grid = np.zeros(SHAPE, np.int8)
    for left, bottom, right, top in objects.values():
        cv2.rectangle(grid, tuple(cells((left, bottom))), tuple(cells((right, top))), 1, -1)
    result = {}
    for bed, (x, y) in hospital.GOALS.items():
        path = scan_planner.plan(grid, HOLD, (10.95, y))
        # Avoid almost coincident targets left by the grid-to-world conversion.
        if len(path) > 2 and math.dist(path[-1], path[-2]) < .15:
            if scan_planner.is_clear(grid, [path[-3], path[-1]]):
                del path[-2]
        if not scan_planner.is_clear(grid, [EXIT, *path]):
            raise ValueError("候停点或病房进出路径被阻挡")
        result[bed] = [*path, (x, y)]
    return objects, result


class Traffic:
    """Acquire the next safe stopping place before giving up the current one.

    Departures wait at the west hold point, returns wait inside their own
    bedroom. A return can never meet an outbound robot in the pharmacy door.
    """
    def __init__(self):
        self.apron = None
        self.lane = None
        self.rooms = {}

    def dock(self, dog, bed):
        if self.apron or bed in self.rooms:
            return False
        self.apron = self.rooms[bed] = dog
        return True

    def outbound(self, dog):
        if self.apron != dog or self.lane:
            return False
        self.apron, self.lane = None, dog
        return True

    def leave_lane(self, dog):
        if self.lane != dog:
            raise RuntimeError("通行许可与实际出弯的机器狗不匹配")
        self.lane = None

    def return_trip(self, dog, bed):
        if self.rooms.get(bed) != dog or self.lane or self.apron:
            return False
        self.apron = self.lane = dog
        return True

    def parked(self, dog, bed):
        if self.rooms.get(bed) != dog or self.apron != dog or self.lane == dog:
            raise RuntimeError("返航登记与机器人状态不匹配")
        self.apron = None
        del self.rooms[bed]
