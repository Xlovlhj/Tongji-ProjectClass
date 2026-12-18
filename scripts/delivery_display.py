"""Live / recorded MuJoCo ward views and metric route overlays (RGB)."""

import math

import cv2
import mujoco
import numpy as np

from handoff_display import HandoffDisplay
from hospital import GOALS
from delivery_evaluation import BED_RADIUS


PLAN_COLOR = (251, 211, 85)
TRACK_COLOR = (82, 239, 207)


def route_image(top, model, data, bed, path, trace):
    """Project world XY onto the ground plane of the down-facing ward camera."""
    frame = top.copy()
    height, width = frame.shape[:2]
    camera = model.camera("ward_top").id
    cx, cy, z = data.cam_xpos[camera]
    scale = height / (2 * z * math.tan(math.radians(model.cam_fovy[camera]) / 2))

    def point(xy):
        return round(width / 2 + (xy[0] - cx)*scale), round(height / 2 - (xy[1] - cy)*scale)

    def label(text, x, y, color, size=.48):
        for stroke, ink in [(3, (13, 29, 35)), (1, color)]:
            cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, ink, stroke, cv2.LINE_AA)

    for name, goal in GOALS.items():
        x, y = point(goal)
        ink = (241, 245, 250) if name != bed else PLAN_COLOR
        cv2.circle(frame, (x, y), round(scale * BED_RADIUS), ink, 2, cv2.LINE_AA)
        label(name, x + 32, y - 47, ink)
    if path:
        points = np.array([point(p) for p in path], np.int32)
        cv2.polylines(frame, [points], False, PLAN_COLOR, 5, cv2.LINE_AA)
        for p in points:
            cv2.circle(frame, p, 4, PLAN_COLOR, -1, cv2.LINE_AA)
    if trace:
        points = np.array([point(p) for p in trace], np.int32)
        cv2.polylines(frame, [points], False, TRACK_COLOR, 2, cv2.LINE_AA)
        cv2.circle(frame, points[-1], 5, (255, 255, 255), -1, cv2.LINE_AA)
    label("WARD   /   " + bed, 15, 30, (245, 248, 249), .55)
    label("PLANNED", 410, 30, PLAN_COLOR)
    label("MEASURED", 523, 30, TRACK_COLOR)
    return frame


class DeliveryDisplay(HandoffDisplay):
    title = "UR5e  /  Go1"
    video_name = "delivery.mp4"
    departure = None
    camera = "overview"

    def depart(self, path, trace):
        self.path, self.trace = path, trace
        self.departure = float(self.data.time)
        self.map_frame = self.render("ward_top")
        self.camera = "ward_top"
        self.next_basket = self.departure
        self.switch_camera()

    def switch_camera(self):
        if self.viewer is not None:
            with self.viewer.lock():
                self.viewer.cam.fixedcamid = self.model.camera(self.camera).id

    def update(self, state, action, evidence, *, final=False):
        if self.departure is not None:
            if self.camera == "ward_top" and self.data.time - self.departure > 2:
                self.camera = "follow"
                self.switch_camera()
            x, y = self.data.body("go1_trunk").xpos[:2]
            if self.camera in ("follow", "aisle"):
                view = "aisle" if 5.89 < x < 6.55 and -1.37 < y < .95 else "follow"
                if view != self.camera:
                    self.camera = view
                    self.switch_camera()
            if self.camera == "follow" and x > 10.48:
                self.camera = "bed_01_view" if y > 0 else "bed_02_view"
                self.switch_camera()
            if (self.viewer or self.video) and (final or self.data.time >= self.next_basket):
                self.basket_frame = self.render("basket_camera")
                self.next_basket = float(self.data.time) + .12
        super().update(state, action, evidence, final=final)

    def map(self, current=None):
        return route_image(self.map_frame if current is None else current, self.model, self.data,
                           self.args.bed, self.path, self.trace)

    def main_frame(self):
        if self.camera == "ward_top":
            if self.laser_frame is not None:
                frame = np.zeros((480, 640, 3), np.uint8)
                frame[27:453] = cv2.resize(self.laser_frame, (640, 426), interpolation=cv2.INTER_AREA)
                return frame
            return self.map(self.render("ward_top"))
        frame = self.render(self.camera)
        if self.laser_frame is not None and self.camera == "follow":
            frame[8:200, 8:296] = cv2.resize(self.laser_frame, (288, 192), interpolation=cv2.INTER_AREA)
            cv2.rectangle(frame, (7, 7), (296, 200), (234, 237, 240), 1)
        elif self.camera == "follow":
            tile = cv2.resize(self.map()[46:437], (234, 143), interpolation=cv2.INTER_AREA)
            frame[8:151, 8:242] = tile
            cv2.rectangle(frame, (7, 7), (242, 151), (234, 237, 240), 1)
        return frame
