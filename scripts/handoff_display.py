"""Live and recorded views of one MuJoCo handoff."""

import time

import cv2
import mujoco
import numpy as np


class HandoffDisplay:
    video_name = "handoff.mp4"
    title = "UR5e  /  Go1"
    inset_title = "BASKET CAMERA"
    laser_frame = None

    def __init__(self, stack, model, data, output, args):
        from camera_models import CameraModels

        self.stack = stack
        self.model, self.data, self.args = model, data, args
        self.camera_models = CameraModels(model)
        self.renderer = stack.enter_context(mujoco.Renderer(model, height=480, width=640))
        self.start_sim, self.start_wall = float(data.time), time.monotonic()
        self.viewer = self.video = self.basket_frame = None
        self.showing_mount = False
        self.next_video = self.next_view = self.start_sim
        if args.video:
            self.video = cv2.VideoWriter(str(output / self.video_name),
                                         cv2.VideoWriter_fourcc(*"mp4v"), 15, (864, 480))
            if not self.video.isOpened():
                raise OSError("无法创建交接录像")
            stack.callback(self.video.release)
        if args.view:
            from mujoco.viewer import launch_passive

            self.viewer = stack.enter_context(launch_passive(model, data, show_left_ui=False, show_right_ui=False))
            with self.viewer.lock():
                self.viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                self.viewer.cam.fixedcamid = model.camera("overview").id

    def render(self, camera):
        self.renderer.update_scene(self.data, camera=camera)
        # Sensor capture uses visual_loading.capture and never this display overlay.
        self.camera_models.append(self.renderer.scene, self.data, exclude=camera, labels=False)
        return self.renderer.render()

    def update(self, state, action, evidence, *, final=False):
        now = float(self.data.time)
        if self.video is not None and (final or now >= self.next_video):
            self.next_video += 1 / 15
            frame = self.canvas(state, action, evidence)
            if final:
                for _ in range(15):
                    self.video.write(frame)
            else:
                self.video.write(frame)
        if self.viewer is not None and (final or now >= self.next_view):
            if not self.viewer.is_running():
                raise InterruptedError("交接演示窗口已关闭")
            self.next_view += 1 / 30
            close_up = action == "raise"
            if close_up != self.showing_mount:
                with self.viewer.lock():
                    name = "mount_detail" if close_up else "overview"
                    self.viewer.cam.fixedcamid = self.model.camera(name).id
                self.showing_mount = close_up
            self.viewer.set_texts((None, None, f"{state}  |  {action}\n{self.inset_title}",
                                   f"{getattr(self.args, 'medicine', self.args.target).upper()}  /  {self.args.bed}\n{evidence}"))
            if self.basket_frame is not None:
                if action == "carry" and self.inset_title == "WRIST CAMERA":
                    width = min(640, self.viewer.viewport.width // 2, self.viewer.viewport.height)
                else:
                    width = min(240, self.viewer.viewport.width // 3)
                height = width * 3 // 4
                if height > 0 and self.viewer.viewport.height >= height:
                    image = cv2.resize(self.basket_frame, (width, height), interpolation=cv2.INTER_AREA)
                    rect = mujoco.MjrRect(self.viewer.viewport.width - width, 0, width, height)
                    images = [(rect, image)]
                    if self.laser_frame is not None:
                        w = min(self.viewer.viewport.width-width, 540, self.viewer.viewport.height)
                        h = 2*w//3
                        if h > 0:
                            images.append((mujoco.MjrRect(0, 0, w, h), cv2.resize(
                                self.laser_frame, (w, h), interpolation=cv2.INTER_AREA)))
                    self.viewer.set_images(images)
            with self.viewer.lock():
                self.viewer.user_scn.ngeom = 0
                active = (self.model.camera(self.viewer.cam.fixedcamid).name
                          if self.viewer.cam.type == mujoco.mjtCamera.mjCAMERA_FIXED else None)
                self.camera_models.append(self.viewer.user_scn, self.data, exclude=active)
            self.viewer.sync()
            if final:
                until = time.monotonic() + 1.2
                while self.viewer.is_running() and time.monotonic() < until:
                    time.sleep(.05)
            else:
                remaining = self.start_wall + now - self.start_sim - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)

    def canvas(self, state, action, evidence):
        main = self.render("mount_detail") if action == "raise" else self.main_frame()
        inset, label = self.basket_frame, self.inset_title
        # Present the actual image used by the controller at capture resolution.
        # Keep the moving arm visible alongside it during this short measurement.
        if action == "carry" and inset is not None and label == "WRIST CAMERA":
            main, inset, label = inset, main, "ARM  /  LIVE"
        full = cv2.cvtColor(main, cv2.COLOR_RGB2BGR)
        side = np.full((480, 224, 3), (40, 34, 32), dtype=np.uint8)
        def line(text, y, color=(241, 242, 239), scale=.48):
            width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
            scale *= min(1., 206 / max(1, width))
            cv2.putText(side, text, (9, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        line(self.title, 30)
        line(getattr(self.args, 'medicine', self.args.target).upper() + "    " + self.args.bed, 61)
        line(label, 111, (200, 201, 200), .42)
        if inset is not None:
            inset = cv2.resize(inset, (224, 168), interpolation=cv2.INTER_AREA)
            side[125:293] = cv2.cvtColor(inset, cv2.COLOR_RGB2BGR)
        line(state, 338, (116, 236, 152) if state in ("RELEASED", "DELIVERED") else (117, 197, 250), .62)
        line(action, 365)
        for i, chunk in enumerate([evidence[i:i + 25] for i in range(0, min(len(evidence), 75), 25)]):
            line(chunk, 393 + 19 * i, scale=.40)
        line(f"t = {self.data.time:.2f} s", 466, (187, 189, 189), .43)
        return np.hstack([full, side])

    def main_frame(self):
        return self.render("overview")
