"""Run through project_env.py so the interpreter and caches reside on the project disk."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
SCENE = ROOT / "scene/environment_check.xml"
MODEL_FILES = {
    "UR5e": "robots/universal_robots_ur5e/ur5e.xml",
    "2F-85": "robots/robotiq_2f85/2f85.xml",
}
WIDTH, HEIGHT = 480, 360


def current_gl_info():
    from OpenGL import GL

    info = {}
    for field in ("GL_VENDOR", "GL_RENDERER", "GL_VERSION"):
        value = GL.glGetString(getattr(GL, field))
        if not value:
            raise RuntimeError(f"Active rendering context did not report {field}")
        info[field] = value.decode("utf-8", errors="replace")
    return info


def save_image(path, image):
    import cv2

    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not save image at {path}")


def detect_red_box(rgb, output, pose):
    import cv2
    import numpy as np

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    save_image(output / f"{pose}.png", bgr)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (0, 100, 60), (10, 255, 255))
    mask |= cv2.inRange(hsv, (170, 100, 60), (179, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError(f"No red object detected in {pose}.png")
    contour = max(contours, key=cv2.contourArea)
    x, y, width, height = cv2.boundingRect(contour)
    if cv2.contourArea(contour) < 80:
        raise ValueError(f"Red region too small in {pose}.png")
    moments = cv2.moments(contour)
    center = np.array([moments["m10"], moments["m01"]]) / moments["m00"]
    cv2.rectangle(bgr, (x - 2, y - 2), (x + width + 1, y + height + 1), (0, 220, 255), 2)
    cv2.drawMarker(bgr, tuple(np.rint(center).astype(int)), (255, 255, 255), cv2.MARKER_CROSS, 13, 1)
    save_image(output / f"{pose}_detected.png", bgr)
    return {"center_px": center.round(2).tolist(), "bbox_xywh": [x, y, width, height]}


def drop_box(mj, model, x):
    data = mj.MjData(model)
    joint = data.joint("box_joint")
    joint.qpos[0] = x
    initial_height = float(joint.qpos[2])
    mj.mj_step(model, data, nstep=250)
    mj.mj_forward(model, data)
    final_height = float(joint.qpos[2])
    if data.time <= 0 or initial_height - final_height < 0.1 or abs(final_height - 0.35) > 0.01:
        raise ValueError(f"Unexpected falling box height {initial_height:g} -> {final_height:g} m")
    return data, {"start_z_m": initial_height, "end_z_m": final_height, "elapsed_s": float(data.time)}


def check_robot(mj, filename):
    import numpy as np

    model = mj.MjModel.from_xml_path(str(ROOT / filename))
    idle, driven = mj.MjData(model), mj.MjData(model)
    if model.nkey:
        mj.mj_resetDataKeyframe(model, idle, 0)
        mj.mj_resetDataKeyframe(model, driven, 0)
    low, high = model.actuator_ctrlrange[0]
    baseline = float(idle.ctrl[0])
    delta = 0.15 * (high - low)
    driven.ctrl[0] = baseline + delta if baseline < (low + high) / 2 else baseline - delta
    mj.mj_step(model, idle, nstep=200)
    mj.mj_step(model, driven, nstep=200)
    joint_ids = np.flatnonzero(np.isin(model.jnt_type, [mj.mjtJoint.mjJNT_HINGE, mj.mjtJoint.mjJNT_SLIDE]))
    addresses = model.jnt_qposadr[joint_ids]
    differences = np.abs(driven.qpos[addresses] - idle.qpos[addresses])
    if not np.isfinite(differences).all() or np.max(differences) < 1e-4:
        raise ValueError(f"No measurable joint response in {filename}")
    joint_id = int(joint_ids[np.argmax(differences)])
    unit = "rad" if model.jnt_type[joint_id] == mj.mjtJoint.mjJNT_HINGE else "m"
    return {"xml": filename, "actuator": model.actuator(0).name,
            "joints": model.njnt, "actuators": model.nu, "observed_joint": model.joint(joint_id).name,
            "controlled_minus_idle_abs": float(np.max(differences)), "unit": unit}


def check_window(mj, model, data, output):
    import glfw
    import numpy as np

    if not glfw.init():
        raise RuntimeError(f"GLFW initialization failed: {glfw.get_error()}")
    try:
        window = glfw.create_window(WIDTH, HEIGHT, "D group - pharmacy camera check", None, None)
        if not window:
            raise RuntimeError(f"GLFW window creation failed: {glfw.get_error()}")
        glfw.make_context_current(window)
        scene = mj.MjvScene(model, maxgeom=128)
        camera = mj.MjvCamera()
        camera.type = mj.mjtCamera.mjCAMERA_FIXED
        camera.fixedcamid = model.camera("pharmacy_camera").id
        context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_100)
        try:
            mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_WINDOW, context)
            mj.mjv_updateScene(model, data, mj.MjvOption(), None, camera, mj.mjtCatBit.mjCAT_ALL, scene)
            end = time.monotonic() + 1.2
            frames = 0
            while time.monotonic() < end and not glfw.window_should_close(window):
                width, height = glfw.get_framebuffer_size(window)
                if width > 0 and height > 0:
                    viewport = mj.MjrRect(0, 0, width, height)
                    mj.mjr_render(viewport, scene, context)
                    if frames == 0:
                        pixels = np.empty((height, width, 3), dtype=np.uint8)
                        mj.mjr_readPixels(pixels, None, viewport, context)
                        detection = detect_red_box(np.flipud(pixels), output, "desktop")
                    glfw.swap_buffers(window)
                    frames += 1
                glfw.poll_events()
                time.sleep(0.02)
            if not frames or not glfw.get_window_attrib(window, glfw.VISIBLE):
                raise RuntimeError("No frame presented in a visible GLFW window")
            return {"visible": True, "frames_presented": frames, "detection": detection,
                    "opengl": current_gl_info()}
        finally:
            context.free()
    finally:
        glfw.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", action="store_true", help="Also load and actuate the UR5e and gripper.")
    parser.add_argument("--window", action="store_true", help="Present a timed desktop window.")
    parser.add_argument("--output", type=Path, help="New output directory on the project disk.")
    args = parser.parse_args()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = (ROOT / (args.output or Path("experiments/environment_check") / timestamp)).resolve()
    if not output.is_relative_to(ROOT):
        parser.error("Output must be inside the project")
    output.mkdir(parents=True, exist_ok=False)
    result = {"output": str(output.relative_to(ROOT)), "started_utc": timestamp,
              "scene": str(SCENE.relative_to(ROOT)), "python": sys.version.split()[0], "stage": "imports"}
    try:
        import mujoco as mj

        result["packages"] = {name: version(name) for name in ("mujoco", "numpy", "opencv-python-headless")}
        result["stage"] = "physics"
        model = mj.MjModel.from_xml_path(str(SCENE))
        left, result["drop"] = drop_box(mj, model, -0.17)
        right, _ = drop_box(mj, model, 0.17)
        if args.models:
            result["stage"] = "robot_models"
            result["models"] = {}
            for name, path in MODEL_FILES.items():
                result["models"][name] = check_robot(mj, path)
        result["stage"] = "camera"
        result["mujoco_gl"] = os.environ.get("MUJOCO_GL", "default")
        result["camera"] = {"name": "pharmacy_camera", "width": WIDTH, "height": HEIGHT}
        with mj.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
            for pose, data in (("left", left), ("right", right)):
                renderer.update_scene(data, camera="pharmacy_camera")
                result["camera"][pose] = detect_red_box(renderer.render(), output, pose)
            result["camera"]["opengl"] = current_gl_info()
        x_left = result["camera"]["left"]["center_px"][0]
        x_right = result["camera"]["right"]["center_px"][0]
        result["camera"]["displacement_x_px"] = round(x_right - x_left, 2)
        if x_right - x_left < 30:
            raise ValueError("Detected image center did not move to the right by at least 30 pixels")
        if args.window:
            result["stage"] = "desktop"
            result["window"] = check_window(mj, model, right, output)
        result["stage"] = "complete"
        result["passed"] = True
    except Exception as error:
        result["passed"] = False
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        with (output / "result.json").open("w", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        print(output / "result.json", flush=True)


if __name__ == "__main__":
    main()
