"""Delivery manipulation. No basket, carrier or bottle pose inputs."""
import mujoco
import numpy as np

import bottles
import station
import tray_vision as tv
from arm_control import Arm, MotionFailure
from run_pick_place import save_rgb


def capture(renderer, data, camera):
    renderer.update_scene(data, camera=camera)
    rgb = renderer.render()
    renderer.enable_depth_rendering()
    try:
        depth = renderer.render()
    finally:
        renderer.disable_depth_rendering()
    return rgb, depth


def inspect(model, data, renderer, target, mode):
    name = "pharmacy_camera" if mode == "pickup" else "basket_camera"
    camera = model.camera(name)
    # Static calibration in the camera's parent frame, never its world state.
    rgb, depth = capture(renderer, data, name)
    obs, marked = bottles.observe(rgb, depth, target, origin=camera.pos.copy(), fovy=float(camera.fovy[0]),
                                  floor_z=station.TABLE_Z if mode == "pickup" else 0., mode=mode)
    obs.update(stamp_s=float(data.time), source=name+"_rgbd")
    return obs, marked


def view_tray(data, show, output, result, camera, name, log_view):
    rgb, depth = capture(show.renderer, data, camera)
    pinch = data.site("grip_pinch")
    pose = pinch.xpos, pinch.xmat.reshape(3, 3)
    obs, marked = tv.localize(rgb, depth, camera, pinch=pose)
    obs["depth_file"] = name + "_depth_m.npy"
    np.save(output / obs["depth_file"], depth, allow_pickle=False)
    if camera == tv.WRIST:
        obs.update(pinch_position_m=pose[0].tolist(), pinch_rotation=pose[1].tolist())
        save_rgb(output / "wrist_mount.jpg", show.render("mount_detail"))
    obs["stamp_s"] = float(data.time)
    result["tray_views"][name] = obs
    log_view(name, obs)
    save_rgb(output / (name+"_rgb.png"), rgb)
    save_rgb(output / (name+".png"), marked)
    show.basket_frame = marked
    show.inset_title = camera.upper().replace("_", " ")
    if not obs["ok"]:
        raise MotionFailure(camera.upper()+"_"+obs["reason"].upper())
    return obs


def target_point(first, last, label):
    if not tv.agree(first, last):
        raise MotionFailure("TRAY_MOVED_OR_UNCERTAIN")
    normal = np.asarray(last["rotation_world"])[:, 2]
    # Origin is the seat centre. Give the fingers clearance over the lip.
    return np.asarray(last["floor_world_m"]) + normal * (bottles.GRASP_Z[label] + .010)


def load(model, data, show, output, result, obs, monitor, scenario, log_view):
    label = obs["label"]
    grasp = np.array(obs["grasp_world_m"])
    arm = Arm(model, data, None, monitor)
    info = result["arm"] = dict(stages=arm.stages, assisted_grasp=False, success=False,
                                failure_reason=None, placement_source="wrist_camera_aruco_rgbd")
    result["tray_views"] = {}
    try:
        first = view_tray(data, show, output, result, tv.FIXED, "tray_initial", log_view)
        pre, axes = arm.pick(grasp, obs["close_yaw_world_rad"])
        current = view_tray(data, show, output, result, tv.FIXED, "tray_recheck", log_view)
        if not tv.agree(first, current):
            raise MotionFailure("TRAY_MOVED_OR_UNCERTAIN")
        # Position the offset lens, not the jaws, over the observed seat.
        floor = np.array(current["floor_world_m"])
        high = floor[2] + .270
        arm.move("raise", np.r_[grasp[:2], high], axes, 1.15)
        look = np.r_[floor[:2], high] - axes[:, 0] * tv.WRIST_OFFSET[0]
        arm.move("wrist_inspection", look, axes, 1.85)
        arm.begin("wrist_measurement")
        arm.hold(.18)
        mujoco.mj_forward(model, data)
        wrist = view_tray(data, show, output, result, tv.WRIST, "tray_wrist", log_view)
        point = target_point(current, wrist, label)
        arm.stage.update(release_world_m=point.tolist(), source=tv.WRIST)
        arm.end()
        if scenario == "empty":
            point = grasp + [0, 0, .01]
        elif scenario == "on-rim":
            point += np.array(wrist["rotation_world"]) @ [.0, .09, .065]
        arm.place(point, high, pre, axes, True)
        info["success"] = True
    except MotionFailure as exc:
        info.update(failure_reason=str(exc))
        if arm.stage and not arm.stage["success"]:
            arm.stage.update(failure_reason=str(exc), end_s=float(data.time))
    info.update(two_sided_grasp=arm.pinch_verified, lift_verified=arm.lift_verified,
                held_pinch_rise_m=arm.lift_m, released=arm.released, retracted=arm.retracted)
    return info
