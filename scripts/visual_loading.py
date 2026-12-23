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


def inspect(model, data, renderer, target, mode, *, selector=None, record_to=None):
    if selector is not None and mode == "pickup":
        return inspect_wrist(model, data, selector)
    name = "pharmacy_camera" if mode == "pickup" else "basket_camera"
    camera = model.camera(name)
    # Static calibration in the camera's parent frame, never its world state.
    rgb, depth = capture(renderer, data, name)
    if selector is None:
        if mode == "basket":
            from cargo_vision import observe
            obs, marked = observe(rgb, depth, target, fovy=float(camera.fovy[0]))
        else:
            obs, marked = bottles.observe(rgb, depth, target, origin=camera.pos.copy(),
                                         fovy=float(camera.fovy[0]), floor_z=station.TABLE_Z, mode=mode)
    else:
        from fixed_sensing import inspect_frame
        obs, marked = inspect_frame(model, data, renderer, selector, mode, rgb, depth,
                                    camera.pos.copy(), float(camera.fovy[0]))
    obs.update(stamp_s=float(data.time), source=name+"_rgbd")
    if record_to is not None:
        rgb_file = record_to.with_name(record_to.name + "_rgb.png")
        depth_file = record_to.with_name(record_to.name + "_depth_m.npy")
        save_rgb(rgb_file, rgb)
        np.save(depth_file, depth, allow_pickle=False)
        obs.update(rgb_file=rgb_file.name, depth_file=depth_file.name, fovy_deg=float(camera.fovy[0]))
    return obs, marked


def wrist_calibration(model, data):
    """Hand-eye calibration and measured robot FK; no object or camera world state."""
    pinch = data.site("grip_pinch")
    axes = pinch.xmat.reshape(3, 3)
    # MuJoCo rendering axes are right/up/back; tray_vision uses right/down/forward.
    return dict(camera=tv.WRIST, origin=(pinch.xpos + axes @ tv.WRIST_OFFSET).tolist(),
                rotation=(axes @ np.diag([1., -1., -1.])).tolist(),
                fovy=float(model.camera(tv.WRIST).fovy[0]), stamp_s=float(data.time),
                extrinsics_source="robot_forward_kinematics_and_hand_eye_calibration",
                pinch_position_m=pinch.xpos.tolist(), pinch_rotation=axes.tolist())


def observe_table(model, data, result, monitor):
    """Move the real wrist to a calibrated view of the known work surface."""
    arm = Arm(model, data, None, monitor)
    # No payload contact is allowed before choosing and approaching the target.
    arm.forbidden |= arm.payloads
    pinch = data.site("grip_pinch")
    park_pose = (pinch.xpos.copy(), pinch.xmat.reshape(3, 3).copy(),
                 data.qpos[arm.qaddr].copy())
    xmin, xmax, ymin, ymax = station.PICK_BOUNDS
    look_at = np.array([(xmin+xmax)/2, (ymin+ymax)/2, station.TABLE_Z+.04])
    eye = np.array([0., .70, .65])
    forward = look_at-eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    axes = np.column_stack([right, np.cross(forward, right), forward])
    point = eye-axes @ tv.WRIST_OFFSET
    info = result["observation_motion"] = dict(stages=arm.stages, success=False,
        camera=tv.WRIST, pose_source="known_work_surface_and_hand_eye_calibration",
        desired_eye_world_m=eye.tolist(), look_at_world_m=look_at.tolist(),
        original_park_world_m=park_pose[0].tolist(), failure_reason=None)
    try:
        arm.move("wrist_table_observation", point, axes, 2.)
        arm.begin("observation_settle")
        arm.hold(.18)
        arm.end()
        mujoco.mj_forward(model, data)
        info.update(success=True, calibration=wrist_calibration(model, data))
    except MotionFailure as exc:
        info["failure_reason"] = str(exc)
        if arm.stage and not arm.stage["success"]:
            arm.stage.update(failure_reason=str(exc), end_s=float(data.time))
        raise
    return park_pose


def inspect_wrist(model, data, selector):
    """Use the same wrist RGB-D exposure for candidate geometry and Qwen labels."""
    from run_handoff import write_json
    pose = wrist_calibration(model, data)
    with mujoco.Renderer(model, height=960, width=1280) as renderer:
        rgb, depth = capture(renderer, data, tv.WRIST)
    save_rgb(selector.output / "pickup_rgb.png", rgb)
    np.save(selector.output / "pickup_depth_m.npy", depth, allow_pickle=False)
    write_json(selector.output / "pickup_calibration.json", pose)
    candidate = selector.choose(rgb, depth, pose)
    obs = dict(ok=False, label=None, candidates=selector.ordered, reason=selector.status,
               source="wrist_camera_rgbd", stamp_s=pose["stamp_s"],
               position_source="wrist_depth_and_robot_hand_eye_calibration")
    if candidate is not None:
        label = selector.confirmed_label
        obs.update(candidate)
        obs.update(ok=True, reason="ok", label=label, close_yaw_world_rad=0.,
                   grasp_world_m=[*candidate["center_xy_m"], station.TABLE_Z+bottles.GRASP_Z[label]],
                   height_source="known_table_and_class_grip_band")
    return obs, selector.input_frame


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


def load(model, data, show, output, result, obs, monitor, scenario, log_view, *, park_pose=None):
    label = obs["label"]
    grasp = np.array(obs["grasp_world_m"])
    arm = Arm(model, data, None, monitor)
    info = result["arm"] = dict(stages=arm.stages, assisted_grasp=False, success=False,
                                failure_reason=None, placement_source="wrist_camera_aruco_rgbd")
    result["tray_views"] = {}
    try:
        first = view_tray(data, show, output, result, tv.FIXED, "tray_initial", log_view)
        pre, axes = arm.pick(grasp, obs["close_yaw_world_rad"])
        if park_pose is not None:
            arm.park_pose = park_pose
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
