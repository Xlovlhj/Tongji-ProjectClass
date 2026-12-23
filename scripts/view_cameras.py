"""Inspect sensor camera housings in the delivery scene without calling Qwen."""
import argparse
from collections import deque
import json
import math
import threading
import time

from run_pick_place import new_run_directory, save_rgb, use_project_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", action="store_true", help="打开相机巡检窗口，N/P 切换机位，A 回到工位总览")
    parser.add_argument("--all-cameras", action="store_true", help="兼容旧参数，双相机场景仅含两个传感器")
    parser.add_argument("--seed", type=int, default=4601)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("种子应为非负整数")
    use_project_environment()
    import cv2
    import mujoco as mj
    import numpy as np
    import dispensary
    from camera_models import CameraModels
    from dual_mission import build

    model = build(args.seed, 2)
    data = dispensary.reset(model, args.seed, distractors=2)
    mj.mj_forward(model, data)
    cameras = CameraModels(model, show_all=args.all_cameras)
    output = new_run_directory("cameras", category="environment_check")
    inventory = cameras.inventory(data)
    records = [record for record in inventory if record["housing_visible"]]
    (output / "cameras.json").write_text(json.dumps(dict(
        seed=args.seed, camera_count=len(inventory), visible_camera_count=len(records),
        show_all=args.all_cameras, cameras=inventory,
        overlay_geometry_only=True, sensor_images_unchanged_by_overlay=True,
        controls="N next / P previous / A overview"), ensure_ascii=False, indent=2)+"\n", encoding="utf-8")

    def overview(camera):
        camera.type = mj.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = [.25, .25, .80]
        camera.azimuth, camera.elevation, camera.distance = 95., -25., 2.35

    def inspect(camera, index):
        pose, rotation = data.cam_xpos[index], data.cam_xmat[index].reshape(3, 3)
        target = pose + rotation @ [0, 0, .035]
        # Observe the front glass and one side of the housing from outside it.
        offset = rotation @ [.19, -.11, -.23]
        camera.type = mj.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = target
        camera.distance = float(np.linalg.norm(offset))
        camera.azimuth = math.degrees(math.atan2(-offset[1], -offset[0]))
        camera.elevation = -math.degrees(math.asin(offset[2]/camera.distance))

    camera = mj.MjvCamera()
    overview(camera)
    thumbnails = []
    with mj.Renderer(model, height=480, width=640) as renderer:
        renderer.update_scene(data, camera=camera)
        cameras.append(renderer.scene, data)
        save_rgb(output / "scene_cameras.png", renderer.render())
        for record in records:
            inspect(camera, record["index"]-1)
            renderer.update_scene(data, camera=camera)
            cameras.append(renderer.scene, data, labels=False)
            frame = renderer.render()
            save_rgb(output / (record["name"]+".png"), frame)
            tile = np.zeros((290, 384, 3), dtype=np.uint8)
            tile[:252] = cv2.resize(frame, (384, 252), interpolation=cv2.INTER_AREA)
            color = (74, 215, 203) if record["role"] == "sensor" else (248, 162, 69)
            cv2.putText(tile, f"{record['index']:02d}  {record['name']}", (10, 273),
                        cv2.FONT_HERSHEY_SIMPLEX, .54, color, 1, cv2.LINE_AA)
            thumbnails.append(tile)
        columns = 3 if len(thumbnails) > 4 else 2
        rows = math.ceil(len(thumbnails)/columns)
        sheet = np.full((rows*290, columns*384, 3), (18, 28, 35), np.uint8)
        for i, tile in enumerate(thumbnails):
            y, x = divmod(i, columns)
            sheet[y*290:(y+1)*290, x*384:(x+1)*384] = tile
        save_rgb(output / "all_cameras.png", sheet)
    print(f"已展示 {len(records)} 个相机外观，预览与位置清单保存在 {output}", flush=True)
    if args.all_cameras:
        print("调试显示全部机位：青绿色为感知相机，橙色为观察或参考机位。", flush=True)
    else:
        print(f"仅显示感知相机；其余 {len(inventory)-len(records)} 个观察或参考机位的外观已隐藏，视角保留。", flush=True)

    if args.view:
        from mujoco.viewer import launch_passive
        keys = deque()
        selected = -1
        prior_threads = set(threading.enumerate())
        with launch_passive(model, data, key_callback=keys.append) as viewer:
            viewer_threads = set(threading.enumerate()) - prior_threads
            with viewer.lock():
                overview(viewer.cam)
            while viewer.is_running():
                with viewer.lock():
                    while keys:
                        key = keys.popleft()
                        if key in (78, 80):
                            if selected < 0:
                                selected = 0 if key == 78 else len(records)-1
                            else:
                                selected = (selected + (1 if key == 78 else -1)) % len(records)
                            inspect(viewer.cam, records[selected]["index"]-1)
                        elif key == 65:
                            selected = -1
                            overview(viewer.cam)
                    viewer.user_scn.ngeom = 0
                    cameras.append(viewer.user_scn, data)
                current = records[selected] if selected >= 0 else None
                title = (f"{selected+1:02d}/{len(records)}  {current['name']}  |  {current['role']}"
                         if current else "Camera housings / pharmacy")
                status = ("TEAL sensor / ORANGE view" if args.all_cameras
                          else "Sensor housings / view housings hidden")
                viewer.set_texts((None, None, title+"\nN next / P previous / A overview",
                                  status))
                viewer.sync()
                time.sleep(1/30)
        # launch_passive closes asynchronously. Finish its render thread before
        # GLFW's interpreter-exit cleanup, which otherwise races on Wayland.
        for thread in viewer_threads:
            thread.join(timeout=5.)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
