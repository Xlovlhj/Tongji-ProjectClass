"""Test delivery boundaries. Optionally audit one existing successful run with
python3 scripts/test_delivery.py --record output/delivery/<run>/result.json
"""

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import unittest

from hospital import GOALS as HOSPITAL_GOALS
from run_delivery import use_project_environment, valid_dispatch
from ward import GOALS, build_model, layout


if __name__ == "__main__":
    use_project_environment()


class DispatchTests(unittest.TestCase):
    def setUp(self):
        order = dict(round_id="current", target="blue", bed="BED_02")
        self.now = 15.4
        self.cmd = dict(order, command="navigate", command_id="current:depart", issued_sim_s=self.now)
        gate = dict(order, state="RELEASED", commands=[self.cmd.copy()])
        self.result = dict(order, released=True, gate=gate)

    def test_exactly_one_matching_command_after_release(self):
        self.assertTrue(valid_dispatch([self.cmd], self.result, self.now))
        for inbox in ([], [None], [self.cmd, self.cmd]):
            with self.subTest(inbox=inbox):
                self.assertFalse(valid_dispatch(inbox, self.result, self.now))
        self.result["released"] = False
        self.assertFalse(valid_dispatch([self.cmd], self.result, self.now))

    def test_stale_wrong_or_mistimed_command_even_when_copied_into_receipt(self):
        for change in (dict(round_id="old"), dict(command_id="old:depart"),
                       dict(target="red"), dict(bed="BED_01"), dict(command="stop"),
                       dict(issued_sim_s=self.now-.002), dict(issued_sim_s=self.now+.002)):
            with self.subTest(change=change):
                cmd = dict(self.cmd, **change)
                self.result["gate"]["commands"] = [cmd.copy()]
                self.assertFalse(valid_dispatch([cmd], self.result, self.now))

    def test_receipt_must_confirm_the_same_order_and_command(self):
        for change in (dict(state="FAILED"), dict(round_id="old"), dict(target="red"),
                       dict(bed="BED_01"), dict(commands=[]),
                       dict(commands=[dict(self.cmd, issued_sim_s=self.now-.002)])):
            with self.subTest(change=change):
                gate = dict(self.result["gate"], **change)
                self.assertFalse(valid_dispatch([self.cmd], dict(self.result, gate=gate), self.now))


class WardTests(unittest.TestCase):
    def test_collision_geometry_matches_map_and_parking_zones(self):
        from delivery_evaluation import BED_RADIUS

        for seed, blocked in ((5, False), (68, True)):
            rectangles = layout(seed, blocked)
            model = build_model(rectangles, BED_RADIUS)
            expected = {"wall_w", "wall_e", "wall_n", "wall_s", "cart", "stand",
                        "worktop", "ur_pedestal", *GOALS}
            if blocked:
                expected.add("barrier")
            self.assertEqual(set(rectangles), expected)
            for name, rect in rectangles.items():
                with self.subTest(seed=seed, obstacle=name):
                    geom = model.geom(name if name in ("worktop", "ur_pedestal") else "ward_" + name)
                    self.assertEqual(geom.bodyid[0], 0)  # fixed world geometry
                    self.assertEqual(tuple(geom.quat), (1., 0., 0., 0.))
                    self.assertTrue(geom.contype[0] or geom.conaffinity[0])
                    # The compiled bounding box handles the cylindrical UR base too.
                    bounds = model.geom_aabb[geom.id]
                    x, y, _ = geom.pos + bounds[:3]
                    w, h = bounds[3:5]
                    self.assertLess(math.dist((x-w, y-h, x+w, y+h), rect), 1e-9)
            # Also check the reverse direction. A protruding headboard or cart
            # lid must never create an obstacle missing from the planner.
            for index in range(model.ngeom):
                name = model.geom(index).name
                if not name.startswith("ward_") or not (model.geom_contype[index] or model.geom_conaffinity[index]):
                    continue
                owner = name.removeprefix("ward_").removesuffix("_head").removesuffix("_lid")
                left, bottom, right, top = rectangles[owner]
                bounds = model.geom_aabb[index]
                x, y, _ = model.geom_pos[index] + bounds[:3]
                w, h = bounds[3:5]
                self.assertTrue(left-1e-9 <= x-w and x+w <= right+1e-9, name)
                self.assertTrue(bottom-1e-9 <= y-h and y+h <= top+1e-9, name)
            for bed, center in GOALS.items():
                marker = model.geom("ward_zone_" + bed)
                self.assertLess(math.dist(marker.pos[:2], center), 1e-9)
                self.assertAlmostEqual(marker.size[0], BED_RADIUS)
                self.assertEqual((marker.contype[0], marker.conaffinity[0]), (0, 0))


class RecordChecks(unittest.TestCase):
    """Read the persisted evidence. No simulated run or fixed run ID is needed."""

    def check_markers(self, image, view):
        """Read the original RGB frame and project the reported tray back into it."""
        import cv2
        import numpy as np
        import tray_vision as tv

        bgr = cv2.imread(str(image))
        self.assertIsNotNone(bgr, image)
        corners, ids, _ = tv.DETECTOR.detectMarkers(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        self.assertIsNotNone(ids, image)
        tags, rejected = [], []
        for code, quad in zip(ids.ravel().tolist(), corners):
            if tv.square_candidate(quad):
                tags.append((code, quad))
            else:
                rejected.append(code)
        self.assertCountEqual(rejected, view.get("rejected_shapes", []))
        self.assertCountEqual([code for code, _ in tags], view["ids"])
        self.assertGreaterEqual(len(tags), 2)
        self.assertEqual(len(set(view["ids"])), len(tags))
        self.assertTrue(set(view["ids"]) <= tv.TAG_CENTERS.keys())
        # Older records only have RGB. Replay recent raw RGB-D pairs with the
        # recorded robot FK, without any MuJoCo scene or scoring information.
        if "depth_file" in view:
            expected = image.name.removesuffix("_rgb.png") + "_depth_m.npy"
            self.assertEqual(view["depth_file"], expected)
            depth = np.load(image.with_name(expected), allow_pickle=False)
            self.assertEqual(depth.shape, bgr.shape[:2])
            pinch = None
            if view["source"] == tv.WRIST:
                pinch = np.asarray(view["pinch_position_m"]), np.asarray(view["pinch_rotation"])
            replay, _ = tv.localize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), depth,
                                    view["source"], pinch=pinch)
            self.assertTrue(replay["ok"], replay["reason"])
            for key in ("optical_origin_m", "optical_to_world", "floor_world_m", "rotation_world"):
                np.testing.assert_allclose(replay[key], view[key], atol=1e-7)
        h, w = bgr.shape[:2]
        f = .5*h / math.tan(math.radians(tv.FOVY[view["source"]]) / 2)
        axes, tray = np.asarray(view["optical_to_world"]), np.asarray(view["rotation_world"])
        if view["source"] == tv.FIXED:
            np.testing.assert_allclose(axes, tv.FIXED_ROT)
            np.testing.assert_allclose(view["optical_origin_m"], tv.FIXED_ORIGIN)
        for rotation in (axes, tray):
            np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-7)
            self.assertAlmostEqual(np.linalg.det(rotation), 1.)
        delta = np.subtract(view["floor_world_m"], view["optical_origin_m"])
        for code, quad in tags:
            xyz = [*tv.TAG_CENTERS[code], tv.TAG_Z]
            x, y, z = axes.T @ (delta + tray @ xyz)
            self.assertGreater(z, 0.)
            pixel = ((w-1)/2 + f*x/z, (h-1)/2 + f*y/z)
            self.assertLessEqual(math.dist(pixel, quad.reshape(4, 2).mean(axis=0)), 1.4)

    def check_go1_loading(self, folder, result):
        import numpy as np
        import tray_vision as tv
        from bottles import GRASP_Z

        arm, pickup = result["arm"], result["pickup_vision"]
        wrist_pickup = result.get("qwen", {}).get("method") == "wrist_rgbd_qwen_v2"
        self.assertEqual(result["target_pose_source"],
                         "wrist_camera_rgbd" if wrist_pickup else "pharmacy_camera_rgbd")
        if wrist_pickup:
            import cv2
            from wrist_sensing import numbered_input
            rgb = cv2.cvtColor(cv2.imread(str(folder / "pickup_rgb.png")), cv2.COLOR_BGR2RGB)
            depth = np.load(folder / "pickup_depth_m.npy", allow_pickle=False)
            pose = json.loads((folder / "pickup_calibration.json").read_text(encoding="utf-8"))
            _, candidates = numbered_input(rgb, depth, pose)
            np.testing.assert_allclose([c["center_xy_m"] for c in candidates],
                                       result["qwen"]["slots_xy_m"], atol=1e-8)
            self.assertEqual(pose["camera"], "wrist_camera")
            self.assertEqual(pose["stamp_s"], pickup["stamp_s"])
            self.assertTrue(result["observation_motion"]["success"])
        self.assertEqual(pickup["source"], result["target_pose_source"])
        self.assertTrue(pickup["ok"] and pickup["label"] == result["target"])
        self.assertEqual(result["placement_source"], "dock_and_wrist_aruco_rgbd")
        self.assertEqual(arm["placement_source"], "wrist_camera_aruco_rgbd")
        self.assertTrue(arm["success"] and arm["two_sided_grasp"] and arm["lift_verified"])
        self.assertFalse(arm["assisted_grasp"])
        stages = {s["name"]: s for s in arm["stages"]}
        self.assertTrue(all(s["success"] for s in arm["stages"]))
        self.assertEqual(stages["approach"]["target_pinch_world_m"], pickup["grasp_world_m"])
        measurement = stages["wrist_measurement"]
        self.assertEqual(measurement["source"], tv.WRIST)
        views, errors = result["tray_views"], result["tray_error_evaluation_only"]
        expected = {"tray_initial": (tv.FIXED, stages["pregrasp"]["start_s"]),
                    "tray_recheck": (tv.FIXED, stages["verify_lift"]["end_s"]),
                    "tray_wrist": (tv.WRIST, measurement["end_s"])}
        self.assertTrue(result["tray_localization_ok"])
        self.assertEqual(views.keys(), expected.keys())
        self.assertEqual(errors.keys(), expected.keys())
        for name, (source, stamp) in expected.items():
            view, score = views[name], errors[name]
            self.assertTrue(view["ok"] and view["source"] == source, name)
            self.assertEqual(view["stamp_s"], stamp)
            self.assertTrue(0 <= view["reprojection_px"] <= 1.4)
            self.assertTrue(0 <= view["depth_discrepancy_m"] <= .009)
            self.check_markers(folder / (name + "_rgb.png"), view)
            self.assertEqual(score["stamp_s"], stamp)
            self.assertTrue(0 <= score["xy_error_mm"] <= 5 and 0 <= score["height_error_mm"] <= 5)
            self.assertTrue(0 <= score["yaw_error_deg"] <= 3)
        wrist = views["tray_wrist"]
        self.assertTrue(tv.agree(views["tray_initial"], views["tray_recheck"]))
        self.assertTrue(tv.agree(views["tray_recheck"], wrist))
        # Reconstruct the commanded point independently of visual_loading.target_point.
        normal = np.asarray(wrist["rotation_world"])[:, 2]
        release = np.asarray(wrist["floor_world_m"]) + normal * (GRASP_Z[pickup["label"]] + .010)
        self.assertLess(math.dist(measurement["release_world_m"], release), 1e-9)
        self.assertLess(math.dist(stages["carry"]["target_pinch_world_m"][:2], release[:2]), 1e-9)
        self.assertLess(math.dist(stages["lower"]["target_pinch_world_m"], release), 1e-9)
        self.assertLessEqual(measurement["end_s"], stages["carry"]["start_s"])
        self.assertLessEqual(stages["lower"]["end_s"], stages["release"]["start_s"])
        self.assertTrue(result["grasp_evaluation_only"]["passed"])
        self.assertGreaterEqual(result["grasp_evaluation_only"]["max_held_rise_m"], .04)
        truth = result["initial_conditions_evaluation_only"][result["target"]]
        grasp = pickup["grasp_world_m"]
        errors_mm = {"xy_error_mm": 1000 * math.dist(grasp[:2], truth[:2]),
                     "z_error_mm": 1000 * abs(grasp[2] - truth[2] - GRASP_Z[result["target"]])}
        for key, error in errors_mm.items():
            self.assertAlmostEqual(result["vision_error_evaluation_only"][key], error)
            self.assertLessEqual(error, 5)
        final = result["camera_checks"][-1]
        self.assertTrue(final["ok"] and final["label"] == result["target"])
        self.assertEqual(final["source"], "basket_camera_rgbd")
        self.assertEqual(final["stamp_s"], result["handoff_s"])
        cargo = result.get("basket_verification", {})
        if cargo.get("method") == "aruco_oblique_rgbd_v1":
            import cv2
            from types import SimpleNamespace
            from cargo_vision import observe
            rgb = cv2.cvtColor(cv2.imread(str(folder / cargo["rgb_file"])), cv2.COLOR_BGR2RGB)
            depth = np.load(folder / cargo["depth_file"], allow_pickle=False)
            selected = None
            if "qwen" in result:
                selected = SimpleNamespace(confirmed_label=pickup["label"], picked=pickup,
                                           removal_ok=result["qwen"]["removal_ok"])
            replay, _ = observe(rgb, depth, result["target"], fovy=cargo["fovy_deg"], selector=selected)
            self.assertTrue(cargo["ok"] and replay["ok"])
            self.assertEqual(replay["label"], cargo["label"])
            self.assertEqual(cargo["stamp_s"], result["handoff_s"])
            np.testing.assert_allclose(replay["center_basket_xy_m"], cargo["center_basket_xy_m"], atol=1e-8)
            self.assertTrue(cargo["basket_pose"]["ok"])
            self.assertGreaterEqual(len(cargo["basket_pose"]["ids"]), 2)
            for key in ("camera_from_basket_rotation", "camera_from_basket_translation_m"):
                np.testing.assert_allclose(replay["basket_pose"][key], cargo["basket_pose"][key], atol=1e-8)

    def check_slam(self, record, result, rows, center):
        """Rebuild the grid, A* decisions and velocity commands without physics."""
        import numpy as np
        from laser_slam import ANGLES, MOUNT_X, SCAN_PERIOD
        from slam_navigation import FREE, GRID_M, OCCUPIED, ORIGIN, UNSEEN, OnlineRoute, cells
        from slam_record import replay_grid

        info = result["slam"]
        self.assertEqual(result["navigation_source"], "laser_slam_local_odometry")
        np.testing.assert_array_equal(record["goal"], center)
        np.testing.assert_array_equal(record["angles"], ANGLES)
        np.testing.assert_array_equal(record["grid_origin_m"], ORIGIN)
        self.assertAlmostEqual(float(record["cell_m"]), GRID_M)
        times, poses, matched = record["elapsed_s"], record["pose"], record["matched"]
        self.assertGreater(len(times), 1)
        self.assertEqual(len(times), info["scans"])
        self.assertEqual(matched.shape, (len(times),))
        self.assertEqual(poses.shape, (len(times), 3))
        self.assertEqual(len(ANGLES), info["beam_count"])
        self.assertEqual(int(matched.sum()), info["matches"])
        self.assertEqual(record["ranges"].shape, (len(times), len(ANGLES)))
        self.assertEqual(record["hits"].shape, (len(times), len(ANGLES)))
        np.testing.assert_array_equal(poses[[0, -1]], [info["initial_pose"], info["last_pose"]])
        heading = np.column_stack([np.cos(poses[:, 2]), np.sin(poses[:, 2])])
        np.testing.assert_allclose(record["origin"], poses[:, :2] + MOUNT_X * heading, atol=1e-9)
        np.testing.assert_allclose(times, np.arange(len(times))*SCAN_PERIOD, atol=1e-8)
        self.assertTrue(0 <= result["navigation_s"]-times[-1] <= SCAN_PERIOD + 1e-8)

        # Scan timestamps are relative to handoff. The terminal CSV row can
        # be a partial control interval and need not coincide with a scan.
        dt = result["planner"]["period_s"]
        ticks = np.rint(times/dt).astype(int)
        stamps = np.array([float(row["sim_s"]) for row in rows])
        controls = np.array([[float(row[k]) for k in ("control_x_m", "control_y_m", "control_yaw_rad")]
                             for row in rows])
        np.testing.assert_allclose(stamps[ticks]-result["handoff_s"], times, atol=1e-8)
        np.testing.assert_array_equal(controls[ticks], poses)
        plan_counts = record["plans"]
        np.testing.assert_array_equal([int(rows[i]["plan_count"]) for i in ticks], plan_counts)
        offsets = np.r_[0, np.cumsum(record["path_lengths"])]
        paths = record["path_xy"]
        self.assertEqual(len(offsets), len(times)+1)
        self.assertEqual(offsets[-1], len(paths))

        # Each call sees only the map accumulated up to that scan. Replaying
        # the intervening commands also advances the waypoint and dock state.
        route = OnlineRoute(center, dt=dt)
        goal_i, goal_j = cells(center)
        commands = []
        for n, grid in enumerate(replay_grid(record)):
            if n == 0:
                self.assertEqual(grid[goal_j, goal_i], UNSEEN)
                self.assertGreater(np.count_nonzero(grid == UNSEEN), info["unknown"])
            if n == 0 or matched[n]:
                route.update(grid, poses[n], times[n])
            else:
                route.hold = True
            self.assertEqual(len(route.plans), plan_counts[n], f"scan {n}")
            np.testing.assert_array_equal(route.remaining(poses[n, :2]), paths[offsets[n]:offsets[n+1]])
            stop = ticks[n+1] if n+1 < len(ticks) else len(rows)-1
            commands.extend(route.command(pose) for pose in controls[ticks[n]:stop])
        self.assertEqual(n+1, info["scans"])
        np.testing.assert_array_equal(grid, record["grid"])
        for value, key in ((FREE, "known_free"), (OCCUPIED, "occupied"), (UNSEEN, "unknown")):
            self.assertEqual(np.count_nonzero(grid == value), info[key])
        self.assertEqual(route.plans[0]["reason"], "first_scan")
        self.assertEqual(len(route.plans)-1, info["replan_count"])
        self.assertEqual(len(route.plans), len(info["plans"]))
        for plan, saved in zip(route.plans, info["plans"]):
            self.assertEqual(plan["elapsed_s"], saved["elapsed_s"])
            self.assertEqual(plan["reason"], saved["reason"])
            np.testing.assert_array_equal(plan["path_xy_m"], saved["path_xy_m"])
        np.testing.assert_array_equal(route.path, result["planned_xy_m"])
        expected = [(float(r["cmd_m_s"]), float(r["cmd_rad_s"])) for r in rows[:-1]]
        np.testing.assert_allclose(commands, expected, atol=1e-9)

    def check_record(self, path):
        path = Path(path)
        result = json.loads(path.read_text(encoding="utf-8"))
        goal = json.loads((path.parent / "navigation_goal.json").read_text(encoding="utf-8"))
        self.assertTrue(result["passed"])
        self.assertIsNone(result["first_failure"])
        if result.get("carrier_model") == "unitree_go1":
            self.check_go1_loading(path.parent, result)
            center = HOSPITAL_GOALS[result["bed"]]
        else:
            center = GOALS[result["bed"]]
        self.assertEqual(result["bed_centers_xy_m"][result["bed"]], list(center))
        self.assertEqual(result["planned_xy_m"][-1], list(center))
        for flag in ("vision_ok", "grasp_ok", "loading_ok", "motion_commanded", "departed", "navigation_ok"):
            self.assertTrue(result[flag], flag)
        handoff, end = result["handoff_s"], result["sim_duration_s"]
        self.assertEqual(result["navigation_inbox"], [goal])
        self.assertTrue(valid_dispatch([goal], result, handoff))
        self.assertAlmostEqual(handoff + result["navigation_s"], end)

        events = result["timeline"]
        self.assertEqual(events[:len(result["gate"]["events"])], result["gate"]["events"])
        stamps = [event["sim_s"] for event in events]
        self.assertEqual(stamps, sorted(stamps))
        states = [event["state"] for event in events]
        order = ["WAIT_DOCK", "LOADING", "VERIFY", "RELEASED", "PLANNING",
                 "WALKING", "DEPARTED", "STOPPING", "DELIVERED"]
        indices = [states.index(name) for name in order]
        self.assertEqual(indices, sorted(indices))
        self.assertEqual(states.count("RELEASED"), 1)
        self.assertEqual(stamps[states.index("RELEASED")], handoff)
        self.assertEqual(stamps[-1], end)

        loading, trip = result["loading_evaluation_only"], result["transport_evaluation_only"]
        for audit in (loading, trip):
            self.assertEqual(audit["source"], "simulator_geometry_and_contacts_for_evaluation_only")
            self.assertTrue(audit["passed"])
            self.assertEqual(audit["bed"], result["bed"])
            self.assertIsNone(audit["failure"])
            self.assertFalse(audit["collision"] or audit["cargo_lost"])
            self.assertTrue(audit["on_basket_floor"])
            self.assertEqual(audit["target"], result["target"])
            self.assertGreater(audit["sample_count"], 1)
            span = audit["last_sim_s"] - audit["start_sim_s"]
            self.assertAlmostEqual(span, (audit["sample_count"] - 1) * result["physics_step_s"])
        arm = {item["action"]: item["sim_s"] for item in result["arm_stages"]}
        self.assertLessEqual(arm["release"], loading["start_sim_s"])
        self.assertLess(loading["start_sim_s"], arm["retreat"])
        self.assertEqual(loading["last_sim_s"], handoff)
        self.assertEqual(trip["start_sim_s"], handoff)
        self.assertEqual(trip["last_sim_s"], end)
        self.assertEqual(trip["actual_bed"], result["bed"])
        self.assertGreaterEqual(trip["hold_s"] + 1e-9, trip["limits"]["hold_s"])
        distance = math.dist(trip["carrier_world_xyz_m"][:2], center)
        self.assertAlmostEqual(distance, trip["distance_to_goal_m"])
        self.assertLessEqual(distance, trip["limits"]["bed_radius_m"])

        # Compare both sides of the handoff, including cargo position relative
        # to the moving tray. The last trajectory interval can be a partial one.
        with (path.parent / "trajectory.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if result.get("navigation") == "slam":
            import cv2
            import numpy as np
            self.assertEqual(result["slam"]["archive"], "slam_scans.npz")
            # Match the runner's distance-transform precision on equal-cost routes.
            threads = cv2.getNumThreads()
            try:
                cv2.setNumThreads(1)
                with np.load(path.parent / "slam_scans.npz", allow_pickle=False) as record:
                    self.check_slam(record, result, rows, center)
            finally:
                cv2.setNumThreads(threads)
        for row, audit in ((rows[0], loading), (rows[-1], trip)):
            self.assertAlmostEqual(float(row["sim_s"]), audit["last_sim_s"])
            xy = [float(row[key]) for key in ("x_m", "y_m")]
            xyz = [float(row[key]) for key in ("cargo_x_m", "cargo_y_m", "cargo_z_m")]
            self.assertLess(math.dist(xy, audit["carrier_world_xyz_m"][:2]), 1e-8)
            self.assertLess(math.dist(xyz, audit["cargo_center_basket_m"]), 1e-8)
        for previous, current in zip(rows, rows[1:]):
            delta = float(current["sim_s"]) - float(previous["sim_s"])
            self.assertTrue(0 < delta <= result["planner"]["period_s"] + 1e-9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--record", type=Path)
    args, extra = parser.parse_known_args()
    if args.record:
        class SavedDelivery(RecordChecks):
            def test_successful_delivery_record(self):
                self.check_record(args.record)

    unittest.main(argv=[sys.argv[0], *extra], verbosity=2)
