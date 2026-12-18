"""Run both tray cameras on a frozen Go1. Use --record to save the test frames."""

import math
import sys
import unittest

from run_pick_place import ROOT, new_run_directory, save_rgb, use_project_environment

if __name__ == "__main__":
    use_project_environment()

import numpy as np

import tray_vision as tv


class TrayCalibrationTests(unittest.TestCase):
    def test_bottle_label_false_positive(self):
        self.assertFalse(tv.square_candidate([[60, 171], [86, 203], [56, 198], [24, 159]]))
        self.assertTrue(tv.square_candidate([[235, 59], [234, 119], [173, 118], [174, 58]]))

    def test_wrist_needs_pinch_pose(self):
        with self.assertRaises(ValueError):
            tv.camera_extrinsics(tv.WRIST)

    def test_agreement(self):
        first = dict(ok=True, floor_world_m=[0., 0., .4], rotation_world=np.eye(3))
        for dx, expected in ((.004, True), (.006, False)):
            other = dict(first, floor_world_m=[dx, 0., .4])
            self.assertEqual(tv.agree(first, other), expected)
        self.assertFalse(tv.agree(first, dict(ok=False)))


@unittest.skipUnless(__name__ == "__main__", "Run test_tray_vision.py for RGB-D rendering")
class TrayCameraTests(unittest.TestCase):
    output = None
    cases = {}
    seed = 101

    def test_moving_tray_and_sensor_faults(self):
        import mujoco as mj
        import bottles
        import dispensary as ds
        from arm_control import Arm, MotionFailure, tool_orientation
        from visual_loading import capture, target_point

        spec = ds.build_spec()
        for code, (x, y) in tv.TAG_CENTERS.items():
            spec.body("basket").add_geom(
                name=f"cover_{code}", type=ds.BOX, pos=[x, y, tv.TAG_Z+.002],
                size=[.032, .032, .001], rgba=[.5, .5, .5, 0.], **ds.PAINT)
        model = spec.compile()
        data = ds.reset(model, self.seed)
        mj.mj_step(model, data, nstep=500)
        mj.mj_forward(model, data)
        frozen = data.joint("go1_free").qpos.copy()
        tray = model.body("basket")
        base = tray.pos.copy()
        ink = [i for i in range(model.ngeom) if model.geom(i).name.startswith("ink_")]
        self.assertTrue(ink)
        arm = Arm(model, data, None, None)
        rest = data.qpos[arm.qaddr].copy()
        axes = tool_orientation(0.)
        look = np.array([*ds.DOCK, .65]) - axes[:, 0]*tv.WRIST_OFFSET[0]
        wrist = arm.solve(look, axes, rest)
        self.assertIsNotNone(wrist)
        renderer = mj.Renderer(model, height=480, width=640)
        self.addCleanup(renderer.close)

        def observe(name, camera, expected, covered):
            # Freeze all dynamics, changing only the arm's inspection pose between views.
            data.qpos[arm.qaddr] = rest if camera == tv.FIXED else wrist
            mj.mj_forward(model, data)
            np.testing.assert_array_equal(data.joint("go1_free").qpos, frozen)
            rgb, depth = capture(renderer, data, camera)
            if name == "depth_missing":
                depth.fill(0.)
            if name == "depth_bias":
                depth += .025
            grip = data.site("grip_pinch")
            pose = (grip.xpos, grip.xmat.reshape(3, 3)) if camera == tv.WRIST else None
            obs, marked = tv.localize(rgb, depth, camera, pinch=pose)
            row = self.cases[name][camera] = dict(observation=obs)
            if self.output:
                stem = f"{camera}_{name}"
                row.update(rgb=stem+"_rgb.png", annotated=stem+".png", depth_m=stem+".npy")
                save_rgb(self.output / row["rgb"], rgb)
                save_rgb(self.output / row["annotated"], marked)
                np.save(self.output / row["depth_m"], depth)
            self.assertEqual(obs["reason"], expected, camera)
            self.assertEqual(obs["ok"], expected == "ok")
            self.assertTrue(set(covered).isdisjoint(obs["ids"]))
            if name in ("two_tags", "one_tag", "covered", "no_ink"):
                self.assertEqual(len(obs["ids"]), dict(two_tags=2, one_tag=1, covered=0, no_ink=0)[name])
            if not obs["ok"]:
                self.assertTrue({"floor_world_m", "yaw_rad", "rotation_world"}.isdisjoint(obs))
                return obs

            # Read simulator truth only for scoring the estimate.
            truth = data.body("basket")
            yaw = math.atan2(truth.xmat[3], truth.xmat[0])
            error_mm = math.dist(obs["floor_world_m"], truth.xpos)*1000
            error_deg = abs(math.degrees(math.remainder(obs["yaw_rad"]-yaw, math.tau)))
            row["evaluation_only"] = dict(floor_world_m=truth.xpos.tolist(), yaw_rad=yaw,
                                          error_mm=error_mm, error_deg=error_deg)
            self.assertLessEqual(error_mm, 2.)
            self.assertLessEqual(error_deg, 1.)
            return obs

        zero = (0., 0., 0.)
        nominal = None
        for name, offset, deg, covered, expected in (
                ("nominal", zero, 0, (), "ok"),
                ("translated", (.018, -.013, .008), 0, (), "ok"),
                ("rotated", zero, 10, (), "ok"),
                ("combined", (-.015, .010, .005), -8, (), "ok"),
                ("two_tags", zero, 0, (0, 3), "ok"),
                ("one_tag", zero, 0, (0, 2, 3), "markers_missing"),
                ("covered", zero, 0, (0, 1, 2, 3), "markers_missing"),
                ("no_ink", zero, 0, (), "markers_missing"),
                ("depth_missing", zero, 0, (), "missing_depth"),
                ("depth_bias", zero, 0, (), "inconsistent_geometry")):
            with self.subTest(case=name):
                case = self.cases[name] = dict(offset_m=offset, yaw_deg=deg, covered=covered,
                                               expected=expected, passed=False)
                tray.pos[:] = base + offset
                half = math.radians(deg)/2
                tray.quat[:] = [math.cos(half), 0., 0., math.sin(half)]
                for code in tv.TAG_CENTERS:
                    model.geom(f"cover_{code}").rgba[3] = float(code in covered)
                model.geom_rgba[ink, 3] = float(name != "no_ink")
                first = observe(name, tv.FIXED, expected, covered)
                last = observe(name, tv.WRIST, expected, covered)
                if name == "nominal":
                    nominal = first
                if expected == "ok":
                    point = target_point(first, last, "blue")
                    case["release_world_m"] = point.tolist()
                    truth = data.body("basket")
                    reference = truth.xpos + truth.xmat.reshape(3, 3)[:, 2]*(bottles.GRASP_Z["blue"]+.010)
                    self.assertLessEqual(math.dist(point, reference), .002)
                if offset != zero or deg or expected != "ok":
                    with self.assertRaisesRegex(MotionFailure, "TRAY_MOVED_OR_UNCERTAIN"):
                        target_point(nominal, last, "blue")
                    case["stale_or_invalid_rejected"] = True
                case["passed"] = True


if __name__ == "__main__":
    if "--record" in sys.argv:
        sys.argv.remove("--record")
        TrayCameraTests.output = new_run_directory("tray", category="vision")
    status = unittest.main(exit=False, verbosity=2).result
    if TrayCameraTests.output:
        from run_handoff import write_json

        folder = TrayCameraTests.output
        rows = [case[cam]["evaluation_only"] for case in TrayCameraTests.cases.values()
                for cam in (tv.FIXED, tv.WRIST) if "evaluation_only" in case.get(cam, {})]
        write_json(folder / "result.json", dict(
            seed=TrayCameraTests.seed, manual_interventions=0, passed=status.wasSuccessful(),
            max_position_mm=max((row["error_mm"] for row in rows), default=None),
            max_yaw_deg=max((row["error_deg"] for row in rows), default=None),
            cases=TrayCameraTests.cases))
        print(folder.relative_to(ROOT))
    sys.exit(0 if status.wasSuccessful() else 1)
