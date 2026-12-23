"""Rendered oblique cargo verification; fixture truth never enters perception."""
import math
import os
import unittest
from types import SimpleNamespace

from run_pick_place import use_project_environment
if __name__ == "__main__":
    use_project_environment()
os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco as mj
import numpy as np

import bottles
import cargo_vision as cargo
import dispensary
from visual_loading import capture


class CargoVisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = dispensary.build_spec().compile()
        cls.renderer = mj.Renderer(cls.model, height=480, width=640)
        cls.addClassCleanup(cls.renderer.close)
        cls.base = cls.model.body("basket").pos.copy()
        cls.quat = cls.model.body("basket").quat.copy()
        cls.fovy = float(cls.model.camera("basket_camera").fovy[0])

    def setUp(self):
        self.model.body("basket").pos[:] = self.base
        self.model.body("basket").quat[:] = self.quat
        self.data = dispensary.reset(self.model, 101)

    def fixture(self, placements, *, offset=(0., 0., 0.), yaw=0.):
        self.model.body("basket").pos[:] = self.base + offset
        self.model.body("basket").quat[:] = [math.cos(yaw/2), 0., 0., math.sin(yaw/2)]
        mj.mj_forward(self.model, self.data)
        basket = self.data.body("basket")
        for label, point in placements.items():
            joint = self.data.joint("box_"+label+"_joint")
            joint.qpos[:3] = basket.xpos + basket.xmat.reshape(3, 3) @ point
            joint.qpos[3:] = basket.xquat
            joint.qvel[:] = 0.
        mj.mj_forward(self.model, self.data)
        return capture(self.renderer, self.data, "basket_camera")

    def test_empty_and_three_colors(self):
        rgb, depth = self.fixture({})
        obs, _ = cargo.observe(rgb, depth, "red", fovy=self.fovy)
        self.assertEqual(obs["reason"], "empty_basket", obs)
        for label in bottles.COLORS:
            with self.subTest(label=label):
                self.setUp()
                rgb, depth = self.fixture({label: [0., 0., .001]})
                obs, _ = cargo.observe(rgb, depth, label, fovy=self.fovy)
                self.assertEqual(obs["reason"], "correct_box", obs)
                self.assertTrue(obs["ok"])
                self.assertLess(math.hypot(*obs["center_basket_xy_m"]), .003)
                wrong = bottles.COLORS[(bottles.COLORS.index(label)+1) % 3]
                obs, _ = cargo.observe(rgb, depth, wrong, fovy=self.fovy)
                self.assertEqual(obs["reason"], "wrong_box")

    def test_qwen_transfer_identity_ignores_paint(self):
        for label in bottles.COLORS:
            self.setUp()
            rgb, depth = self.fixture({label: [0., 0., .001]})
            selector = SimpleNamespace(confirmed_label=label, removal_ok=True,
                                       picked=dict(height_m=bottles.HEIGHT[label]))
            gray = cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
            obs, _ = cargo.observe(gray, depth, label, fovy=self.fovy, selector=selector)
            self.assertTrue(obs["ok"], obs)
            self.assertEqual(obs["label"], label)
            selector.removal_ok = False
            self.assertFalse(cargo.observe(gray, depth, label, fovy=self.fovy, selector=selector)[0]["ok"])

    def test_marker_pose_handles_independent_installation_error(self):
        for offset, yaw in [((.008, -.008, .002), .09), ((-.008, .007, -.002), -.09)]:
            self.setUp()
            rgb, depth = self.fixture({"green": [.008, -.006, .001]}, offset=offset, yaw=yaw)
            obs, _ = cargo.observe(rgb, depth, "green", fovy=self.fovy)
            self.assertTrue(obs["ok"], obs)
            self.assertLess(math.dist(obs["center_basket_xy_m"], [.008, -.006]), .003)
            # The independent simulator pose is only read here for scoring.
            camera, basket = self.data.camera("basket_camera"), self.data.body("basket")
            cam_to_world = camera.xmat.reshape(3, 3) @ np.diag([1., -1., -1.])
            expected = cam_to_world.T @ (basket.xpos-camera.xpos)
            measured = obs["basket_pose"]["camera_from_basket_translation_m"]
            self.assertLess(math.dist(measured, expected), .003)

    def test_multiple_and_elevated_are_refused(self):
        rgb, depth = self.fixture({"red": [.056, 0., 0.], "blue": [-.056, 0., 0.]})
        obs, _ = cargo.observe(rgb, depth, "red", fovy=self.fovy)
        self.assertEqual(obs["reason"], "multiple_bottles", obs)
        self.setUp()
        rgb, depth = self.fixture({"blue": [0., 0., .014]})
        obs, _ = cargo.observe(rgb, depth, "blue", fovy=self.fovy)
        self.assertEqual(obs["reason"], "occluded_or_uncertain", obs)

    def test_missing_markers_or_depth_refused(self):
        rgb, depth = self.fixture({"green": [0., 0., .001]})
        for bad_rgb, bad_depth in [(np.zeros_like(rgb), depth), (rgb, np.zeros_like(depth)),
                                   (rgb, np.full_like(depth, np.nan))]:
            obs, _ = cargo.observe(bad_rgb, bad_depth, "green", fovy=self.fovy)
            self.assertFalse(obs["ok"])
            self.assertEqual(obs["reason"], "occluded_or_uncertain")

    def test_local_cargo_depth_dropout_refused_with_good_markers(self):
        rgb, depth = self.fixture({"green": [0., 0., .001]})
        damaged = depth.copy()
        damaged[170:260, 285:355] = np.nan
        pose, _, _ = cargo.localize(rgb, damaged, self.fovy)
        self.assertTrue(pose["ok"], pose)
        for selector in (None, SimpleNamespace(confirmed_label="green", removal_ok=True,
                         picked=dict(height_m=bottles.HEIGHT["green"]))):
            obs, _ = cargo.observe(rgb, damaged, "green", fovy=self.fovy, selector=selector)
            self.assertFalse(obs["ok"])
            self.assertEqual(obs["reason"], "occluded_or_uncertain")
            self.assertLess(obs["depth_measured_fraction"], .98)

    def test_two_visible_markers_suffice_but_one_is_refused(self):
        ink = {i: self.model.geom_rgba[i].copy() for i in range(self.model.ngeom)
               if self.model.geom(i).name.startswith("ink_")}
        try:
            for covered in ((0, 3), (0, 2, 3)):
                for i, rgba in ink.items():
                    code = int(self.model.geom(i).name.split("_")[1])
                    self.model.geom_rgba[i] = [1., 1., 1., 1.] if code in covered else rgba
                rgb, depth = self.fixture({"green": [0., 0., .001]})
                obs, _ = cargo.observe(rgb, depth, "green", fovy=self.fovy)
                self.assertEqual(obs["ok"], len(covered) == 2, obs)
                self.assertEqual(len(obs["basket_pose"]["ids"]), 4-len(covered))
        finally:
            for i, rgba in ink.items():
                self.model.geom_rgba[i] = rgba

    def test_small_cap_depth_dropout_refused_even_with_high_total_coverage(self):
        rgb, depth = self.fixture({"green": [0., 0., .001]})
        intact, _ = cargo.observe(rgb, depth, "green", fovy=self.fovy)
        self.assertTrue(intact["ok"])
        x, y = map(round, intact["candidates"][0]["center_px"])
        damaged = depth.copy()
        damaged[y-8:y+8, x-8:x+8] = np.nan
        for selector in (None, SimpleNamespace(confirmed_label="green", removal_ok=True,
                         picked=dict(height_m=bottles.HEIGHT["green"]))):
            obs, _ = cargo.observe(rgb, damaged, "green", fovy=self.fovy, selector=selector)
            self.assertGreater(obs["depth_measured_fraction"], .98)
            self.assertFalse(obs["ok"])
            self.assertEqual(obs["reason"], "occluded_or_uncertain")

    def test_partially_occluded_second_bottle_is_not_accepted_as_one(self):
        rgb, depth = self.fixture({"green": [.04, 0., 0.], "blue": [-.04, 0., 0.]})
        for target in ("green", "blue"):
            selector = SimpleNamespace(confirmed_label=target, removal_ok=True,
                                       picked=dict(height_m=bottles.HEIGHT[target]))
            for decision in (None, selector):
                obs, _ = cargo.observe(rgb, depth, target, fovy=self.fovy, selector=decision)
                self.assertFalse(obs["ok"], obs)
                self.assertIn(obs["reason"], ("multiple_bottles", "unconfirmed_transfer",
                                              "occluded_or_uncertain"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
