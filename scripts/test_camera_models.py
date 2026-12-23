"""Offline checks for camera display geometry in the complete delivery scene."""

import math
import os
import unittest

from run_pick_place import use_project_environment

if __name__ == "__main__":
    use_project_environment()

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco as mj
import numpy as np

import dispensary
import hospital
from camera_models import CameraModels, SENSORS
from run_handoff import make_model


class CameraModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_model(4601, "normal", {"navigation": "slam"},
                               hospital.layout(4601), sorting=2)
        cls.initial = dispensary.reset(cls.model, 4601, distractors=2)
        cls.names = {cls.model.camera(i).name for i in range(cls.model.ncam)}

    def setUp(self):
        self.data = mj.MjData(self.model)
        for name in ("qpos", "qvel", "ctrl", "act"):
            getattr(self.data, name)[:] = getattr(self.initial, name)
        self.data.time = self.initial.time
        mj.mj_forward(self.model, self.data)

    def scene(self, capacity=4096):
        return mj.MjvScene(self.model, maxgeom=capacity)

    def check_shells(self, scene, mapping, excluded=None, *, show_all=False):
        cameras = CameraModels(self.model, show_all=show_all)
        expected = set(cameras.visible_names) - ({excluded} if excluded else set())
        self.assertEqual(set(mapping), expected)
        for name, index in mapping.items():
            with self.subTest(camera=name):
                self.assertGreaterEqual(index, 0)
                self.assertLess(index, scene.ngeom)
                if name in cameras.physical_housings:
                    self.assertEqual(scene.geoms[index].type, mj.mjtGeom.mjGEOM_LABEL)
                    continue  # Existing physical housings must not be duplicated.
                cid = self.model.camera(name).id
                position = self.data.cam_xpos[cid]
                rotation = self.data.cam_xmat[cid].reshape(3, 3)
                geom = scene.geoms[index]
                np.testing.assert_allclose(geom.pos, position + rotation @ [0., 0., .048],
                                           rtol=0., atol=3e-6)
                np.testing.assert_allclose(geom.mat.reshape(3, 3), rotation,
                                           rtol=0., atol=2e-7)
                np.testing.assert_allclose(geom.size, [.043, .029, .026],
                                           rtol=0., atol=1e-8)

    def test_every_camera_is_retained_but_only_sensors_have_visible_housings(self):
        cameras = CameraModels(self.model)
        inventory = cameras.inventory(self.data)
        self.assertEqual(self.model.ncam, 13)
        self.assertEqual({row["name"] for row in inventory}, self.names)
        for row in inventory:
            cid = self.model.camera(row["name"]).id
            self.assertTrue(row["role"])
            self.assertIn("mode", row)
            self.assertEqual(row["housing_visible"], row["name"] in SENSORS)
            np.testing.assert_allclose(row["position_world_m"], self.data.cam_xpos[cid])
            np.testing.assert_allclose(np.asarray(row["rotation_world"]).reshape(3, 3),
                                       self.data.cam_xmat[cid].reshape(3, 3))
        scene = self.scene()
        # A pre-existing visual object must survive an append.
        scene.ngeom = 1
        mj.mjv_initGeom(scene.geoms[0], mj.mjtGeom.mjGEOM_SPHERE,
                        np.array([.01, 0., 0.]), np.array([4., 5., 6.]),
                        np.eye(3).ravel(), np.array([1., 0., 0., 1.]))
        mapping = cameras.append(scene, self.data)
        np.testing.assert_array_equal(scene.geoms[0].pos, [4., 5., 6.])
        self.assertTrue(all(index >= 1 for index in mapping.values()))
        self.assertEqual(len(mapping), 4)
        self.check_shells(scene, mapping)

    def test_all_presentation_housings_require_explicit_debug_option(self):
        cameras = CameraModels(self.model, show_all=True)
        self.assertEqual(set(cameras.visible_names), self.names)
        self.assertTrue(all(row["housing_visible"] for row in cameras.inventory(self.data)))
        scene = self.scene()
        self.check_shells(scene, cameras.append(scene, self.data), show_all=True)
        # Filtering never deletes camera definitions or the views they provide.
        default = CameraModels(self.model)
        self.assertEqual(set(default.names), self.names)
        self.assertTrue({"overview", "follow", "mount_detail", "sorting_fixed"} <= self.names)
        self.assertTrue(set(default.visible_names).isdisjoint(
            {"overview", "follow", "mount_detail", "sorting_fixed"}))

    def test_physical_housings_are_reused_without_display_support_rods(self):
        cameras = CameraModels(self.model)
        self.assertEqual(cameras.physical_housings, {"wrist_camera", "basket_camera"})
        scene = self.scene()
        mapping = cameras.append(scene, self.data)
        for name in cameras.physical_housings:
            self.assertEqual(scene.geoms[mapping[name]].type, mj.mjtGeom.mjGEOM_LABEL)
            self.assertTrue(scene.geoms[mapping[name]].label)
        # Their existing shell and support structures belong to the compiled model.
        self.assertGreaterEqual(mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_GEOM,
                                            "cargo_camera_shell"), 0)

    def test_tracking_and_robot_mounted_views_follow_changed_pose(self):
        cameras = CameraModels(self.model)
        original = self.data.cam_xpos.copy()
        joint = self.data.joint("go1_free")
        joint.qpos[:2] += [2.7, -.6]
        yaw = .72
        joint.qpos[3:] = [math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)]
        self.data.joint("shoulder_pan_joint").qpos[0] += .35
        mj.mj_forward(self.model, self.data)
        for name in ("follow", "aisle", "basket_camera", "wrist_camera"):
            cid = self.model.camera(name).id
            self.assertGreater(np.linalg.norm(self.data.cam_xpos[cid] - original[cid]), .001)
        scene = self.scene()
        self.check_shells(scene, cameras.append(scene, self.data))

    def test_active_camera_can_be_excluded(self):
        cameras = CameraModels(self.model)
        scene = self.scene()
        self.check_shells(scene, cameras.append(scene, self.data, exclude="dock_camera"),
                          excluded="dock_camera")

    def test_full_scene_capacity_fails_before_writing(self):
        cameras = CameraModels(self.model)
        scene = self.scene(capacity=1)
        scene.ngeom = 1
        with self.assertRaises(ValueError) as error:
            cameras.append(scene, self.data)
        self.assertTrue(str(error.exception))
        self.assertEqual(scene.ngeom, 1)

    def test_display_does_not_modify_physics_or_calibration(self):
        model_fields = ("body_mass", "body_inertia", "body_pos", "body_quat", "qpos0",
                        "cam_pos", "cam_quat", "cam_fovy", "cam_mode", "cam_bodyid",
                        "cam_targetbodyid", "geom_pos", "geom_quat", "geom_size",
                        "geom_contype", "geom_conaffinity", "actuator_ctrlrange",
                        "actuator_gainprm", "actuator_biasprm")
        data_fields = ("qpos", "qvel", "qacc", "ctrl", "act", "xpos", "xmat", "xquat",
                       "site_xpos", "site_xmat", "cam_xpos", "cam_xmat", "mocap_pos",
                       "mocap_quat", "qfrc_applied", "xfrc_applied", "qfrc_bias")
        model_before = {name: getattr(self.model, name).copy() for name in model_fields}
        data_before = {name: getattr(self.data, name).copy() for name in data_fields}
        time_before = self.data.time
        cameras = CameraModels(self.model)
        cameras.inventory(self.data)
        cameras.append(self.scene(), self.data)
        for name, value in model_before.items():
            np.testing.assert_array_equal(getattr(self.model, name), value, err_msg=name)
        for name, value in data_before.items():
            np.testing.assert_array_equal(getattr(self.data, name), value, err_msg=name)
        self.assertEqual(self.data.time, time_before)

    def test_sensor_render_resets_display_geometry_and_keeps_detection(self):
        from fixed_sensing import segments
        import tray_vision
        from visual_loading import capture

        cameras = CameraModels(self.model)
        with mj.Renderer(self.model, height=480, width=640) as renderer:
            rgb_before, depth_before = capture(renderer, self.data, "pharmacy_camera")
            cameras.append(renderer.scene, self.data, exclude="pharmacy_camera")
            rgb_after, depth_after = capture(renderer, self.data, "pharmacy_camera")
            np.testing.assert_array_equal(rgb_after, rgb_before)
            np.testing.assert_array_equal(depth_after, depth_before)
            top = self.model.camera("pharmacy_camera")
            found = segments(depth_after, top.pos.copy(), float(top.fovy[0]))
            self.assertEqual(len(found), 5)

            rgb, depth = capture(renderer, self.data, tray_vision.FIXED)
            observation, _ = tray_vision.localize(rgb, depth, tray_vision.FIXED)
            self.assertTrue(observation["ok"], observation["reason"])
            self.assertGreaterEqual(len(observation["ids"]), 2)
            error_m = np.linalg.norm(np.asarray(observation["floor_world_m"])
                                     - self.data.body("basket").xpos)
            self.assertLessEqual(error_m, .002)


if __name__ == "__main__":
    unittest.main(verbosity=2)
