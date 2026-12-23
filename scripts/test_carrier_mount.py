"""Check rigid cargo-camera installation and physical basket supports."""
import math
import unittest

from run_pick_place import use_project_environment

if __name__ == "__main__":
    use_project_environment()

import mujoco as mj
import numpy as np

import dispensary
from carrier_mount import CARGO_EYE, CARGO_ROTATION, CARGO_FOVY, LIDAR_X, LIDAR_Z
from hospital import layout
from run_handoff import make_model


class CarrierMountTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = make_model(101, "normal", {"navigation": "slam"}, layout(101), sorting=2)

    def test_sensor_camera_is_rigid_on_trunk_and_independent_of_basket_offset(self):
        model = self.model
        data = dispensary.reset(model, 101, distractors=2)
        cam = model.camera("basket_camera")
        self.assertEqual(int(cam.bodyid[0]), model.body("go1_trunk").id)
        self.assertEqual(float(cam.fovy[0]), CARGO_FOVY)
        original = data.cam_xpos[cam.id].copy()
        tray = model.body("basket")
        saved = tray.pos.copy()
        try:
            tray.pos[:] += [.015, -.012, .006]
            mj.mj_forward(model, data)
            np.testing.assert_allclose(data.cam_xpos[cam.id], original, atol=1e-12)
        finally:
            tray.pos[:] = saved
        for yaw in (0., .5, -1.):
            data.joint("go1_free").qpos[:3] = [.7, -.4, .32]
            data.joint("go1_free").qpos[3:] = [math.cos(yaw/2), 0., 0., math.sin(yaw/2)]
            mj.mj_forward(model, data)
            body = data.body("go1_trunk")
            axes = body.xmat.reshape(3, 3)
            np.testing.assert_allclose(data.cam_xpos[cam.id], body.xpos+axes@CARGO_EYE, atol=1e-12)
            np.testing.assert_allclose(data.cam_xmat[cam.id].reshape(3, 3), axes@CARGO_ROTATION,
                                       atol=1e-12)

    def test_actual_camera_and_radar_have_mass_collision_and_no_new_joints(self):
        model = self.model
        for name in ("cargo_sensor", "carrier_lidar_mount"):
            body = model.body(name)
            self.assertEqual(int(body.jntnum[0]), 0)
            self.assertGreater(float(body.mass[0]), 0.)
            self.assertLess(float(body.mass[0]), .10)
            self.assertEqual(int(model.body_weldid[body.id]), model.body("go1_trunk").id)
        for name in ("cargo_camera_shell", "cargo_camera_lens", "cargo_camera_post",
                     "cargo_camera_yoke", "lidar_mast", "lidar_scanner"):
            geom = model.geom(name)
            self.assertEqual(int(geom.contype[0]), 1)
            self.assertEqual(int(geom.conaffinity[0]), 1)
        np.testing.assert_allclose(model.site("laser_sensor").pos, [LIDAR_X, 0., LIDAR_Z])
        names = [model.geom(i).name for i in range(model.ngeom)]
        self.assertEqual(names.count("lidar_scanner"), 1)

    def test_supports_span_the_gap_and_stay_under_the_floor(self):
        model = self.model
        rack = model.geom("rack")
        floor = model.geom("basket_floor")
        rack_bottom = float(rack.pos[2]-rack.size[2])
        floor_bottom = float(floor.pos[2]-floor.size[2])
        basket_z = float(model.body("basket").pos[2])
        for side in (-1, 1):
            rail = model.geom(f"basket_support_rail_{side}")
            rail_bottom = float(rail.pos[2]-rail.size[2])
            rail_top = float(rail.pos[2]+rail.size[2])
            self.assertLess(rail_bottom+basket_z, .057)  # enters the physical trunk back
            self.assertGreater(rail_top, rack_bottom)  # overlaps rack underside
            self.assertLess(rail_top, floor_bottom)  # cannot touch seated payload
            self.assertEqual(int(rail.contype[0]), 1)
            self.assertEqual(int(rail.conaffinity[0]), 1)


if __name__ == "__main__":
    unittest.main()
