"""Exercise the physical Go1 sensors and scan matching without a renderer."""

import math
from types import SimpleNamespace
import unittest

from run_pick_place import use_project_environment

if __name__ == "__main__":
    use_project_environment()

import mujoco as mj
import numpy as np

import dispensary
import go1
import hospital
import laser_slam as laser


class LaserTests(unittest.TestCase):
    seed = 4601
    initial = (*dispensary.DOCK, 0.)

    @classmethod
    def setUpClass(cls):
        spec = dispensary.build_spec()
        hospital.add_hospital(spec, hospital.layout(cls.seed), .22)
        laser.add_sensors(spec)
        cls.model = spec.compile()

    def setUp(self):
        self.data = dispensary.reset(self.model, self.seed)
        self.slam = laser.LaserSlam(self.model, self.seed, self.initial)

    def test_ray_geometry_and_seed(self):
        for i in np.flatnonzero(self.model.geom_group == 0):
            geom = self.model.geom(i)
            self.assertTrue(geom.name.startswith("ward_"))
            self.assertNotEqual(geom.type[0], mj.mjtGeom.mjGEOM_PLANE)
        angles, ranges, hits = self.slam.scan(self.data)
        self.assertFalse(self.slam.matched)
        self.assertEqual(self.slam.pose, self.initial)
        self.assertEqual(angles.shape, (360,))
        self.assertAlmostEqual(angles[90], math.pi/2)
        self.assertTrue(0 < hits.sum() < len(hits))
        self.assertTrue((ranges[~hits] == laser.MAX_RANGE).all())
        # Scanning forward through the doorway sees the first bend at x=4 m.
        self.assertAlmostEqual(ranges[0], 4.-self.slam.origin[0], delta=.035)
        again = laser.LaserSlam(self.model, self.seed, self.initial)
        np.testing.assert_array_equal(ranges, again.scan(self.data)[1])
        other = laser.LaserSlam(self.model, self.seed+1, self.initial)
        self.assertFalse(np.array_equal(ranges, other.scan(self.data)[1]))

    def test_map_frame_comes_from_prior(self):
        # Same physical scene, arbitrary reference frame. Six scans must not
        # pull this estimate to the simulator's global origin or heading.
        initial = (-5.5, 4., math.pi/2)
        shifted = laser.LaserSlam(self.model, self.seed, initial)
        for _ in range(6):
            a = self.slam.scan(self.data)
            b = shifted.scan(self.data)
            np.testing.assert_array_equal(a[1], b[1])
        self.assertTrue(shifted.matched)
        np.testing.assert_allclose(shifted.pose, initial, atol=.003)
        np.testing.assert_allclose(shifted.origin, (-5.5, 4.+laser.MOUNT_X), atol=.003)

    def test_prediction_uses_only_local_sensors(self):
        packet = SimpleNamespace(sensordata=np.zeros(self.model.nsensordata))
        packet.sensordata[self.model.sensor("local_speed").adr[0]] = .3
        slam = laser.LaserSlam(self.model, self.seed, (0., 0., math.pi/2))
        for _ in range(500):
            slam.predict(packet, .002)
        self.assertEqual(slam.pose, slam.odom_pose)
        np.testing.assert_allclose(slam.pose, (0., .3, math.pi/2), atol=.01)

    def test_walk_and_correct_accumulated_drift(self):
        gait = go1.Gait(self.model, self.data)
        self.slam.scan(self.data)
        initial_points = len(self.slam.points)
        dt = self.model.opt.timestep
        stride = round(laser.SCAN_PERIOD / dt)
        for tick in range(50 * stride):
            gait.apply(.32, .0 if tick < 40*stride else .55)
            mj.mj_step(self.model, self.data)
            self.slam.predict(self.data, dt)
            if (tick+1) % stride == 0:
                self.slam.scan(self.data)
                self.assertTrue(self.slam.matched)
        self.assertGreater(len(self.slam.points), initial_points)
        # Ground truth is available only here, after the last estimate.
        body = self.data.body("go1_trunk")
        yaw = math.atan2(body.xmat[3], body.xmat[0])
        self.assertGreater(body.xpos[0], 1.85)
        self.assertGreater(yaw, .4)
        self.assertLess(math.dist(self.slam.pose[:2], body.xpos[:2]), .025)
        self.assertLess(abs(self.slam.pose[2]-yaw), .003)
        self.assertGreater(abs(self.slam.odom_pose[2]-yaw), .007)

    def test_scan_dropout_does_not_change_pose_or_map(self):
        self.slam.scan(self.data)
        self.slam.scan(self.data)
        self.assertTrue(self.slam.matched)
        points = self.slam.points.copy()
        pose = self.slam.pose
        empty = np.full(laser.BEAMS, laser.MAX_RANGE), np.zeros(laser.BEAMS, bool)
        self.slam.sensors = SimpleNamespace(scan=lambda data: empty)
        self.slam.scan(None)
        self.assertFalse(self.slam.matched)
        self.assertEqual(self.slam.pose, pose)
        np.testing.assert_array_equal(self.slam.points, points)


if __name__ == "__main__":
    unittest.main(verbosity=2)
