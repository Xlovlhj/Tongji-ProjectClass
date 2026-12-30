"""Offline tests for two loaded Go1 carriers using a single physics clock."""
import math
import unittest

from run_pick_place import use_project_environment
if __name__ == "__main__":
    use_project_environment()

import cv2
import mujoco as mj
import numpy as np

import bottles
import dispensary
import fleet_dog
import go1_policy
import laser_slam
import station


class FleetDogTest(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)
        spec = dispensary.build_spec()
        fleet_dog.add_second_dog(spec, (1.54, -1.6))
        laser_slam.add_sensors(spec)
        self.m = m = spec.compile()
        self.d = d = mj.MjData(m)
        for name, angle in zip(station.ARM_AXES, (0., -math.pi/2, math.pi/2, -math.pi/2, -math.pi/2, 0.)):
            d.joint(name + "_joint").qpos[0] = angle
            d.actuator(name).ctrl[0] = angle
        bottles.reset_bottles(m, d, 101)
        net = go1_policy.load_network()
        self.dogs = []
        for name, pose in (("A", (*dispensary.DOCK, 0.)), ("B", (1.54, -1.6, 0.))):
            fleet_dog.set_pose(m, d, name, *pose)
            dog = fleet_dog.FleetDog(m, d, name, net)
            dog.odometry(pose)
            self.dogs.append(dog)
        mj.mj_forward(m, d)
        self.cargo = []
        self.advance(1.)

    def advance(self, seconds, wait=False):
        for _ in range(round(seconds / self.m.opt.timestep)):
            for dog in self.dogs:
                dog.step()
            mj.mj_step(self.m, self.d)
            mj.mj_forward(self.m, self.d)
            for basket, bottle in self.cargo:
                local = basket.xmat.reshape(3, 3).T @ (bottle.xpos - basket.xpos)
                self.assertLess(math.hypot(*local[:2]), .03)
                self.assertLess(abs(local[2]), .025)
                self.assertGreater(basket.xmat[2::3] @ bottle.xmat[2::3], math.cos(math.radians(25)))
            if wait and all(dog.done for dog in self.dogs):
                return
        if wait:
            self.fail(f"Goal not reached: {[(d.goal, d.pose) for d in self.dogs]}")

    def test_actuator_isolation_and_reset_guard(self):
        a, b = self.dogs
        self.assertFalse(set(a.motors) & set(b.motors))
        self.assertFalse(a.feet & b.feet)
        self.assertFalse(np.shares_memory(a.local_speed, b.local_speed))
        self.assertFalse(np.shares_memory(a.local_gyro, b.local_gyro))
        for dog in self.dogs:
            scan = dog.make_slam(101, dog.odom_pose)
            self.assertEqual(scan.sensors.laser, self.m.site(dog.prefix+"laser_sensor").id)
            self.assertEqual(scan.scan(self.d)[0].size, 360)
            self.assertGreaterEqual(self.m.camera(dog.prefix+"basket_camera").id, 0)
        fields = (self.d.qpos, self.d.qvel, self.d.qfrc_applied, self.d.xfrc_applied)
        saved = [field.copy() for field in fields]
        before = self.d.ctrl.copy()
        b.goto(3., -1.6)
        b.step()
        self.assertEqual(set(np.flatnonzero(self.d.ctrl != before)), set(b.motors))
        for field, original in zip(fields, saved):
            np.testing.assert_array_equal(field, original)
        with self.assertRaises(ValueError):
            fleet_dog.set_pose(self.m, self.d, "B", 1., 2., 0.)
        with self.assertRaises(ValueError):
            a.goto(math.nan, 0.)

    def test_loaded_pause_resume_reverse_and_heading(self):
        # Preload two free bottles for the motion-only fixture, with no attachment.
        for dog, color in zip(self.dogs, ("red", "blue")):
            basket = self.d.body(dog.prefix+"basket")
            joint = self.d.joint("box_"+color+"_joint")
            joint.qpos[:3] = basket.xpos + basket.xmat.reshape(3, 3) @ (0., 0., .001)
            joint.qpos[3:] = basket.xquat
            joint.qvel[:] = 0.
            self.cargo.append((basket, self.d.body("box_"+color)))
        self.advance(.8)
        a, b = self.dogs
        a.goto(1.54, .02, 0.)
        b.goto(2.94, -1.10, math.pi/2)
        self.advance(.9)
        self.assertGreater(min(a.inferences, b.inferences), 0)
        b_start = b.pose[0]
        a.pause()
        self.advance(.5)
        a_start = a.pose[:2]
        self.advance(.5)
        self.assertLess(math.dist(a.pose[:2], a_start), .015)
        self.assertGreater(b.pose[0]-b_start, .15)
        a.resume()
        self.advance(14., wait=True)
        self.check_goals()
        a.goto(*dispensary.DOCK, yaw=0., reverse=True)
        b.goto(2.94, -2.5, math.pi/2, reverse=True)
        self.advance(12., wait=True)
        self.check_goals()
        self.assertTrue(dispensary.dock_sample(self.m, self.d)["docked"])

    def check_goals(self):
        for dog in self.dogs:
            self.assertLess(math.dist(dog.pose[:2], dog.goal[:2]), .018)
            self.assertLess(abs(math.remainder(dog.pose[2]-dog.goal[2], math.tau)), .06)
            self.assertLess(math.dist(dog.pose[:2], dog.odom_pose[:2]), .005)
            self.assertLess(dog.speed, .025)
            self.assertLess(dog.omega, .08)


if __name__ == "__main__":
    unittest.main()
