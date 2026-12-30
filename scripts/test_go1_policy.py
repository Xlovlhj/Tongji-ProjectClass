"""Offline integration tests for the pinned Go1 joystick network."""
import math
from pathlib import Path
import unittest

from run_pick_place import use_project_environment
if __name__ == "__main__":
    use_project_environment()

import cv2
import mujoco as mj
import numpy as np

import dispensary
import dual_mission
import go1
import go1_policy as policy


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.net = policy.load_network()

    def setUp(self):
        self.m = dual_mission.build(101, 2, with_ward=False)
        self.d = dispensary.reset(self.m, 101, distractors=2)
        self.old_limits = self.m.actuator_forcerange.copy()
        self.g = policy.PretrainedGait(self.m, self.d, self.net)

    def test_bad_weights_fail_before_inference(self):
        with self.assertRaisesRegex(ValueError, "校验失败"):
            policy.load_network(Path(__file__))
        with self.assertRaisesRegex(ValueError, "无法读取"):
            policy.load_network(Path(__file__).with_suffix(".missing"))
        with self.assertRaises(ValueError):
            self.g.apply(float("inf"), .2)
        with self.assertRaises(ValueError):
            policy.predict(self.net, np.full((1, 48), np.nan, np.float32))

    def test_observation_uses_local_sensors_and_named_leg_joints(self):
        g, d = self.g, self.d
        self.assertEqual(g.stride, 10)
        obs = g.observation()[0]
        self.assertEqual(obs.dtype, np.float32)
        for i, name in enumerate(go1.MOTORS):
            self.assertEqual(g.motors[i], self.m.actuator(name).id)
            self.assertAlmostEqual(obs[9+i], d.joint(name+"_joint").qpos[0]-policy.HOME[i])
            self.assertAlmostEqual(obs[21+i], d.joint(name+"_joint").qvel[0])
        gyro = d.sensor("local_gyro").data
        np.testing.assert_allclose(obs[:3], d.sensor("local_speed").data+np.cross(gyro, policy.IMU_OFFSET))
        np.testing.assert_allclose(obs[3:6], gyro)
        np.testing.assert_allclose(obs[6:9], -d.body("go1_trunk").xmat[6:9])
        np.testing.assert_array_equal(obs[33:], 0.)

    def test_policy_drives_only_servos_with_action_memory(self):
        g, d = self.g, self.d
        fields = (d.qpos, d.qvel, d.qfrc_applied, d.xfrc_applied)
        snapshots = [x.copy() for x in fields]
        ctrl = d.ctrl.copy()
        g.apply(.4, .2)
        self.assertEqual(set(np.flatnonzero(d.ctrl != ctrl)), set(g.motors))
        for field, snapshot in zip(fields, snapshots):
            np.testing.assert_array_equal(field, snapshot)
        np.testing.assert_array_equal(self.m.actuator_forcerange, self.old_limits)
        np.testing.assert_allclose(d.ctrl[g.motors], policy.HOME + .5*g.last_action)
        np.testing.assert_array_equal(g.observation()[0, 33:45], g.last_action)
        target = g.targets.copy()
        for _ in range(g.stride-1):
            g.apply(0., 0.)
            np.testing.assert_array_equal(g.targets, target)
        self.assertEqual(g.metadata["inferences"], 1)
        g.apply(0., 0.)
        self.assertEqual(g.metadata["inferences"], 2)
        np.testing.assert_array_equal(g.observation()[0, -3:], 0.)

    def test_joystick_target_is_continuous_through_old_thresholds(self):
        target = policy.joystick_target
        self.assertEqual(target(0., 0.), (0., 0.))
        self.assertEqual(target(-.2, 0.), (0., 0.))
        self.assertEqual(target(1., 1.), target(.4, .7))
        self.assertAlmostEqual(target(.4, .7)[0], .4)
        self.assertAlmostEqual(target(.4, .7)[1], .945)
        v = [target(x, 0.)[0] for x in np.linspace(0., .4, 401)]
        w = [target(0., x)[1] for x in np.linspace(-.7, .7, 1401)]
        for series in (v, w):
            self.assertTrue((np.diff(series) > 0.).all())
            self.assertLess(np.max(np.diff(series)), .007)
        # Beginning to walk must not switch off turn assistance in one frame.
        for x, y in ((0., .5), (.06, .5), (0., .25), (.06, -.25)):
            np.testing.assert_allclose(target(x, y), target(x+1e-7, y+1e-7), atol=1e-5)

    def test_ramp_braking_and_direction_reversal_at_policy_frequency(self):
        g = self.g
        previous = (0., 0.)
        for request, frames in [((.4, .7), 25), ((.1, -.7), 35), ((0., 0.), 20)]:
            for i in range(frames):
                for _ in range(g.stride):
                    g.apply(*request)
                v, w = g.forward_cmd, g.yaw_cmd
                self.assertLessEqual(v - previous[0], .017 + 1e-10)
                self.assertGreaterEqual(v - previous[0], -.025 - 1e-10)
                self.assertLessEqual(abs(w - previous[1]), .060 + 1e-10)
                if i == 0:
                    self.assertNotEqual(v, policy.joystick_target(*request)[0])
                np.testing.assert_allclose(g.observation()[0, -3:], [v, 0., w])
                previous = v, w
            np.testing.assert_allclose(previous, policy.joystick_target(*request))
        self.assertEqual(previous, (0., 0.))

    def test_localization_hold_bypasses_normal_braking_and_restarts_from_rest(self):
        g = self.g
        for _ in range(25*g.stride):
            g.apply(.4, .7)
        for _ in range(g.stride):
            g.apply(0., 0., protective_stop=True)
        np.testing.assert_array_equal(g.observation()[0, -3:], 0.)
        g.apply(.4, .7)
        np.testing.assert_allclose(g.observation()[0, -3:], [.017, 0., .06])

    def test_walk_turn_and_brake_on_flat_ground(self):
        g, d, m = self.g, self.d, self.m
        body = d.body("go1_trunk")
        x = float(body.xpos[0])
        feet = sorted(go1.foot_ids(m))
        peak = np.zeros(4)
        for duration, v, w in [(2., .34, 0.), (1.5, 0., .65), (2., 0., 0.)]:
            for _ in range(round(duration/m.opt.timestep)):
                g.apply(v,w)
                mj.mj_step(m,d)
                mj.mj_forward(m,d)
                peak = np.maximum(peak, d.geom_xpos[feet, 2]-m.geom_size[feet, 0])
                self.assertGreater(body.xmat[8], math.cos(math.radians(12)))
        self.assertTrue((peak>.01).all())
        self.assertGreater(body.xpos[0]-x, .35)
        self.assertGreater(math.atan2(body.xmat[3],body.xmat[0]), .25)
        self.assertLess(np.linalg.norm(g.speed), .04)
        self.assertLess(np.linalg.norm(g.gyro), .1)


if __name__ == "__main__":
    unittest.main()
