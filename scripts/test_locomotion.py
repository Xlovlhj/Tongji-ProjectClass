"""Physical gait regression, independent of the planner and loading routine."""

import math
import unittest

import mujoco
import numpy as np

from handoff_station import handoff_spec, reset
from locomotion import LEGS, Locomotion, add_lateral_hips


class LocomotionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = handoff_spec()
        add_lateral_hips(spec)
        cls.model = spec.compile()

    def setUp(self):
        self.data = reset(self.model, 101, arrival_speed=0.)
        self.controller = Locomotion(self.model, self.data)

    def test_command_only_drives_leg_hinges(self):
        data = self.data
        protected = (data.qpos, data.qvel, data.ctrl, data.xfrc_applied)
        snapshots = [a.copy() for a in protected]
        self.controller.apply(.3, .75)
        for field, old in zip(protected, snapshots):
            np.testing.assert_array_equal(field, old)
        actuated = set(np.flatnonzero(data.qfrc_applied))
        expected = {int(self.model.joint(prefix + leg).dofadr[0])
                    for prefix in ("hip_roll", "hip_hinge", "knee_hinge") for leg in LEGS}
        self.assertEqual(actuated, expected)
        with self.assertRaises(ValueError):
            self.controller.apply(float("nan"), 0.)

    def test_walk_brake_and_turn_with_free_payload(self):
        data = self.data
        basket = data.body("basket")
        carrier = data.body("carrier")
        cargo = data.geom("box_blue_geom")
        feet = [data.geom("toe" + leg) for leg in LEGS]
        # Unit-test initial condition only. The delivery runner loads via the arm.
        carton = data.joint("box_blue_joint")
        carton.qpos[:3] = basket.xpos + [0., 0., .021]
        carton.qpos[3:] = [1., 0., 0., 0.]
        mujoco.mj_step(self.model, data, nstep=300)
        start = carrier.xpos.copy()
        peak_lift = np.zeros(4)

        def command(v, w, seconds):
            for _ in range(round(seconds / self.model.opt.timestep)):
                self.controller.apply(v, w)
                mujoco.mj_step(self.model, data)
                relative = basket.xmat.reshape(3, 3).T @ (cargo.xpos - basket.xpos)
                self.assertLess(np.linalg.norm(relative[:2]), .015)
                self.assertAlmostEqual(relative[2], .020, delta=.002)
                self.assertGreater(carrier.xmat[8], math.cos(math.radians(4)))
                for i, foot in enumerate(feet):
                    peak_lift[i] = max(peak_lift[i], foot.xpos[2] - .016)

        def brake():
            command(0., 0., 1.)
            self.assertLess(np.linalg.norm(data.joint("carrier_free").qvel), .01)
            self.assertTrue(all(foot.xpos[2] <= .016 for foot in feet))
            return math.atan2(carrier.xmat[3], carrier.xmat[0])

        command(.30, 0., 2.)
        self.assertAlmostEqual(brake(), 0., delta=.05)
        self.assertAlmostEqual(carrier.xpos[0] - start[0], .60, delta=.05)
        self.assertAlmostEqual(carrier.xpos[1] - start[1], 0., delta=.02)
        self.assertTrue(np.all(peak_lift > .005))
        before_turn = carrier.xpos.copy()
        command(0., .75, 1.5)
        self.assertAlmostEqual(brake(), 1.125, delta=.25)
        command(0., -.75, 1.5)
        self.assertAlmostEqual(brake(), 0., delta=.1)
        self.assertLess(np.linalg.norm(carrier.xpos - before_turn), .10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
