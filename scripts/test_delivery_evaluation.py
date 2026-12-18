"""Physical fixtures for the independent bedside and in-transit checks."""

import json
import math
import unittest

if __name__ == "__main__":
    from run_pick_place import use_project_environment
    use_project_environment()

import mujoco
import numpy as np

import handoff_station
from delivery_evaluation import DeliveryAudit, HOLD_S


class DeliveryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = handoff_station.build_model()
        cls.goals = {"BED_01": (.37, .16), "BED_02": (1.50, .16)}

    def setUp(self):
        self.data = handoff_station.reset(self.model, 101, arrival_speed=0.)
        self.put("blue")
        mujoco.mj_step(self.model, self.data, nstep=150)
        mujoco.mj_forward(self.model, self.data)
        self.audit = DeliveryAudit(self.model, "blue", "BED_01", self.goals)

    def put(self, color, x=0., y=0., z=.020, yaw=0.):
        # Perturbations here are test fixtures only. The auditor never writes a pose.
        basket = self.data.body("basket")
        joint = self.data.joint(f"box_{color}_joint")
        joint.qpos[:3] = basket.xpos + basket.xmat.reshape(3, 3) @ [x, y, z]
        quat = np.array([math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)])
        mujoco.mju_mulQuat(joint.qpos[3:], basket.xquat, quat)
        joint.qvel[:] = 0.
        mujoco.mj_forward(self.model, self.data)

    def advance(self, seconds):
        for _ in range(round(seconds / self.model.opt.timestep)):
            mujoco.mj_step(self.model, self.data)
            self.audit.update(self.data)

    def tearDown(self):
        json.dumps(self.audit.report(), allow_nan=False)

    def test_still_in_zone_requires_full_hold(self):
        original = self.data.qpos.copy()
        self.audit.update(self.data)
        np.testing.assert_array_equal(original, self.data.qpos)
        self.advance(HOLD_S - self.model.opt.timestep)
        self.assertFalse(self.audit.passed)
        self.advance(self.model.opt.timestep)
        self.assertTrue(self.audit.passed)
        result = self.audit.report()
        self.assertEqual(result["actual_bed"], "BED_01")
        self.assertFalse(result["collision"])
        self.assertFalse(result["cargo_lost"])

    def test_stop_at_other_bed(self):
        self.audit = DeliveryAudit(self.model, "blue", "BED_02", self.goals)
        self.audit.update(self.data)
        self.advance(HOLD_S)
        self.assertEqual(self.audit.failure, "WRONG_BED")
        self.assertEqual(self.audit.report()["actual_bed"], "BED_01")

    def test_velocity_breaks_hold_even_inside_zone(self):
        self.audit.update(self.data)
        for axis in (0, 5):
            self.advance(.45)
            self.assertGreater(self.audit.report()["hold_s"], .40)
            self.data.joint("carrier_free").qvel[axis] = .25
            self.audit.update(self.data)
            self.data.joint("carrier_free").qvel[axis] = 0.
            self.assertEqual(self.audit.report()["hold_s"], 0.)
        self.advance(.5)
        self.assertFalse(self.audit.passed)

    def test_wrong_load(self):
        self.audit = DeliveryAudit(self.model, "red", "BED_01", self.goals)
        self.audit.update(self.data)
        self.assertEqual(self.audit.failure, "WRONG_CARGO")
        self.assertEqual(self.audit.report()["extra_boxes"], ["blue"])

    def test_duplicate_cargo(self):
        self.put("blue", y=-.033, z=.0199)
        self.put("red", y=.033, z=.0199)
        self.audit.update(self.data)
        self.assertEqual(self.audit.failure, "WRONG_CARGO")
        self.assertEqual(self.audit.report()["extra_boxes"], ["red"])

    def test_non_supported_load_on_dispatch(self):
        self.put("blue", z=.030)
        self.audit.update(self.data)
        self.assertEqual(self.audit.failure, "WRONG_CARGO")

    def test_in_transit_bounce_and_side_contact(self):
        self.audit.update(self.data)
        self.put("blue", z=.026)
        self.audit.update(self.data)
        self.assertFalse(self.audit.report()["on_basket_floor"])
        self.put("blue", x=.0481)
        self.audit.update(self.data)
        self.assertTrue(self.audit.report()["touching_basket_wall"])
        self.assertIsNone(self.audit.failure)

    def test_rotated_corner_crossing_is_latched(self):
        self.audit.update(self.data)
        # At this orientation y half-extent is 45 mm; the center is still inside.
        self.put("blue", y=.034, yaw=math.pi / 2)
        self.audit.update(self.data)
        self.assertEqual(self.audit.failure, "CARGO_LOST")
        evidence = self.audit.report()
        self.assertAlmostEqual(evidence["corner_margin_m"], -.004)
        self.put("blue")
        self.advance(.8)
        self.assertEqual(evidence, self.audit.report())

    def test_drug_ground_contact(self):
        self.audit.update(self.data)
        joint = self.data.joint("box_blue_joint")
        joint.qpos[:3] = [1.2, .50, .019]
        mujoco.mj_forward(self.model, self.data)
        self.audit.update(self.data)
        self.assertEqual(self.audit.failure, "CARGO_LOST")
        self.assertTrue(self.audit.report()["touching_ground"])

    def test_carrier_worktop_contact(self):
        self.audit.update(self.data)
        for name in ("carrier_free", "box_blue_joint"):
            self.data.joint(name).qpos[1] += .10
        mujoco.mj_forward(self.model, self.data)
        self.audit.update(self.data)
        self.assertEqual(self.audit.failure, "COLLISION")
        self.assertIn("worktop", self.audit.report()["first_failure"]["contact_pair"])

    def test_only_compressed_toe_contacts_are_exempt(self):
        # Lower the whole assembly until the end of a shin also contacts the
        # plane at the toe. Then inject a contact away from that toe centre.
        for name in ("carrier_free", "box_blue_joint"):
            self.data.joint(name).qpos[2] -= .004
        mujoco.mj_forward(self.model, self.data)
        shin, floor = self.model.geom("lower_leg00").id, self.model.geom("floor").id
        contact = next(c for c in self.data.contact if set(c.geom) == {floor, shin})
        self.audit.update(self.data)
        self.assertIsNone(self.audit.failure)
        contact.pos[0] -= .025
        self.audit.update(self.data)
        self.assertEqual(self.audit.failure, "COLLISION")
        self.assertIn("lower_leg00", self.audit.report()["first_failure"]["contact_pair"])

    def test_gap_cannot_be_counted_as_hold(self):
        self.audit.update(self.data)
        mujoco.mj_step(self.model, self.data, nstep=2)
        self.audit.update(self.data)
        self.assertEqual(self.audit.failure, "AUDIT_GAP")


if __name__ == "__main__":
    unittest.main(verbosity=2)
