"""Exercise the handoff protocol using only the Python standard library."""

import unittest

from handoff import HandoffGate


def frame(stamp, *, target="blue", round_id="round-a", center=(0.01, 0.0), ok=True, reason="ok"):
    return {"stamp_s": stamp, "round_id": round_id, "ok": ok, "reason": reason,
            "label": target, "center_basket_xy_m": center}


def new_gate(round_id="round-a"):
    return HandoffGate(round_id, "blue", "BED_02")


def parked_gate(round_id="round-a"):
    gate = new_gate(round_id)
    for now in (0, .1, .2, .3, .4):
        gate.update(now, dock_ok=True)
    return gate


def inspect(gate, now, sample=None, *, arm_clear=True, arm_status="done", dock_ok=True):
    return gate.update(now, dock_ok=dock_ok, arm_clear=arm_clear, arm_status=arm_status, observation=sample)


class HandoffTests(unittest.TestCase):
    def test_dispatch_once_only_to_requested_bed_after_observation_span(self):
        gate = parked_gate()
        self.assertEqual(gate.state, "LOADING")
        for t in (.50, .62):
            self.assertIsNone(inspect(gate, t, frame(t)))
        command = inspect(gate, .76, frame(.76))
        self.assertEqual((command["command"], command["round_id"], command["target"], command["bed"]),
                         ("navigate", "round-a", "blue", "BED_02"))
        self.assertEqual(gate.receipt()["confirmed_frames"], 3)
        self.assertIsNone(inspect(gate, .90, frame(.90)))
        self.assertEqual(len(gate.receipt()["commands"]), 1)
        command["bed"] = "BED_01"
        self.assertEqual(gate.receipt()["commands"][0]["bed"], "BED_02")

    def test_brief_good_pose_and_missing_dock_samples_restart_hold(self):
        gate = new_gate()
        for t, good in [(0, True), (.1, True), (.2, False), (.3, True), (.50, True)]:
            gate.update(t, dock_ok=good)
        self.assertEqual(gate.state, "WAIT_DOCK")
        gate.update(.85, dock_ok=True)
        self.assertEqual(gate.last_rejection, "DOCK_SAMPLE_GAP")
        for t in (1.0, 1.20, 1.25):
            gate.update(t, dock_ok=True)
        self.assertEqual(gate.state, "LOADING")
        self.assertAlmostEqual(gate.receipt()["dock_hold_started_sim_s"], .85)

    def test_arm_cannot_start_in_wait_dock(self):
        gate = new_gate()
        gate.update(0, dock_ok=True, arm_status="running")
        self.assertEqual(gate.failure_reason, "ARM_STARTED_BEFORE_DOCK")

    def test_losing_dock_during_loading_or_confirmation_is_terminal(self):
        for state in ("LOADING", "VERIFY"):
            with self.subTest(state=state):
                gate = parked_gate()
                if state == "VERIFY":
                    inspect(gate, .50, frame(.50))
                self.assertEqual(gate.state, state)
                inspect(gate, .55, frame(.55), dock_ok=False)
                self.assertEqual(gate.failure_reason, "CARRIER_LOST_DOCK")
                self.assertIsNone(inspect(gate, .70, frame(.70)))
                self.assertEqual(gate.receipt()["commands"], [])

    def test_frame_time_must_be_finite_fresh_and_captured_after_clearance(self):
        gate = parked_gate()
        inspect(gate, .50, arm_clear=False)
        inspect(gate, .65, frame(.64))
        self.assertEqual(gate.last_rejection, "STALE_OR_OUT_OF_WINDOW_FRAME")
        inspect(gate, .75, frame(float("nan")))
        self.assertEqual(gate.last_rejection, "INVALID_FRAME_TIME")
        for t, stamp in ((.85, .89), (.96, .65)):
            inspect(gate, t, frame(stamp))
            self.assertEqual(gate.last_rejection, "STALE_OR_OUT_OF_WINDOW_FRAME")
        self.assertEqual(gate.confirmed_frames, 0)

    def test_duplicate_or_out_of_order_frames_cannot_complete_confirmation(self):
        for stamp in (.65, .61):
            gate = parked_gate()
            inspect(gate, .50, frame(.50))
            inspect(gate, .65, frame(.65))
            self.assertIsNone(inspect(gate, .76, frame(stamp)))
            self.assertEqual(gate.last_rejection, "REPEATED_OR_REORDERED_FRAME")
            for t in (.80, .93):
                self.assertIsNone(inspect(gate, t, frame(t)))
            self.assertIsNotNone(inspect(gate, 1.06, frame(1.06)))

    def test_observation_gap_requires_three_new_samples(self):
        gate = parked_gate()
        inspect(gate, .50, frame(.50))
        inspect(gate, .64, frame(.64))
        for t in (.74, .80, .88):
            inspect(gate, t)
        self.assertEqual(gate.last_rejection, "FRAME_GAP")
        self.assertEqual(gate.confirmed_frames, 0)
        inspect(gate, .90, frame(.90))
        self.assertEqual(gate.confirmed_frames, 1)

    def test_arm_reentering_clearance_space_restarts_confirmation(self):
        gate = parked_gate()
        inspect(gate, .50, frame(.50))
        inspect(gate, .64, frame(.64))
        inspect(gate, .71, frame(.71), arm_clear=False)
        self.assertEqual(gate.last_rejection, "ARM_NOT_CLEAR")
        self.assertIsNone(inspect(gate, .78, frame(.72)))
        self.assertEqual(gate.confirmed_frames, 0)
        for t in (.82, .95):
            self.assertIsNone(inspect(gate, t, frame(t)))
        self.assertIsNotNone(inspect(gate, 1.08, frame(1.08)))

    def test_verification_needs_continuous_arm_completion_status(self):
        for status, expected in (("idle", "ARM_COMPLETION_LOST"), ("running", "ARM_RESTARTED_DURING_VERIFICATION")):
            gate = parked_gate()
            inspect(gate, .50, frame(.50))
            self.assertIsNone(inspect(gate, .64, frame(.64), arm_status=status))
            self.assertEqual(gate.failure_reason, expected)

    def test_recent_blocker_survives_verification_timeout(self):
        for reason, clear in (("empty", True), ("wrong_box", True), ("on_rim", True), ("ARM_NOT_CLEAR", False)):
            gate = parked_gate()
            for i in range(32):
                t = .50 + .10 * i
                inspect(gate, t, frame(t, ok=False, reason=reason), arm_clear=clear)
            self.assertEqual(gate.failure_reason, "VERIFY_TIMEOUT")
            self.assertEqual(gate.last_rejection, reason)
            self.assertEqual(gate.receipt()["commands"], [])

    def test_verify_validates_target_identity_and_physical_stability(self):
        gate = parked_gate()
        inspect(gate, .50, frame(.50, target="red"))
        self.assertEqual(gate.last_rejection, "WRONG_TARGET")
        inspect(gate, .58, frame(.58, center=(float("nan"), 0)))
        self.assertEqual(gate.last_rejection, "MISSING_VISUAL_CENTER")
        inspect(gate, .64, frame(.64))
        inspect(gate, .78, frame(.78))
        self.assertIsNone(inspect(gate, .90, frame(.90, center=(.03, .01))))
        self.assertEqual(gate.last_rejection, "BOX_MOVING")
        self.assertEqual(gate.confirmed_frames, 1)

    def test_prior_round_frames_do_not_count_after_reset(self):
        first = parked_gate()
        for t in (.50, .64, .78):
            inspect(first, t, frame(t))
        second = parked_gate("round-b")
        for t in (.50, .64, .78):
            self.assertIsNone(inspect(second, t, frame(t)))
        self.assertEqual(second.last_rejection, "FRAME_ROUND_MISMATCH")
        self.assertEqual(second.receipt()["commands"], [])
        for t in (.82, .95, 1.08):
            command = inspect(second, t, frame(t, round_id="round-b"))
        self.assertEqual(command["round_id"], "round-b")

    def test_missing_telemetry_aborts_arm_operation(self):
        gate = parked_gate()
        gate.update(.72, dock_ok=True, arm_status="running")
        self.assertEqual(gate.failure_reason, "STATE_SAMPLE_GAP")

    def test_deadlines_and_arm_failure_cannot_emit(self):
        waiting = new_gate()
        waiting.update(0, dock_ok=False)
        waiting.update(6, dock_ok=False)
        self.assertEqual(waiting.failure_reason, "DOCK_TIMEOUT")
        loading = parked_gate()
        loading.update(31, dock_ok=True, arm_status="running")
        self.assertEqual(loading.failure_reason, "LOAD_TIMEOUT")
        failed_arm = parked_gate()
        failed_arm.update(.50, dock_ok=True, arm_status="failed", arm_error="TEST_LIFT_FAILED")
        self.assertEqual(failed_arm.failure_reason, "TEST_LIFT_FAILED")


if __name__ == "__main__":
    unittest.main(verbosity=2)
