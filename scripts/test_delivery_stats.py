"""Check denominators in batches with blocked or failed rounds."""

from pathlib import Path
import unittest

from delivery_stats import expected, paired_tray_xy, row_for, summarize
from run_pick_place import ROOT


def trial(sent, success, duration):
    return dict(vision_attempted=True, grasp_attempted=True, vision_ok=True, grasp_ok=True,
                loading_ok=True, departed=sent, navigation_ok=success, passed=success,
                handoff_s=10., sim_duration_s=duration, navigation_s=duration - 10., travel_m=None,
                planned_length_m=None, vision_mm=None, stop_error_mm=None, max_shift_mm=None,
                max_tilt_deg=None, automatic_retries=0, manual_interventions=0)


class DeliveryStatistics(unittest.TestCase):
    def test_wrist_occlusion_must_stop_before_lowering(self):
        folder = ROOT / "output/delivery/test"
        arm = dict(lift_verified=True, released=False, stages=[dict(name="wrist_measurement")])
        views = dict(tray_initial=dict(ok=True), tray_recheck=dict(ok=True), tray_wrist=dict(ok=False))
        result = dict(scenario="wrist-covered", passed=False, failure="WRIST_CAMERA_MARKERS_MISSING",
                      arm=arm, tray_views=views, released=False, motion_commanded=False,
                      departed=False, navigation_inbox=[])
        self.assertTrue(expected(result, folder))
        arm["stages"].append(dict(name="lower"))
        self.assertFalse(expected(result, folder))
        arm["stages"].pop()
        views["tray_wrist"]["floor_world_m"] = [0, 0, 0]
        self.assertFalse(expected(result, folder))

    def test_camera_pairs_are_counted_per_seed(self):
        rows = [dict(seed=s, tray_recheck_xy_mm=a, tray_wrist_xy_mm=b)
                for s, a, b in [(1, 3, 1), (1, 2, 2), (2, 1, 2), (3, 1, None)]]
        pairs = paired_tray_xy(rows)
        self.assertEqual((pairs["n"], pairs["matched_trials"]), (2, 3))
        self.assertEqual((pairs["wrist_wins"], pairs["recheck_wins"]), (1, 1))
        self.assertEqual(pairs["paired_t"], 0.)

    def test_no_departures_has_no_conditional_rate(self):
        stats = summarize([trial(False, False, 10.)])
        self.assertIsNone(stats["navigation_departed"]["rate"])
        self.assertEqual(stats["navigation_all"]["rate"], 0.)
        self.assertEqual(stats["successful_duration_s"], {"n": 0})
        self.assertEqual(stats["never_departed"], 1)

    def test_navigation_has_two_denominators(self):
        stats = summarize([trial(False, False, 10.), trial(True, True, 25.), trial(True, False, 19.)])
        self.assertEqual(stats["navigation_departed"]["rate"], .5)
        self.assertEqual(stats["navigation_all"]["rate"], 1/3)
        self.assertEqual(stats["delivery"]["rate"], 1/3)
        self.assertEqual(stats["successful_duration_s"]["mean"], 25.)
        self.assertEqual(stats["metrics"]["sim_duration_s"]["mean"], 18.)

    def test_runtime_abort_keeps_its_slot(self):
        row = row_for(dict(scenario="normal", passed=False, departed=True, failure="RUNTIME_ERROR",
                           first_failure={"stage": "runtime"}), ROOT / Path("output/delivery/test"))
        self.assertFalse(row["expected"])
        self.assertEqual(row["failure_stage"], "runtime")
        self.assertIsNone(row["max_shift_mm"])


if __name__ == "__main__":
    unittest.main()
