"""Offline wrist RGB-D / Qwen integration checks; no credentials or network."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from run_pick_place import ROOT, use_project_environment

if __name__ == "__main__":
    use_project_environment()

import cv2
import mujoco
import numpy as np

import dispensary
import visual_loading
from qwen_select import Selector


def temporary_output(test):
    root = ROOT / ".tmp"
    root.mkdir(exist_ok=True)
    folder = TemporaryDirectory(prefix="wrist-integration-", dir=root)
    test.addCleanup(folder.cleanup)
    return Path(folder.name)


def selector_for(folder):
    args = SimpleNamespace(instruction="把滴眼液送到1号床", target="blue", bed="BED_01",
                           seed=101, colors=["white"] * 3, distractors=0)
    selector = Selector(args, "offline-test-only")
    selector.output = folder
    selector.info = {}
    return selector


def candidate():
    return dict(slot=1, center_xy_m=[.03, .47], center_px=[60., 50.],
                height_m=.072, box_px=[50, 40, 20, 30], area_px=600,
                top_px=[60, 50], base_px=[60, 65])


def accepted_reply():
    return dict(items=["drops"], slot=1, medicine="drops", bed=1), 27


class SelectorWristTests(unittest.TestCase):
    def setUp(self):
        self.output = temporary_output(self)
        self.selector = selector_for(self.output)
        self.rgb = np.full((120, 160, 3), (20, 70, 140), dtype=np.uint8)
        self.depth = np.full((120, 160), .7, dtype=np.float32)
        self.pose = dict(camera="wrist_camera", origin=[0., .47, 1.],
                         rotation=np.eye(3).tolist(), fovy=65., stamp_s=2.4)

    def test_same_rgb_depth_and_calibration_supply_numbering_and_sent_image(self):
        selected = candidate()
        numbered = self.rgb.copy()
        numbered[20:40, 40:60] = (250, 200, 30)
        with patch("wrist_sensing.numbered_input", return_value=(numbered, [selected])) as number, \
                patch("qwen_select.request_once", return_value=accepted_reply()) as request, \
                patch("fixed_sensing.fixed_input", side_effect=AssertionError("fixed camera used")):
            result = self.selector.choose(self.rgb, self.depth, self.pose)
        self.assertIs(result, selected)
        self.assertEqual(number.call_count, 1)
        self.assertIs(number.call_args.args[0], self.rgb)
        self.assertIs(number.call_args.args[1], self.depth)
        self.assertIs(number.call_args.args[2], self.pose)
        self.assertIs(self.selector.input_frame, numbered)
        request.assert_called_once()
        sent = request.call_args.args[0]
        self.assertEqual((self.output / "qwen_input.jpg").read_bytes(), sent)
        ok, expected = cv2.imencode(".jpg", cv2.cvtColor(numbered, cv2.COLOR_RGB2BGR),
                                    [cv2.IMWRITE_JPEG_QUALITY, 94])
        self.assertTrue(ok)
        self.assertEqual(sent, expected.tobytes())
        record = json.loads((self.output / "qwen_decision.json").read_text())
        self.assertEqual(record["camera"], self.pose)
        self.assertEqual(record["slots_xy_m"], [selected["center_xy_m"]])
        self.assertEqual(record["status"], "ACCEPTED")
        self.assertEqual(self.selector.confirmed_label, "blue")
        self.assertIsNone(self.selector._token)

    def test_other_camera_sources_are_refused_before_numbering_or_api(self):
        for name in ("pharmacy_camera", "sorting_fixed", "basket_camera", None):
            with self.subTest(camera=name):
                selector = selector_for(self.output)
                pose = dict(self.pose, camera=name)
                with patch("wrist_sensing.numbered_input") as number, \
                        patch("qwen_select.request_once") as request:
                    self.assertIsNone(selector.choose(self.rgb, self.depth, pose))
                number.assert_not_called()
                request.assert_not_called()
                self.assertEqual(selector.status, "QWEN_WRIST_CAMERA_REQUIRED")
                self.assertIsNone(selector._token)
                record = json.loads((self.output / "qwen_decision.json").read_text())
                self.assertEqual(record["status"], selector.status)
                self.assertFalse((self.output / "qwen_input.jpg").exists())

    def test_unregistered_rgb_depth_are_refused_without_api(self):
        with patch("qwen_select.request_once") as request:
            result = self.selector.choose(self.rgb, self.depth[:-1], self.pose)
        self.assertIsNone(result)
        request.assert_not_called()
        self.assertEqual(self.selector.status, "QWEN_WRIST_VIEW_UNCLEAR")
        self.assertFalse((self.output / "qwen_input.jpg").exists())


class WristCaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = dispensary.build_spec().compile()
        cls.initial = dispensary.reset(cls.model, 101)

    def setUp(self):
        self.output = temporary_output(self)
        self.data = mujoco.MjData(self.model)
        for name in ("qpos", "qvel", "ctrl", "act"):
            getattr(self.data, name)[:] = getattr(self.initial, name)
        self.data.time = self.initial.time
        mujoco.mj_forward(self.model, self.data)

    def test_hand_eye_extrinsics_match_actual_camera_at_different_arm_poses(self):
        camera = self.model.camera("wrist_camera").id
        initial = self.data.qpos.copy()
        for pan, lift, wrist in ((0., 0., 0.), (.37, -.21, .19), (-.44, .16, -.32)):
            with self.subTest(pan=pan, lift=lift, wrist=wrist):
                self.data.qpos[:] = initial
                for joint, delta in (("shoulder_pan_joint", pan), ("shoulder_lift_joint", lift),
                                     ("wrist_2_joint", wrist)):
                    self.data.joint(joint).qpos[0] += delta
                mujoco.mj_forward(self.model, self.data)
                pose = visual_loading.wrist_calibration(self.model, self.data)
                np.testing.assert_allclose(pose["origin"], self.data.cam_xpos[camera], atol=1e-10)
                np.testing.assert_allclose(pose["rotation"], self.data.cam_xmat[camera].reshape(3, 3),
                                           atol=1e-10)
                self.assertEqual(pose["camera"], "wrist_camera")
                self.assertEqual(pose["fovy"], float(self.model.cam_fovy[camera]))
                self.assertEqual(pose["stamp_s"], self.data.time)
                self.assertEqual(pose["extrinsics_source"],
                                 "robot_forward_kinematics_and_hand_eye_calibration")

    def test_pickup_uses_one_wrist_pair_and_preserves_its_source_time_and_files(self):
        selector = selector_for(self.output)
        rgb = np.full((960, 1280, 3), (25, 85, 170), dtype=np.uint8)
        depth = np.full((960, 1280), .55, dtype=np.float32)
        numbered, selected = rgb.copy(), candidate()
        stamp = float(self.data.time)

        def reply_after_processing(*args):
            # Frame time belongs to the exposure, even if later processing advances time.
            self.data.time += .5
            return accepted_reply()

        with patch("visual_loading.mujoco.Renderer") as renderer, \
                patch("visual_loading.capture", return_value=(rgb, depth)) as capture, \
                patch("wrist_sensing.numbered_input", return_value=(numbered, [selected])) as number, \
                patch("qwen_select.request_once", side_effect=reply_after_processing), \
                patch("fixed_sensing.inspect_frame", side_effect=AssertionError("fixed pickup used")), \
                patch("fixed_sensing.fixed_input", side_effect=AssertionError("fixed camera used")):
            obs, marked = visual_loading.inspect(self.model, self.data, object(), "blue", "pickup",
                                                 selector=selector)
        renderer.assert_called_once_with(self.model, height=960, width=1280)
        active_renderer = renderer.return_value.__enter__.return_value
        capture.assert_called_once_with(active_renderer, self.data, "wrist_camera")
        self.assertIs(number.call_args.args[0], rgb)
        self.assertIs(number.call_args.args[1], depth)
        pose = number.call_args.args[2]
        self.assertEqual(pose["stamp_s"], stamp)
        self.assertEqual(obs["stamp_s"], stamp)
        self.assertEqual(obs["source"], "wrist_camera_rgbd")
        self.assertEqual(obs["position_source"], "wrist_depth_and_robot_hand_eye_calibration")
        self.assertEqual(obs["grasp_world_m"][:2], selected["center_xy_m"])
        self.assertTrue(obs["ok"])
        self.assertEqual(obs["label"], "blue")
        self.assertIs(marked, numbered)
        saved_rgb = cv2.cvtColor(cv2.imread(str(self.output / "pickup_rgb.png")), cv2.COLOR_BGR2RGB)
        np.testing.assert_array_equal(saved_rgb, rgb)
        np.testing.assert_array_equal(np.load(self.output / "pickup_depth_m.npy", allow_pickle=False), depth)
        self.assertEqual(json.loads((self.output / "pickup_calibration.json").read_text()), pose)


if __name__ == "__main__":
    unittest.main()
