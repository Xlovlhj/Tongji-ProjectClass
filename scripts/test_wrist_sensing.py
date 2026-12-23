"""Offline analytic depth tests, without MuJoCo scene truth or an API call."""
import math
import unittest

from run_pick_place import use_project_environment

if __name__ == "__main__":
    use_project_environment()

import numpy as np

from fixed_sensing import project
from station import TABLE_Z
from wrist_sensing import general_segments, numbered_input


def camera(origin=(0., .88, .66), target=(0., .46, .33)):
    origin = np.asarray(origin)
    backward = origin - target
    backward /= np.linalg.norm(backward)
    right = np.cross([0., 0., 1.], backward)
    right /= np.linalg.norm(right)
    up = np.cross(backward, right)
    return dict(camera="wrist_camera", origin=origin,
                rotation=np.column_stack((right, up, backward)), fovy=65.)


def render_depth(pose, boxes, shape=(480, 640)):
    """Analytic ray/plane and ray/AABB intersections, with optical-Z depth."""
    h, w = shape
    focal = .5 * h / math.tan(math.radians(pose["fovy"]) / 2.)
    u, v = np.meshgrid((np.arange(w) - (w - 1) / 2.) / focal,
                       ((h - 1) / 2. - np.arange(h)) / focal)
    directions = np.stack((u, v, -np.ones_like(u)), axis=-1) @ pose["rotation"].T
    origin = pose["origin"]
    with np.errstate(divide="ignore", invalid="ignore"):
        table = (TABLE_Z - origin[2]) / directions[:, :, 2]
    depth = np.where(table > 0, table, np.inf)
    for x, y, width, length, height in boxes:
        lower = np.array([x - width / 2, y - length / 2, TABLE_Z])
        upper = np.array([x + width / 2, y + length / 2, TABLE_Z + height])
        with np.errstate(divide="ignore", invalid="ignore"):
            first = (lower - origin) / directions
            last = (upper - origin) / directions
        near = np.minimum(first, last).max(axis=-1)
        far = np.maximum(first, last).min(axis=-1)
        hit = (near > 0.) & (far >= near)
        depth = np.where(hit, np.minimum(depth, near), depth)
    return depth


class WristGeometryTests(unittest.TestCase):
    def test_oblique_depth_recovers_anonymous_world_centers(self):
        pose = camera()
        boxes = [(-.14, .46, .04, .05, .052), (.14, .47, .05, .04, .089)]
        found = general_segments(render_depth(pose, boxes), pose["origin"],
                                 pose["rotation"], pose["fovy"])
        self.assertEqual(len(found), 2)
        for item, box in zip(sorted(found, key=lambda row: row["center_xy_m"][0]), boxes):
            np.testing.assert_allclose(item["center_xy_m"], box[:2], atol=.0013)
            self.assertAlmostEqual(item["height_m"], box[4], places=6)
            self.assertEqual(set(item), {"center_xy_m", "center_px", "height_m",
                                         "box_px", "area_px"})

    def test_area_centroid_avoids_oblique_pixel_density_bias(self):
        pose = camera(origin=(0., .8, .56), target=(0., .46, .35))
        box = (0., .46, .10, .14, .07)
        found = general_segments(render_depth(pose, [box], (960, 1280)),
                                 pose["origin"], pose["rotation"], pose["fovy"])
        self.assertEqual(len(found), 1)
        np.testing.assert_allclose(found[0]["center_xy_m"], box[:2], atol=.0007)

    def test_camera_roll_and_translation_preserve_world_coordinates(self):
        pose = camera(origin=(.08, .90, .72))
        angle = .24
        roll = np.array([[math.cos(angle), -math.sin(angle), 0.],
                         [math.sin(angle), math.cos(angle), 0.], [0., 0., 1.]])
        pose["rotation"] = pose["rotation"] @ roll
        box = (.03, .46, .05, .05, .08)
        found = general_segments(render_depth(pose, [box]), pose["origin"],
                                 pose["rotation"], pose["fovy"])
        self.assertEqual(len(found), 1)
        np.testing.assert_allclose(found[0]["center_xy_m"], box[:2], atol=.0013)

    def test_numbering_uses_same_image_and_image_left_to_right(self):
        pose = camera()
        depth = render_depth(pose, [(-.14, .46, .04, .05, .06),
                                    (.14, .47, .05, .04, .08)])
        rgb = np.full((*depth.shape, 3), 90, dtype=np.uint8)
        view, ordered = numbered_input(rgb, depth, pose)
        self.assertEqual([item["slot"] for item in ordered], [1, 2])
        self.assertLess(ordered[0]["top_px"][0], ordered[1]["top_px"][0])
        self.assertGreater(ordered[0]["center_xy_m"][0], ordered[1]["center_xy_m"][0])
        self.assertTrue((rgb == 90).all())
        self.assertFalse(np.array_equal(view, rgb))
        for item in ordered:
            self.assertEqual(item["top_px"], project(item, pose, rgb.shape)[0])

    def test_table_and_low_geometry_are_not_candidates(self):
        pose = camera()
        depth = render_depth(pose, [(0., .46, .05, .05, .012)])
        self.assertEqual(general_segments(depth, pose["origin"], pose["rotation"],
                                          pose["fovy"]), [])
        with self.assertRaisesRegex(ValueError, "WRIST_NO_CANDIDATES"):
            numbered_input(np.zeros((*depth.shape, 3), dtype=np.uint8), depth, pose)

    def test_missing_top_depth_refuses_partial_footprint(self):
        pose = camera()
        depth = render_depth(pose, [(0., .46, .05, .05, .08)])
        top, _ = project(dict(center_xy_m=[0., .46], height_m=.08), pose, depth.shape)
        x, y = top
        depth[y - 2:y + 3, x - 2:x + 3] = np.nan
        with self.assertRaisesRegex(ValueError, "WRIST_TOP_DEPTH_MISSING"):
            general_segments(depth, pose["origin"], pose["rotation"], pose["fovy"])

    def test_work_area_clipping_refuses_partial_footprint(self):
        pose = camera(origin=(0., 1.1, .9))
        depth = render_depth(pose, [(.32, .46, .06, .05, .08)])
        with self.assertRaisesRegex(ValueError, "WRIST_OBJECT_OUTSIDE_WORK_AREA"):
            general_segments(depth, pose["origin"], pose["rotation"], pose["fovy"])

    def test_unregistered_or_invalid_camera_is_rejected(self):
        pose = camera()
        depth = render_depth(pose, [])
        rgb = np.zeros((*depth.shape, 3), dtype=np.uint8)
        for wrong in (dict(pose, camera="sorting_fixed"),):
            with self.assertRaisesRegex(ValueError, "WRIST_UNREGISTERED_INPUT"):
                numbered_input(rgb, depth, wrong)
        with self.assertRaisesRegex(ValueError, "WRIST_UNREGISTERED_INPUT"):
            numbered_input(rgb[:-1], depth, pose)
        with self.assertRaisesRegex(ValueError, "WRIST_INVALID_CALIBRATION"):
            general_segments(depth, pose["origin"], np.zeros((3, 3)), pose["fovy"])


if __name__ == "__main__":
    unittest.main()
