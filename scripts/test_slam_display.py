"""Synthetic metric fixtures for the RGB display. No simulator or scene required."""

import math
import unittest

import cv2
import numpy as np

import slam_display as display


def pixel(x, y):
    return round(324 - 48*y), round(192 + 48*x)


class SlamDisplayTests(unittest.TestCase):
    def setUp(self):
        self.grid = np.full((280, 400), -1, np.int8)
        self.case = dict(grid=self.grid, pose=(1., 0., 0.), origin=(1.25, 0.),
                         angles=[], ranges=[], hits=[], path=[], track=[],
                         goal=(12.5, 2.5), time_s=3.2, replans=2)

    def render(self, **changes):
        return display.render_map(**{**self.case, **changes})

    def test_grid_axes_and_empty_scan(self):
        # Cell (130, 185) lies 2.25 m above the X axis, (130, 95) below.
        self.grid[185, 130] = 1
        self.grid[95, 130] = 0
        for compact in (False, True):
            frame = self.render(compact=compact)
            self.assertEqual(frame.shape, (640, 960, 3))
            self.assertEqual(frame.dtype, np.uint8)
            for y, color in ((2.25, display.OCCUPIED), (-2.25, display.FREE), (.25, display.UNKNOWN)):
                np.testing.assert_array_equal(frame[pixel(2.5, y)], color)
            np.testing.assert_array_equal(frame[pixel(*self.case["goal"])], display.GOAL)

    def test_local_angles_sensor_offset_and_misses(self):
        frame = self.render(pose=(1., 0., math.pi/2), angles=[0., -math.pi/2, 0., 1.],
                            ranges=[2., 3., np.inf, np.nan], hits=[True, False, True, True])
        # The forward return is above the offset scanner, not above the trunk.
        np.testing.assert_array_equal(frame[pixel(1.25, 2.)], display.HIT)
        np.testing.assert_array_equal(frame[pixel(1.25, 0.)], display.RAY)
        self.assertFalse(np.array_equal(frame[pixel(1., 2.)], display.HIT))
        self.assertFalse(np.array_equal(frame[pixel(4.25, 0.)], display.HIT))
        self.assertGreater(frame[pixel(3.5, 0.)][2], display.UNKNOWN[2]+20)

    def test_one_edge_crosses_into_unseen_space(self):
        self.grid[:, :200] = 0  # boundary at X = 6 m
        for compact in (False, True):
            frame = self.render(path=[(1., .25), (11., .25)], track=[(1., -.25), (4., -.25)],
                                compact=compact)
            at_y = frame[pixel(0, .25)[0]]
            line = np.all(at_y == display.PLAN, axis=1)
            self.assertTrue(line[pixel(2, 0)[1]:pixel(5, 0)[1]].all())
            ratio = line[pixel(7, 0)[1]:pixel(10, 0)[1]].mean()
            self.assertTrue(.35 < ratio < .82, ratio)
            np.testing.assert_array_equal(frame[pixel(2.5, -.25)], display.TRACK)

    def test_pure_and_readable_as_video_inset(self):
        case = dict(angles=np.deg2rad(np.arange(360)), ranges=np.full(360, 3.),
                    hits=np.ones(360, bool), track=np.array([[-1., 0.], [1., 0.]]),
                    path=np.array([[1., 0.], [12.5, 2.5]]))
        for value in (self.grid, *case.values()):
            value.setflags(write=False)
        first = self.render(**case, compact=True)
        self.render(compact=True)
        np.testing.assert_array_equal(first, self.render(**case, compact=True))
        tile = cv2.resize(first, (288, 192), interpolation=cv2.INTER_AREA)
        for color in (display.TRACK, display.PLAN, display.HIT, display.GOAL):
            delta = abs(tile[25:170].astype(int)-color)
            self.assertGreater(np.count_nonzero(delta.max(axis=2) < 55), 5)


if __name__ == "__main__":
    unittest.main()
