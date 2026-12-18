"""Synthetic scans with no scene, robot pose or hospital layout dependency."""
import math
import unittest

import numpy as np

from navigation import NoPath
from scan_planner import is_clear, plan


class ScanPlannerTests(unittest.TestCase):
    def setUp(self):
        self.grid = np.full((280, 400), -1, np.int8)
        self.start, self.goal = (.315, -.227), (9.262, .709)

    def test_observe_replan_and_close_the_last_exit(self):
        g = self.grid
        tentative = plan(g, self.start, self.goal)
        self.assertEqual(tentative, [self.start, self.goal])
        self.assertTrue(is_clear(g, tentative))
        # Newly observed enclosure. The exterior remains unknown.
        g[70:211, 50:351] = 0
        g[70, 50:351] = g[210, 50:351] = g[70:211, 50] = g[70:211, 350] = 1
        g[70:163, 136] = g[120:211, 190] = 1  # opposing bends
        g[70:139, 230] = g[170:211, 230] = 1  # 1.6 m doorway
        self.assertFalse(is_clear(g, tentative))
        before = g.copy()
        path = plan(g, self.start, self.goal)
        self.assertEqual((path[0], path[-1]), (self.start, self.goal))
        self.assertTrue(is_clear(g, path))
        self.assertLess(len(path), 15)
        # Check which side of each wall and door the smoothed segments pass.
        for x, low, high in ((2.8, 1.6, 3.), (5.5, -3., -1.5), (7.5, .4, 1.)):
            crossing = [y0 + (y1-y0)*(x-x0)/(x1-x0)
                        for (x0, y0), (x1, y1) in zip(path, path[1:]) if x0 <= x < x1]
            self.assertTrue(crossing and all(low < y < high for y in crossing))
        np.testing.assert_array_equal(before, g)
        g[139:170, 230] = 1
        self.assertFalse(is_clear(g, path))
        with self.assertRaises(NoPath):
            plan(g, path[1], self.goal)

    def test_prefer_center_of_long_corridor_even_when_direct_segment_is_clear(self):
        self.grid[:] = 0
        self.grid[124, :] = self.grid[156, :] = 1
        a, b = (.1, .20), (10., .20)
        self.assertTrue(is_clear(self.grid, [a, b]))
        path = plan(self.grid, a, b)
        self.assertTrue(any(abs(y) < .1 for _, y in path))

    def test_prefer_known_detour_to_long_unseen_strip(self):
        self.grid[:] = 0
        self.grid[134:147, 120:220] = -1
        a, b = (.1, 0.), (10., 0.)
        self.assertTrue(is_clear(self.grid, [a, b]))
        path = plan(self.grid, a, b)
        self.assertTrue(any(abs(y) > .3 for _, y in path))
        self.grid[:] = 0
        self.assertEqual(plan(self.grid, a, b), [a, b])

    def test_cannot_cross_touching_corners(self):
        self.grid[135, 90] = self.grid[150, 75] = 1
        a, b = (0., 0.), (.05, .05)
        self.assertTrue(is_clear(self.grid, [a]))
        self.assertTrue(is_clear(self.grid, [b]))
        self.assertFalse(is_clear(self.grid, [a, b]))
        with self.assertRaises(NoPath):
            plan(self.grid, a, b)

    def test_no_wrapping_or_planning_inside_occupied_cells(self):
        self.grid[140, 80] = 1  # map origin in metres
        for bad in ((0., .45), (-5., 0.), (3., 7.5)):
            self.assertFalse(is_clear(self.grid, [bad]))
            with self.assertRaises(NoPath):
                plan(self.grid, bad, self.goal)
            with self.assertRaises(NoPath):
                plan(self.grid, self.goal, bad)
        with self.assertRaises(ValueError):
            plan(self.grid, (math.nan, 2.), self.goal)


if __name__ == "__main__":
    unittest.main(verbosity=2)
