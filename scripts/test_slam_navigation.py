"""Sensor-only map tests and stop behaviour, independent of the hospital."""
import math
import unittest

from run_pick_place import use_project_environment
if __name__ == "__main__":
    use_project_environment()

import numpy as np
from slam_navigation import OccupancyGrid, OnlineRoute, cells, FREE, OCCUPIED, UNSEEN
from navigation import NoPath


class OccupancyTests(unittest.TestCase):
    def test_only_first_returns_mark_occupied(self):
        image = OccupancyGrid()
        self.assertTrue((image.grid == UNSEEN).all())
        angles = np.array([0., math.pi/2, math.pi, -math.pi/2])
        hits = np.array([True, False, True, False])
        grid = image.update((1., .5), math.pi/2, angles, np.array([2., 6., 3., 6.]), hits)
        for point, value in [((1., 1.5), FREE), ((1., 2.5), OCCUPIED),
                             ((1., 2.8), UNSEEN), ((1., -2.5), OCCUPIED),
                             ((7., .5), FREE), ((7.2, .5), UNSEEN), ((1.4, .8), UNSEEN)]:
            i, j = cells(point)
            self.assertEqual(grid[j, i], value, point)

    def test_invalid_scan_cannot_clear_walls(self):
        image = OccupancyGrid()
        args = (np.array([0., 1., 2.]), np.ones(3), np.ones(3, bool))
        image.update((0., 0.), 0., *args)
        old = image.grid.copy()
        with self.assertRaises(NoPath):
            image.update((0., 0.), 0., args[0], np.zeros(3), np.zeros(3, bool))
        np.testing.assert_array_equal(image.grid, old)

    def test_keep_dock_exit_after_replanning_and_brake(self):
        image = OccupancyGrid()
        nav = OnlineRoute((8., .0))
        with self.assertRaises(NoPath):
            nav.update(image.grid, (.54, 0., 0.), 0.)
        image.grid.fill(FREE)
        nav.update(image.grid, (.54, 0., 0.), .1)
        for x in (.65, .8):
            tx, ty = nav.path[-2:]
            i, j = cells(np.add(tx, ty)/2)
            image.grid[j, i] = OCCUPIED
            nav.update(image.grid, (x, 0., 0.), x)
            self.assertEqual(nav.follower.path[1], (1.45, 0.))
        self.assertGreaterEqual(len(nav.plans), 3)
        nav.halt((.8, 0., 0.))
        self.assertEqual(nav.remaining((.8, 0.)), [])
        self.assertEqual(nav.command((.8, 0., 0.)), (0., 0.))


if __name__ == "__main__":
    unittest.main()
