"""Known-geometry planning checks and 100 Hz command tests without MuJoCo."""

import math
import unittest

from navigation import CLEARANCE_M, Follower, NoPath, plan
from ward import GOALS, layout


DOCK = (.37, .16)


class PlanningTests(unittest.TestCase):
    def test_free_corridor_keeps_straight_departure_and_exact_goal(self):
        goal = (3.861, -.913)  # deliberately not on the grid
        table = (-.58, .322, .58, .694)
        self.assertEqual(plan(DOCK, goal, [table]), [DOCK, (1., .16), goal])

    def test_departure_and_endpoints_are_checked(self):
        goal = GOALS["BED_01"]
        for rect in ((.82, .24, .83, .30),      # catches only the right/left edge
                     (1.28, .1, 1.29, .3),    # too close to turn after departure
                     (3.9, 1.3, 4., 1.5)):    # too close to stop
            with self.subTest(rect=rect), self.assertRaises(NoPath):
                plan(DOCK, goal, [rect])

    def test_no_path_in_sealed_ward(self):
        for goal in GOALS.values():
            with self.subTest(goal=goal), self.assertRaises(NoPath):
                plan(DOCK, goal, layout(5, blocked=True).values())

    def test_diagonally_touching_inflated_corners_close_the_passage(self):
        # The 64 cm gap disappears after applying both 32 cm margins.
        walls = [(0., -1.1, 5., -1.), (0., 1., 5., 1.1),
                 (0., -1., .05, 1.), (5., -1., 5.1, 1.)]
        corners = [(1.7, -1., 2., -.32), (2.64, .32, 3., 1.)]
        with self.assertRaises(NoPath):
            plan(DOCK, (4., .16), walls + corners)

    def test_two_beds_changed_layouts_and_smoothed_segment_clearance(self):
        routes = []
        for seed in (5, 9, 21):
            objects = layout(seed)
            for goal in GOALS.values():
                p = plan(DOCK, goal, objects.values())
                routes.append(p[2:-1])
                self.assertEqual((p[0], p[1], p[-1]), (DOCK, (1., .16), goal))
                self.assertGreater(len(p), 3)
                # Independent point-to-rectangle distance along each shortcut.
                for a, b in zip(p[1:], p[2:]):
                    n = math.ceil(math.dist(a, b) / .005)
                    for k in range(n + 1):
                        x, y = (u + (v-u)*k/n for u, v in zip(a, b))
                        for l, bottom, r, top in objects.values():
                            gap = math.hypot(max(l-x, 0, x-r), max(bottom-y, 0, y-top))
                            self.assertGreaterEqual(gap + 1e-10, CLEARANCE_M)
        self.assertNotEqual(routes[0], routes[2])


class FollowTests(unittest.TestCase):
    def test_turn_in_place_and_wrap_at_pi(self):
        follower = Follower([(0., 0.), (0., 1.)])
        v, w = follower.command(0., 0., 0.)
        self.assertEqual(v, 0.)
        self.assertGreater(w, 0.)
        follower = Follower([(0., 0.), (-1., -.01)])
        _, w = follower.command(0., 0., math.pi - .01)
        self.assertGreater(w, 0.)

    def test_speed_slew_and_final_hold_with_velocity_lag(self):
        for goal in GOALS.values():
            follower = Follower(plan(DOCK, goal, layout(5).values()))
            x, y = DOCK
            yaw = v = w = last_v = last_w = 0.
            for _ in range(5000):
                cmd_v, cmd_w = follower.command(x, y, yaw)
                self.assertTrue(0 <= cmd_v <= .30 and abs(cmd_w) <= .75)
                self.assertLessEqual(abs(cmd_v - last_v), .005001)
                self.assertLessEqual(abs(cmd_w - last_w), .015001)
                last_v, last_w = cmd_v, cmd_w
                v += (cmd_v - v) * .01 / .08
                w += (cmd_w - w) * .01 / .08
                yaw += w * .01
                x += v * math.cos(yaw) * .01
                y += v * math.sin(yaw) * .01
                if follower.done:
                    break
            self.assertTrue(follower.done)
            self.assertLess(math.dist(goal, (x, y)), .06)
            self.assertEqual(follower.command(x, y, yaw), (0., 0.))


if __name__ == "__main__":
    unittest.main(verbosity=2)
