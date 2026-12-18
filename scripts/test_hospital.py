"""Check the rendered obstacle footprints and the two Go1 delivery routes."""

import math
import unittest

import hospital
import hospital_nav as nav


DOCK = (.54, .02)


def crossing(path, x):
    """Y coordinate of the first eastbound crossing of a line in the floor plan."""
    for (x0, y0), (x1, y1) in zip(path, path[1:]):
        if x0 <= x < x1:
            return y0 + (y1-y0) * (x-x0)/(x1-x0)
    raise AssertionError(f"No crossing at {x=}")


class HospitalTests(unittest.TestCase):
    def test_map_matches_solid_geometry(self):
        import mujoco as mj

        s = mj.MjSpec()
        s.worldbody.add_geom(name="floor", type=mj.mjtGeom.mjGEOM_PLANE, size=[8, 5, .1])
        s.worldbody.add_body(name="go1_trunk", pos=[*DOCK, .26])
        objects = hospital.layout(101, blocked=True)
        hospital.add_hospital(s, objects, .22)
        model = s.compile()
        for name, rect in objects.items():
            if name in ("worktop", "ur_pedestal"):  # Provided by the station.
                continue
            with self.subTest(name=name):
                geom = model.geom("ward_" + name)
                self.assertTrue(geom.contype[0] and geom.conaffinity[0])
                x, y = geom.pos[:2]
                w, h = geom.size[:2]
                for actual, expected in zip((x-w, y-h, x+w, y+h), rect):
                    self.assertAlmostEqual(actual, expected)
        for name in ("ward_top", "follow", "bed_01_view", "bed_02_view"):
            self.assertGreaterEqual(model.camera(name).id, 0)

    def test_both_rooms_via_doorways_and_opposite_bends(self):
        routes = set()
        for seed in (101, 5, 4601):
            objects = hospital.layout(seed)
            self.assertEqual(objects, hospital.layout(seed))
            for name, goal in hospital.GOALS.items():
                with self.subTest(seed=seed, bed=name):
                    path = nav.plan(DOCK, goal, objects.values())
                    routes.add(tuple(path))
                    self.assertEqual(path[:2], [DOCK, (nav.EXIT_X_M, DOCK[1])])
                    self.assertEqual(path[-1], goal)
                    self.assertGreater(crossing(path, 4.5), 1.79)
                    self.assertLess(crossing(path, 7.5), -1.79)
                    for room in ("pharmacy", name):
                        x, y = hospital.DOORS[room]
                        gap = hospital.DOOR_WIDTH/2 - abs(crossing(path, x)-y)
                        self.assertGreaterEqual(gap + 1e-10, nav.CLEARANCE_M)
                    # Independently sample entire segments after the straight exit.
                    for a, b in zip(path[1:], path[2:]):
                        n = math.ceil(math.dist(a, b) / .02)
                        for k in range(n+1):
                            x, y = (u + (v-u)*k/n for u, v in zip(a, b))
                            gap = min(math.hypot(max(l-x, 0, x-r), max(btm-y, 0, y-t))
                                      for l, btm, r, t in objects.values())
                            self.assertGreaterEqual(gap + 1e-10, nav.CLEARANCE_M)
        self.assertGreater(len(routes), len(hospital.GOALS))

    def test_cannot_escape_through_walls_or_clip_dock(self):
        for goal in hospital.GOALS.values():
            with self.assertRaises(nav.NoPath):
                nav.plan(DOCK, goal, hospital.layout(5, blocked=True).values())
            with self.assertRaises(nav.NoPath):
                nav.plan(DOCK, goal, [(.72, .23, .75, .24)])

    def test_follower_stops_at_both_beds_with_velocity_lag(self):
        for goal in hospital.GOALS.values():
            f = nav.Follower(nav.plan(DOCK, goal, hospital.layout(101).values()))
            x, y = DOCK
            v = w = yaw = 0.
            for _ in range(9000):
                cv, cw = f.command(x, y, yaw)
                self.assertTrue(0 <= cv <= nav.MAX_FORWARD and abs(cw) <= nav.MAX_YAW_RATE)
                v += (cv - v) * f.dt / .09
                w += (cw - w) * f.dt / .09
                yaw += w * f.dt
                x += v * math.cos(yaw) * f.dt
                y += v * math.sin(yaw) * f.dt
                if f.done:
                    break
            self.assertTrue(f.done)
            self.assertLess(math.dist((x, y), goal), .10)
            self.assertEqual(f.command(x, y, yaw), (0., 0.))


if __name__ == "__main__":
    unittest.main(verbosity=2)
