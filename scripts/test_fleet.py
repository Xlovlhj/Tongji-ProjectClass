"""双狗调度验证。--delivery 额外运行完整的离线物理配送与返航。"""
from contextlib import ExitStack
import math
import sys
import unittest

from run_pick_place import use_project_environment

FULL = __name__ == "__main__" and "--delivery" in sys.argv
if __name__ == "__main__":
    use_project_environment()
    if FULL:
        sys.argv.remove("--delivery")

from fleet_routes import HOLD, HOMES, TURN, Traffic, forecast_gap, routes
from fleet_world import World
from ward_console import FLEET_PROOF


class DispatchTests(unittest.TestCase):
    def test_future_contact_and_parallel_clearance(self):
        east = (0., 0., 0., .4, 0., 0.)
        west = (1.25, 0., math.pi, -.4, 0., 0.)
        self.assertGreater(forecast_gap(east, west, 0.), .25)
        self.assertLess(forecast_gap(east, west, .4), 0.)
        self.assertGreater(forecast_gap(east, (0., .9, 0., .4, 0., 0.)), .4)

    def test_west_holding_point_and_return_reservation(self):
        traffic = Traffic()
        self.assertTrue(traffic.dock("A", "BED_01"))
        self.assertFalse(traffic.dock("B", "BED_02"))
        self.assertTrue(traffic.outbound("A"))
        self.assertTrue(traffic.dock("B", "BED_02"))
        self.assertFalse(traffic.outbound("B"))
        with self.assertRaises(RuntimeError):
            traffic.leave_lane("B")
        traffic.leave_lane("A")
        # B is loaded and waiting at the west end. A must not block the exit.
        self.assertFalse(traffic.return_trip("A", "BED_01"))
        self.assertTrue(traffic.outbound("B"))
        self.assertFalse(traffic.return_trip("A", "BED_01"))
        traffic.leave_lane("B")
        self.assertTrue(traffic.return_trip("A", "BED_01"))
        self.assertFalse(traffic.return_trip("B", "BED_02"))
        traffic.leave_lane("A")
        traffic.parked("A", "BED_01")
        self.assertTrue(traffic.return_trip("B", "BED_02"))

    def test_b_first_same_bed(self):
        traffic = Traffic()
        self.assertTrue(traffic.dock("B", "BED_02"))
        self.assertTrue(traffic.outbound("B"))
        self.assertFalse(traffic.dock("A", "BED_02"))
        traffic.leave_lane("B")
        self.assertFalse(traffic.dock("A", "BED_02"))
        self.assertTrue(traffic.return_trip("B", "BED_02"))
        traffic.leave_lane("B")
        traffic.parked("B", "BED_02")
        self.assertTrue(traffic.dock("A", "BED_02"))

    def test_route_and_proof_scope(self):
        _, paths = routes(101)
        for bed, path in paths.items():
            self.assertEqual(path[0], HOLD)
            self.assertEqual(path[-1], (11.5, 2.2 if bed == "BED_01" else -2.2))
            self.assertGreater(max(y for x,y in path if x < 6.), 1.8)
            self.assertLess(min(y for x,y in path if x > 6.), -1.6)
        base = "20261225T032448_435550Z_fleet_101/01_A_blue_BED_01/"
        self.assertTrue(FLEET_PROOF.fullmatch(base+"bedside_cabinet.png"))
        for invalid in ("../../pickup.png", "result.json", "wrist_mount.jpg", "api-key"):
            self.assertFalse(FLEET_PROOF.fullmatch(base+invalid))

    def test_independent_orders_and_stock(self):
        with ExitStack() as stack:
            world = World(stack)
            self.assertFalse(world.busy)
            with self.assertRaises(ValueError):
                world.order("C", "red", "BED_02")
            world.order("B", "red", "BED_02")
            world.step()
            self.assertEqual(world.units["A"].phase, "idle")
            self.assertEqual(world.units["B"].phase, "docking")
            with self.assertRaises(ValueError):
                world.order("A", "red", "BED_02")
            with self.assertRaises(ValueError):
                world.order("B", "blue", "BED_01")
            self.assertEqual(world.available, ["green", "blue"])
            self.assertEqual(len(world.orders), 1)
            world.order("A", "blue", "BED_01")
            world.step()
            self.assertEqual(world.units["A"].phase, "queued")
            self.assertEqual(world.traffic.apron, "B")

    def test_intermediate_waypoint_keeps_walking_but_endpoint_stops(self):
        with ExitStack() as stack:
            world = World(stack)
            unit = world.units["B"]
            mid = (TURN[0], -.55)
            unit.route = [mid, TURN]
            unit.task = unit.move(TURN, via=[mid], yaw=0., precise=True)
            while len(unit.route) == 2:
                world.step()
                self.assertLess(world.now, 6.)
            self.assertGreater(unit.dog.policy.forward_cmd, .1)
            self.assertGreater(unit.dog.speed, .05)
            self.assertEqual(unit.route, [TURN])
            while world.busy:
                world.step()
                self.assertLess(world.now, 15.)
            self.assertLess(math.dist(unit.dog.odom_pose[:2], TURN), .018)
            self.assertLess(unit.dog.speed, .025)
            self.assertEqual(world.units["A"].dog.inferences, 0)

    @unittest.skipUnless(FULL, "完整双单仿真请加 --delivery")
    def test_two_physical_deliveries(self):
        import bedside

        def submit_during_loading(world):
            if world.now > 15 and len(world.orders) == 1:
                self.assertEqual(world.units["A"].phase, "loading")
                world.order("B", "green", "BED_02")

        with ExitStack() as stack:
            world = World(stack, update=submit_during_loading)
            print(world.out)
            world.order("A", "blue", "BED_01")
            try:
                while world.busy:
                    world.step()
                    self.assertLess(world.now, 460)
                world.save()
            except Exception as exc:
                world.fail(str(exc))
                raise
            self.assertEqual(len(world.orders), 2)
            self.assertGreater(world.loaded_concurrent, 0.)
            self.assertGreaterEqual(world.min_gap, .05)
            self.assertIsNone(world.traffic.lane)
            self.assertIsNone(world.traffic.apron)
            self.assertFalse(world.traffic.rooms)
            for job in world.orders:
                u = world.units[job["dog"]]
                self.assertEqual(u.phase, "idle")
                self.assertEqual(u.completed, 1)
                self.assertTrue(job["delivered"] and job["returned"])
                self.assertTrue(job["arm"]["lift_verified"])
                self.assertTrue(job["unload"]["lift_verified"])
                self.assertTrue(job["unload"]["on_cabinet"])
                self.assertEqual(len(u.public()["proof"]), 4)
                # Simulation truth appears only here as an independent test oracle.
                self.assertLess(math.dist(u.dog.pose[:2], HOMES[u.name][:2]), .03)
                bottle = world.data.body("box_" + job["target"])
                slot = bedside.slot(job["bed"], job["target"])
                self.assertLess(math.dist(slot, bottle.xpos), .018)
                self.assertGreater(bottle.xmat[8], .99)


if __name__ == "__main__":
    unittest.main()
