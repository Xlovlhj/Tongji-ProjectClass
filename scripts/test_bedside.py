"""两组床边 UR 同时卸药的物理回归。只在初始化时将自由药瓶预装在背筐内。"""

import unittest

from run_pick_place import use_project_environment


class BedsideTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import bedside
        import dispensary
        import fleet_dog
        import hospital
        import laser_slam
        import mujoco as mj

        spec = dispensary.build_spec()
        fleet_dog.add_second_dog(spec, hospital.GOALS["BED_02"])
        bedside.install(spec)
        hospital.add_hospital(spec, hospital.layout(101), .22)
        laser_slam.add_sensors(spec)
        cls.model = spec.compile()
        cls.renderer = mj.Renderer(cls.model, height=480, width=640, max_geom=2200)
        cls.addClassCleanup(cls.renderer.close)

    def prepare(self, colors):
        import bedside
        import bottles
        import fleet_dog
        import hospital
        import mujoco as mj
        import numpy as np
        import station

        m = self.model
        d = mj.MjData(m)
        for n, a in zip(station.ARM_AXES, (0., *bedside.HOME[1:])):
            d.joint(n + "_joint").qpos[0] = a
            d.actuator(n).ctrl[0] = a
        bedside.reset(m, d)
        bottles.reset_bottles(m, d, 101)
        for which, bed, dx, dy, yaw in (("A", "BED_01", -.01, .005, .02),
                                        ("B", "BED_02", -.09, -.035, .23)):
            x, y = hospital.GOALS[bed]
            fleet_dog.set_pose(m, d, which, x + dx, y + dy, yaw)
        mj.mj_forward(m, d)
        for tray, color, dx in zip(("basket", "b_basket"), colors, (-.006, .007)):
            body = d.body(tray)
            bottle = d.joint("box_" + color + "_joint")
            bottle.qpos[:3] = body.xpos + body.xmat.reshape(3, 3) @ [dx, 0., .001]
            bottle.qpos[3:] = body.xquat
        # A previous delivery occupies another slot on the same cabinet.
        for other in set(bottles.COLORS) - set(colors):
            d.joint("box_" + other + "_joint").qpos[:3] = bedside.slot("BED_01", other) + [0, 0, .001]
        mj.mj_forward(m, d)
        mj.mj_step(m, d, nstep=600)
        mj.mj_forward(m, d)
        return d

    def test_both_unload_on_one_clock(self):
        import bedside
        import bottles
        import mujoco as mj
        import numpy as np

        for i, first in enumerate(bottles.COLORS):
            second = bottles.COLORS[(i+1) % len(bottles.COLORS)]
            with self.subTest(a=first, b=second):
                d = self.prepare((first, second))
                arms = [bedside.Unloader(self.model, d, bed, color, self.renderer)
                        for bed, color in (("BED_01", first), ("BED_02", second))]
                original_ctrl = d.ctrl.copy()
                active = [a.run() for a in arms]
                while active:
                    stamp = d.time
                    for task in active.copy():
                        if next(task, None) is None:
                            active.remove(task)
                    self.assertEqual(stamp, d.time)
                    mj.mj_step(self.model, d)
                    self.assertLess(d.time, 35.)
                moved = set(np.flatnonzero(original_ctrl != d.ctrl))
                self.assertLessEqual(moved, {idx for arm in arms for idx in (*arm.act, arm.grip)})
                for arm in arms:
                    self.assertTrue(arm.result["success"])
                    for key in ("two_sided_grasp", "lift_verified", "released", "on_cabinet"):
                        self.assertTrue(arm.result[key])
                # Simulator poses here are independent test scores, never grasp inputs.
                for color in bottles.COLORS:
                    bottle = d.body("box_" + color)
                    bed = "BED_02" if color == second else "BED_01"
                    self.assertGreater(bottle.xmat[8], .99)
                    np.testing.assert_allclose(bottle.xpos, bedside.slot(bed, color), atol=.01)

    def test_mismatched_height_stops_before_close(self):
        import bedside
        import mujoco as mj

        d = self.prepare(("red", "blue"))
        arm = bedside.Unloader(self.model, d, "BED_01", "green", self.renderer)
        with self.assertRaisesRegex(bedside.MotionFailure, "CARGO_UNCONFIRMED"):
            for stage in arm.run():
                self.assertNotEqual(stage, "close")
                mj.mj_step(self.model, d)
        self.assertFalse(arm.result["success"])


if __name__ == "__main__":
    use_project_environment()
    unittest.main()
