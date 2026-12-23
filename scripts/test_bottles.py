"""Run RGB-D tests. Add --record for the photo and per-case measurements."""

import math
import os
import sys
import unittest

from run_pick_place import new_run_directory, save_rgb, use_project_environment

if __name__ == "__main__":
    use_project_environment()

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

import bottles
import dispensary
from run_handoff import write_json
from visual_loading import capture, inspect


SEEDS = [*range(1, 11), 42, 101, 913, 302, 68, *range(4601, 4611)]


def lineup(output):
    """Static illustration of the three models, separate from the sensor tests."""
    spec = dispensary.build_spec()
    spec.worldbody.add_camera(name="lineup", pos=[0, .15, .50],
                              xyaxes=[1, 0, 0, 0, .445, .897], fovy=23.)
    spec.worldbody.add_light(type=mujoco.mjtLightType.mjLIGHT_SPOT, pos=[-.22, .245, 1.],
                             dir=[.22, .205, -.65], cutoff=20., diffuse=[.16]*3,
                             specular=[.02]*3, castshadow=True)
    # Extend the backdrop away from the camera without changing the near edge.
    spec.geom("worktop").pos[1] += .3
    spec.geom("worktop").size[1] += .3
    model = spec.compile()
    data = dispensary.reset(model, 101)
    for color, x in zip(bottles.COLORS, [-.073, 0., .073]):
        joint = data.joint(f"box_{color}_joint")
        joint.qpos[:] = [x, .46, .301, math.cos(x*1.6), 0., 0., -math.sin(x*1.6)]
        joint.qvel[:] = 0.
    mujoco.mj_step(model, data, nstep=200)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, height=600, width=1024) as renderer:
        renderer.update_scene(data, camera="lineup")
        save_rgb(output / "lineup.png", renderer.render())


class BottleTests(unittest.TestCase):
    output = None

    @classmethod
    def setUpClass(cls):
        cls.model = dispensary.build_spec().compile()
        cls.renderer = mujoco.Renderer(cls.model, height=480, width=640)
        cls.addClassCleanup(cls.renderer.close)
        cls.cases = {}

    def check_frame(self, case, target, expected, mode="basket"):
        obs, marked = inspect(self.model, self.data, self.renderer, target, mode)
        self.cases[case] = dict(expected=expected, observation=obs)
        if self.output and (mode == "basket" or case == "pickup_blue_101"):
            save_rgb(self.output / (case + ".png"), marked)
        self.assertEqual(obs["reason"], expected, case)
        self.assertEqual(obs["ok"], expected in ("ok", "correct_box"))
        return obs

    def test_pickup(self):
        for seed in SEEDS:
            self.data = dispensary.reset(self.model, seed)
            for color in bottles.COLORS:
                case = f"pickup_{color}_{seed}"
                obs = self.check_frame(case, color, "ok", "pickup")
                pos = self.data.body("box_" + color).xpos
                error = math.dist(obs["grasp_world_m"][:2], pos[:2])*1000
                self.cases[case]["xy_error_mm_evaluation_only"] = error
                self.assertLessEqual(error, 5.)
                self.assertAlmostEqual(obs["grasp_world_m"][2], pos[2]+bottles.GRASP_Z[color],
                                       delta=.002)

    def set_tray(self, placements):
        # Ground truth only builds the test fixture. No pose enters the detector.
        self.data = dispensary.reset(self.model, 101)
        basket = self.data.body("basket")
        for color, p in placements.items():
            joint = self.data.joint(f"box_{color}_joint")
            joint.qpos[:3] = basket.xpos + basket.xmat.reshape(3, 3) @ p
            joint.qpos[3:] = basket.xquat
            joint.qvel[:] = 0.
        mujoco.mj_forward(self.model, self.data)

    def test_valid_and_wrong_bottles(self):
        for n, color in enumerate(bottles.COLORS):
            self.set_tray({color: [0., 0., .001]})
            mujoco.mj_step(self.model, self.data, nstep=300)
            mujoco.mj_forward(self.model, self.data)
            obs = self.check_frame(f"load_{color}", color, "correct_box")
            self.assertLess(math.hypot(*obs["center_basket_xy_m"]), .003)
            self.check_frame(f"wrong_{color}", bottles.COLORS[(n+1) % 3], "wrong_box")

    def test_rejections(self):
        self.set_tray({})
        self.check_frame("empty", "red", "empty_basket")
        self.set_tray({"red": [.056, 0., 0.], "blue": [-.056, 0., 0.]})
        self.check_frame("two", "red", "multiple_bottles")
        self.set_tray({"blue": [0., 0., .014]})
        self.check_frame("elevated", "blue", "occluded_or_uncertain")
        self.set_tray({"green": [0., 0., 0.]})
        rgb, depth = capture(self.renderer, self.data, "basket_camera")
        from cargo_vision import observe
        fovy = float(self.model.camera("basket_camera").fovy[0])
        intact, _ = observe(rgb, depth, "green", fovy=fovy)
        self.assertTrue(intact["ok"])
        px, py = map(round, intact["candidates"][0]["center_px"])
        depth[py-8:py+8, px-8:px+8] = np.nan
        obs, _ = observe(rgb, depth, "green", fovy=fovy)
        self.cases["depth_dropout"] = dict(expected="occluded_or_uncertain", observation=obs)
        self.assertFalse(obs["ok"])
        self.assertEqual(obs["reason"], "occluded_or_uncertain")


if __name__ == "__main__":
    record = "--record" in sys.argv
    if record:
        sys.argv.remove("--record")
        path = new_run_directory("rgbd", category="bottles")
        print(path, flush=True)
        lineup(path)
        BottleTests.output = path
    status = unittest.main(exit=False, verbosity=2).result
    if record:
        cases = getattr(BottleTests, "cases", {})
        errors = [row["xy_error_mm_evaluation_only"] for row in cases.values()
                  if "xy_error_mm_evaluation_only" in row]
        write_json(path / "result.json", dict(
            seeds=SEEDS, passed=status.wasSuccessful(), mujoco_version=mujoco.__version__,
            manual_interventions=0, pickup_count=len(errors), max_xy_mm=max(errors, default=None),
            basket_count=len(cases)-len(errors), cases=cases))
    sys.exit(0 if status.wasSuccessful() else 1)
