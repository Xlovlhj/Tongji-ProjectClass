"""Go1 负载回归。从已放入背筐的自由药瓶起步，单独测试两条病房路线。"""

import argparse
import math
import unittest

from run_pick_place import new_run_directory, use_project_environment
from run_handoff import write_json


class Go1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import dispensary
        cls.model = dispensary.build_spec().compile()

    def setUp(self):
        import dispensary
        import go1
        self.data = dispensary.reset(self.model, 101)
        self.gait = go1.Gait(self.model, self.data)

    def test_only_go1_motors_receive_control_inputs(self):
        import numpy as np
        import go1
        data = self.data
        fields = (data.qpos, data.qvel, data.qfrc_applied, data.xfrc_applied)
        before = [field.copy() for field in fields]
        ctrl = data.ctrl.copy()
        self.gait.apply(.35, .6)
        for field, original in zip(fields, before):
            np.testing.assert_array_equal(field, original)
        changed = set(np.flatnonzero(ctrl != data.ctrl))
        self.assertEqual(changed, {self.model.actuator(name).id for name in go1.MOTORS})
        with self.assertRaises(ValueError):
            self.gait.apply(0., float("nan"))

    def test_feet_drive_and_brake(self):
        import mujoco as mj
        import numpy as np
        import dispensary
        import go1
        data, model = self.data, self.model
        self.assertTrue(dispensary.dock_sample(model, data)["docked"])
        feet = sorted(go1.foot_ids(model))
        self.assertEqual(len(feet), 4)
        root = data.body("go1_trunk")
        start = root.xpos.copy()
        lift = np.zeros(4)
        for sec, v, w in [(2., .3, 0.), (1., 0., .6), (1.5, 0., 0.)]:
            for _ in range(round(sec / model.opt.timestep)):
                self.gait.apply(v, w)
                mj.mj_step(model, data)
                lift = np.maximum(lift, data.geom_xpos[feet, 2] - model.geom_size[feet, 0])
            self.assertGreater(root.xmat[8], .995)
        self.assertTrue(np.all(lift > .005))
        self.assertAlmostEqual(root.xpos[0] - start[0], .6, delta=.08)
        self.assertAlmostEqual(math.atan2(root.xmat[3], root.xmat[0]), .6, delta=.1)
        self.assertLess(math.hypot(*data.joint("go1_free").qvel), .01)


def drive(color, bed, seed, gait="analytic"):
    """Start with one bottle in the tray, then only drive the twelve leg servos."""
    import mujoco as mj
    import numpy as np
    import dispensary
    import go1
    import hospital
    import hospital_nav

    if gait not in ("analytic", "pretrained"):
        raise ValueError(f"Unknown Go1 gait: {gait}")
    objects = hospital.layout(seed)
    spec = dispensary.build_spec()
    hospital.add_hospital(spec, objects, .22)
    if gait == "pretrained":
        import laser_slam
        laser_slam.add_sensors(spec)
    model = spec.compile()
    data = dispensary.reset(model, seed)
    dt = model.opt.timestep
    mj.mj_step(model, data, nstep=round(.6/dt))
    dock = dispensary.dock_sample(model, data)
    if not dock["docked"]:
        raise AssertionError(f"Failed to stand: {dock}")
    # This is an initial-condition fixture, not the visual loading trial.
    cargo = data.body(f"box_{color}")
    basket = data.body("basket")
    joint = data.joint(f"box_{color}_joint")
    joint.qpos[:3] = basket.xpos + basket.xmat.reshape(3, 3) @ [0, 0, .001]
    joint.qpos[3:] = basket.xquat
    joint.qvel[:] = 0.
    mj.mj_step(model, data, nstep=round(.8/dt))
    root = data.body("go1_trunk")
    chassis = data.joint("go1_free")
    goal = hospital.GOALS[bed]
    route = hospital_nav.plan(root.xpos[:2], goal, objects.values())
    # Switch servos only after loading. Both modes follow the same known map.
    if gait == "pretrained":
        import go1_policy
        controller = go1_policy.PretrainedGait(model, data, go1_policy.load_network())
        metadata = controller.metadata
    else:
        controller = go1.Gait(model, data)
        metadata = dict(mode="analytic", inferences=0)
    follower = hospital_nav.Follower(route)
    driver_hz = round(.01/dt)
    last_index = 0
    hold = peak = shift = bottle_peak = 0.
    events = []
    foot_ids = go1.foot_ids(model)
    ground = model.geom("floor").id
    bottom = model.geom("basket_floor").id
    body_of = model.geom_bodyid
    dog = set(np.flatnonzero(model.body_rootid[body_of] == root.id))
    loss = None
    start = data.time
    for tick in range(int(120/dt)):
        if tick % driver_hz == 0:
            cmd = follower.command(*root.xpos[:2], math.atan2(root.xmat[3], root.xmat[0]))
            if follower.index != last_index:
                last_index = follower.index
                events.append(dict(index=last_index, sim_s=data.time-start, xy=root.xpos[:2].tolist()))
        controller.apply(*cmd)
        mj.mj_step(model, data)
        if gait == "pretrained":
            # Synchronize IMU readings with the integrated joint state as in dual_mission.
            mj.mj_forward(model, data)
        on_floor = False
        for a, b in data.contact.geom:
            if a not in dog and b not in dog:
                continue
            if a not in dog:
                a, b = b, a
            if b == ground and a in foot_ids:
                continue
            if body_of[a] == basket.id and body_of[b] == cargo.id:
                on_floor |= a == bottom
                continue
            loss = f"collision {model.geom(a).name} with {model.geom(b).name}"
            break
        relative = basket.xmat.reshape(3,3).T @ (cargo.xpos - basket.xpos)
        normal = np.dot(cargo.xmat[2::3], basket.xmat[2::3])
        tilt = math.degrees(math.acos(min(1., normal)))
        peak = max(peak, math.degrees(math.acos(min(1., root.xmat[8]))))
        shift = max(shift, math.hypot(*relative[:2]))
        bottle_peak = max(bottle_peak, tilt)
        if tilt > 25 or shift > .03 or abs(relative[2]) > .025:
            loss = "bottle_unstable"
        if loss:
            break
        distance = math.dist(root.xpos[:2], goal)
        settled = (distance <= .22 and math.hypot(*chassis.qvel[:3]) < .04
                   and math.hypot(*chassis.qvel[3:]) < .10 and on_floor)
        hold = hold + dt if settled else 0.
        if hold >= .75:
            break
    if loss is None and hold < .75:
        loss = "timeout"
    return dict(target=color, seed=seed, bed=bed, passed=loss is None, failure=loss, dock=dock,
                elapsed_s=data.time-start, max_tilt_deg=peak, max_bottle_tilt_deg=bottle_peak,
                max_bottle_shift_m=shift, stop_distance_m=math.dist(root.xpos[:2], goal),
                path=route, events=events, hold_s=hold, gait=metadata,
                navigation="known", preloaded=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--bed", choices=("BED_01", "BED_02"))
    parser.add_argument("--color", choices=("red", "green", "blue"))
    parser.add_argument("--gait", choices=("analytic", "pretrained"), default="analytic",
                        help="analytic 使用原解析步态，pretrained 使用 Go1 预训练策略")
    args = parser.parse_args()
    use_project_environment()
    import cv2
    cv2.setNumThreads(1)
    output = new_run_directory("carrier", category="go1")
    print(output, flush=True)
    results = []
    for color in ([args.color] if args.color else ["red", "green", "blue"]):
        for bed in ([args.bed] if args.bed else ["BED_01", "BED_02"]):
            result = drive(color, bed, args.seed, gait=args.gait)
            results.append(result)
            summary = {k: v for k, v in result.items() if k not in {"events", "path", "dock", "gait"}}
            print(dict(summary, gait=args.gait, inferences=result["gait"]["inferences"]), flush=True)
            write_json(output / "result.json", results)
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
