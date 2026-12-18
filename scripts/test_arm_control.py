"""向固定药台的抓放控制器注入三个错误抓取点，检验其停止条件。"""

import json

from run_pick_place import new_run_directory, use_project_environment


def main():
    use_project_environment()
    import mujoco
    import station
    from arm_control import run_pick_place

    model = station.build_model()
    cases = [
        ("empty_grasp", "blue", [0.0, 0.62, 0.32], 0.0, "close", "TWO_SIDED_CONTACT_MISSING"),
        ("unreachable", "blue", [2.5, 0.0, 0.65], 0.0, "pregrasp", "IK_UNREACHABLE"),
        ("worktop_contact", "red", [0.0, 0.55, 0.245], 1.2, "approach", "UNEXPECTED_CONTACT"),
    ]
    seed = 101
    output = new_run_directory("arm_regression")
    results = []
    for name, color, point, yaw, stage, reason in cases:
        data = station.reset(model, seed)
        outcome = run_pick_place(model, data, color, point, yaw)
        stopped = outcome["stages"][-1]
        collision = stopped.get("collision", {})
        passed = (not outcome["success"] and not stopped["success"]
                  and stopped["name"] == stage and outcome["failure_reason"] == reason
                  and not outcome["lift_verified"] and not outcome["retracted"])
        if name == "worktop_contact":
            passed = (passed and collision.get("contact_geom") == "worktop"
                      and collision.get("robot_body") in {"grip_left_pad", "grip_right_pad"})
        if name == "empty_grasp":
            passed = passed and stopped.get("target_pad_contacts") == []
        results.append({
            "case": name, "target": color, "injected_grasp_world_m": point,
            "closing_axis_rad": yaw, "expected_stop_stage": stage,
            "expected_reason": reason, "pass": passed, "observed": outcome,
        })
        print(f"{name}: {stopped['name']} / {outcome['failure_reason']}  "
              f"{'通过' if passed else '未通过'}")

    report = {"test": "injected_arm_failures", "mujoco": mujoco.__version__,
              "seed": seed, "passed": all(case["pass"] for case in results), "cases": results}
    path = output / "result.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    print(path)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
