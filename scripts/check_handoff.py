"""Run the normal and blocked physical handoff cases and verify the navigation inbox."""

import argparse
import json

from run_handoff import SCENARIOS, record_handoff, write_json
from run_pick_place import ROOT, new_run_directory, use_project_environment


def main():
    use_project_environment()
    cases = [("normal", color, seed, bed)
             for seed, bed in ((7, "BED_01"), (101, "BED_02"))
             for color in ("red", "green", "blue")]
    cases.extend((fault, "blue", 101, "BED_02") for fault in SCENARIOS if fault != "normal")
    folder = new_run_directory("acceptance", category="handoff")
    rows = []
    for scenario, target, seed, bed in cases:
        args = argparse.Namespace(scenario=scenario, target=target, seed=seed, bed=bed, view=False, video=False)
        receipt = record_handoff(args)
        path = ROOT / receipt["output"]
        goal = path / "navigation_goal.json"
        expected_release = scenario == "normal"
        inbox_ok = not goal.exists()
        if expected_release:
            packet = json.loads(goal.read_text()) if goal.exists() else None
            inbox_ok = (packet is not None and receipt["navigation_inbox"] == [packet]
                        and packet["round_id"] == path.name and packet["target"] == target and packet["bed"] == bed)
        rows.append({"scenario": scenario, "target": target, "bed": bed, "seed": seed,
                     "passed": receipt["passed"] and receipt["released"] == expected_release and inbox_ok,
                     "released": receipt["released"], "goal_files": int(goal.exists()),
                     "state": receipt["gate"]["state"], "reason": receipt["gate"]["failure_reason"],
                     "last_rejection": receipt["gate"]["last_rejection"],
                     "record": str(path.relative_to(ROOT) / "result.json")})
        write_json(folder / "summary.json", {"passed": sum(row["passed"] for row in rows),
                                             "total": len(cases), "completed": len(rows), "cases": rows})
    print(f"{sum(row['passed'] for row in rows)}/{len(cases)} 用例通过。{folder / 'summary.json'}")
    return 0 if all(row["passed"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
