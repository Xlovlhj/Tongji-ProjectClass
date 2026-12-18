"""在同一组预定布局下分别抓取红绿蓝药盒，逐轮保存验收证据。"""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from run_pick_place import ROOT, new_run_directory, record_run, use_project_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 42, 101, 302, 913],
                        help="每个种子都复位后分别抓取红绿蓝，默认共 15 次")
    args = parser.parse_args()
    if any(seed < 0 for seed in args.seeds) or len(set(args.seeds)) != len(args.seeds):
        parser.error("种子必须是互不重复的非负整数")
    use_project_environment()
    folder = new_run_directory("acceptance")
    rows = []
    fields = ["seed", "target", "passed", "xy_error_mm", "axis_error_deg", "test_lift_mm",
              "settled_s", "duration_s", "failure", "result"]
    with (folder / "trials.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        for seed in args.seeds:
            for target in ("red", "green", "blue"):
                trial = argparse.Namespace(seed=seed, target=target, vision_only=False, view=False, video=False)
                receipt = record_run(trial)
                visual = receipt.get("vision_evaluation_only", {})
                physical = receipt.get("physical_evaluation_only", {})
                lift = receipt.get("arm", {}).get("lift_m")
                row = dict(seed=seed, target=target, passed=receipt["passed"],
                           xy_error_mm=visual.get("xy_error_mm"), axis_error_deg=visual.get("closing_axis_error_deg"),
                           test_lift_mm=1000 * lift if lift is not None else None,
                           settled_s=physical.get("released_and_settled_s"), duration_s=receipt.get("sim_duration_s"),
                           failure=receipt.get("failure"), result=str(Path(receipt["output"]) / "result.json"))
                rows.append(row)
                writer.writerow(row)
                handle.flush()
    stats = {}
    for field in ("xy_error_mm", "axis_error_deg", "test_lift_mm", "settled_s", "duration_s"):
        values = [r[field] for r in rows if r[field] is not None]
        if values:
            stats[field] = {"n": len(values), "mean": mean(values),
                            "sample_std": stdev(values) if len(values) > 1 else None,
                            "min": min(values), "max": max(values)}
    successes = sum(r["passed"] for r in rows)
    summary = {"seeds": args.seeds, "total": len(rows), "passed": successes, "metrics": stats,
               "records_relative_to_project": [r["result"] for r in rows]}
    (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    print(f"{successes}/{len(rows)} 通过。汇总 {folder.relative_to(ROOT)}/summary.json")
    return 0 if successes == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
