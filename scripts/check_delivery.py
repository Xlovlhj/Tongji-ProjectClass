"""Ten predeclared delivery trials, or a separate set of expected failures."""

import argparse
import json

from run_delivery import FAULTS, record_delivery, validate_order
from run_handoff import write_json
from run_pick_place import ROOT, new_run_directory, use_project_environment


# Every seed sets the bottles, mounting tolerances and the two carts.
def normal_cases():
    orders = json.loads((ROOT / "config/delivery_trials.json").read_text(encoding="utf-8"))
    if len(orders) != 10 or len({order["seed"] for order in orders}) != 10:
        raise ValueError("十轮验收需要 10 个独立种子")
    for order in orders:
        validate_order(**order, scenario="normal")
    return [(r["seed"], r["target"], r["bed"], "normal") for r in orders]


NEGATIVES = [(101, "blue", "BED_02", scenario) for scenario in FAULTS]


def run_case(folder, trial):
    folder.mkdir()
    args = argparse.Namespace(**trial, video=False, view=False)
    try:
        record_delivery(args, folder)
    except Exception:
        # Keep failures in their original slots.
        if not (folder / "result.json").is_file():
            raise
        print(json.loads((folder / "result.json").read_text(encoding="utf-8"))["error"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faults", action="store_true", help="单独跑故障用例，不计入正常十轮")
    parser.add_argument("--navigation", choices=("slam", "known"), default="slam")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1, help="并发仿真数")
    args = parser.parse_args()
    use_project_environment()
    from delivery_stats import analyze

    cases = NEGATIVES if args.faults else normal_cases()
    if args.navigation == "known":
        cases = [row for row in cases if row[-1] != "lidar-off"]
    batch = new_run_directory("faults" if args.faults else "acceptance", category="delivery")
    trials = [dict(seed=seed, target=target, bed=bed, scenario=scenario, navigation=args.navigation,
                   round_id=f"{batch.name}_{i:02}_{scenario}_{seed}")
              for i, (seed, target, bed, scenario) in enumerate(cases, 1)]
    write_json(batch / "manifest.json", trials)
    print(f"预先固定 {len(trials)} 轮，清单 {batch / 'manifest.json'}", flush=True)
    if args.jobs == 1:
        for trial in trials:
            run_case(batch / trial["round_id"], trial)
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(args.jobs, mp_context=multiprocessing.get_context("spawn")) as workers:
            list(workers.map(run_case, [batch / t["round_id"] for t in trials], trials))
    summary = analyze(batch)
    print(f"用例符合预期 {summary['checks_passed']}/{len(trials)}  {batch / 'summary.json'}")
    return 0 if summary["checks_passed"] == len(trials) else 1


if __name__ == "__main__":
    raise SystemExit(main())
