"""Recompute delivery KPIs, evidence checks and time chart from the manifest and raw runs."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev, variance

from run_delivery import FAULTS
from run_handoff import write_json
from run_pick_place import ROOT, use_project_environment


TRAY_VIEWS = ("tray_recheck", "tray_wrist")
TRAY_ERRORS = {"xy_mm": "xy_error_mm", "height_mm": "height_error_mm", "yaw_deg": "yaw_error_deg"}
TRAY_METRICS = tuple(f"{view}_{unit}" for view in TRAY_VIEWS for unit in TRAY_ERRORS)
SLAM_COUNTS = ("scans", "matches", "replan_count")
SLAM_ERRORS = ("mean_xy_mm", "max_xy_mm", "last_xy_mm", "last_odom_xy_mm", "max_yaw_deg")
SLAM_METRICS = tuple(f"slam_{key}" for key in SLAM_COUNTS + SLAM_ERRORS)


def expected(r, folder):
    """Keep intentional failures separate from successful deliveries."""
    nav = r.get("transport_evaluation_only", {})
    case = r["scenario"]
    if case == "normal":
        return (r["passed"] and r["loading_ok"] and r["navigation_ok"] and r["departed"]
                and nav["actual_bed"] == r["bed"] and not nav["collision"] and not nav["cargo_lost"]
                and r["manual_interventions"] == 0)
    if r["passed"] or r["failure"] != FAULTS[case]:
        return False
    if case in ("markers-hidden", "wrist-covered"):
        arm, views = r["arm"], r["tray_views"]
        # Prove that the *arm* stopped before opening, not merely that
        # dispatch was blocked later by the basket verification camera.
        if (arm["released"] or r["released"] or r["motion_commanded"] or r["departed"]
                or r["navigation_inbox"] or (folder / "navigation_goal.json").exists()):
            return False
        if case == "markers-hidden":
            return not arm["stages"] and not views["tray_initial"]["ok"]
        return (arm["lift_verified"] and views["tray_initial"]["ok"] and views["tray_recheck"]["ok"]
                and not views["tray_wrist"]["ok"] and "floor_world_m" not in views["tray_wrist"]
                and arm["stages"][-1]["name"] == "wrist_measurement"
                and not any(s["name"] in ("carry", "lower", "release") for s in arm["stages"]))
    if case == "wrong-box":
        return (r["gate"]["last_rejection"] == "wrong_box" and not r["released"]
                and not r["navigation_inbox"] and not (folder / "navigation_goal.json").exists()
                and not r["motion_commanded"] and not r["departed"])
    if not r["loading_ok"]:
        return False
    if case in ("blocked", "lidar-off"):
        if r.get("navigation") == "slam":
            return (not r["navigation_ok"] and r.get("slam", {}).get("scans", 0) > 0
                    and r["departed"] and not nav["collision"] and not nav["cargo_lost"]
                    and nav["linear_speed_m_s"] < .04 and nav["angular_speed_rad_s"] < .10)
        return not (r["motion_commanded"] or r["departed"] or r["planned_xy_m"])
    if not r["departed"]:
        return False
    if case == "collision":
        expected = "ward_wall_turn_1" if r.get("carrier_model") == "unitree_go1" else "ward_cart"
        return nav["collision"] and expected in nav["first_failure"]["contact_pair"]
    if case == "drop":
        return nav["cargo_lost"] and nav["corner_margin_m"] < -nav["limits"]["corner_tolerance_m"]
    return case == "wrong-bed" and nav["actual_bed"] is not None and nav["actual_bed"] != r["bed"]


def row_for(r, folder):
    nav = r.get("transport_evaluation_only") or {}
    loading = r.get("loading_evaluation_only") or {}
    err = r.get("vision_error_evaluation_only") or {}
    tray = r.get("tray_error_evaluation_only") or {}
    row = {k: r.get(k) for k in (
        "round_id", "seed", "target", "bed", "scenario", "vision_attempted", "vision_ok", "grasp_attempted",
        "grasp_ok", "loading_ok", "released", "motion_commanded", "departed", "navigation_ok", "passed",
        "handoff_s", "navigation_s", "sim_duration_s", "planned_length_m", "travel_m",
        "automatic_retries", "manual_interventions", "failure")}
    row.update({k: nav.get(k) for k in ("actual_bed", "collision", "cargo_lost", "hold_s", "sample_count",
                                      "off_basket_floor_ticks", "basket_wall_ticks")})
    row["loading_samples"] = loading.get("sample_count")
    row["waypoints"] = len(r.get("planned_xy_m", []))
    distance = nav.get("distance_to_goal_m") if nav.get("actual_bed") else None
    shift = nav.get("max_cargo_shift_m") if r["departed"] else None
    tilt = nav.get("max_tilt_rad") if r["departed"] else None
    row.update(vision_mm=err.get("xy_error_mm"),
               stop_error_mm=1000 * distance if distance is not None else None,
               max_shift_mm=1000 * shift if shift is not None else None,
               max_tilt_deg=math.degrees(tilt) if tilt is not None else None,
               failure_stage=(r["first_failure"] or {}).get("stage"), expected=expected(r, folder),
               record=str((folder / "result.json").relative_to(ROOT)))
    for view in TRAY_VIEWS:
        errors = tray.get(view) or {}
        for unit, key in TRAY_ERRORS.items():
            row[f"{view}_{unit}"] = errors.get(key)
    fixed, wrist = row["tray_recheck_xy_mm"], row["tray_wrist_xy_mm"]
    row["tray_recheck_minus_wrist_xy_mm"] = fixed - wrist if None not in (fixed, wrist) else None
    # Bottle attitude is measured relative to the basket, separately from trunk tilt.
    transport = nav if r["departed"] else {}
    for column, value in (
            ("loading_max_bottle_tilt_deg", loading.get("max_bottle_tilt_rad")),
            ("max_bottle_tilt_deg", transport.get("max_bottle_tilt_rad")),
            ("final_bottle_tilt_deg", transport.get("bottle_tilt_rad"))):
        row[column] = math.degrees(value) if value is not None else None
    seat = transport.get("seat_offset_m")
    row["final_seat_offset_mm"] = 1000 * seat if seat is not None else None
    slam = r.get("slam") or {}
    evaluation = r.get("slam_evaluation_only") or {}
    row.update({f"slam_{key}": slam.get(key) for key in SLAM_COUNTS})
    row.update({f"slam_{key}": evaluation.get(key) for key in SLAM_ERRORS})
    odom, corrected = row["slam_last_odom_xy_mm"], row["slam_last_xy_mm"]
    row["odom_minus_slam_last_xy_mm"] = odom - corrected if None not in (odom, corrected) else None
    return row


def describe(values):
    values = [v for v in values if v is not None]
    if not values:
        return {"n": 0}
    return dict(n=len(values), mean=mean(values), sample_std=stdev(values) if len(values) > 1 else None,
                sample_variance=variance(values) if len(values) > 1 else None,
                min=min(values), max=max(values),
                mean_without_largest=mean(sorted(values)[:-1]) if len(values) > 1 else None)


def paired_errors(rows, first, second, *, include_worst=False):
    """Subtract paired errors (mm). Positive differences favour the second estimate.

    Both measurements must come from the same trial. Average complete repeats
    within each seed so they cannot increase the paired test's sample size.
    """
    name_a, key_a = first
    name_b, key_b = second
    by_seed = defaultdict(list)
    for row in rows:
        a, b = row.get(key_a), row.get(key_b)
        if row.get("seed") is not None and None not in (a, b):
            by_seed[row["seed"]].append((a, b))
    pairs = {seed: (mean(a for a, _ in values), mean(b for _, b in values))
             for seed, values in by_seed.items()}

    def compare(sample):
        gaps = [a - b for a, b in sample.values()]
        stats = describe(gaps)
        if not gaps:
            return stats
        dz = stats["mean"] / stats["sample_std"] if stats["sample_std"] else None
        stats.update(df=len(gaps)-1, cohen_dz=dz, paired_t=math.sqrt(len(gaps))*dz if dz is not None else None,
                     ties=gaps.count(0.))
        stats[f"{name_a}_mean_mm"] = mean(a for a, _ in sample.values())
        stats[f"{name_b}_mean_mm"] = mean(b for _, b in sample.values())
        stats[f"{name_a}_wins"] = sum(d < 0 for d in gaps)
        stats[f"{name_b}_wins"] = sum(d > 0 for d in gaps)
        return stats

    result = compare(pairs)
    result.update(seeds=sorted(pairs), matched_trials=sum(map(len, by_seed.values())))
    if len(pairs) > 1:
        # Each sensitivity check drops a whole pair, never two unmatched observations.
        checks = {"largest_abs_delta": lambda a, b: abs(a-b)}
        if include_worst:
            checks[f"worst_{name_a}"] = lambda a, b: a
            checks[f"worst_{name_b}"] = lambda a, b: b
        for name, score in checks.items():
            excluded = max(pairs, key=lambda seed: score(*pairs[seed]))
            reduced = compare({seed: pair for seed, pair in pairs.items() if seed != excluded})
            result[f"without_{name}"] = dict(removed_seed=excluded, **reduced)
    return result


def paired_tray_xy(rows):
    return paired_errors(rows, ("recheck", "tray_recheck_xy_mm"), ("wrist", "tray_wrist_xy_mm"),
                         include_worst=True)


def slam_totals(rows):
    """Count all scans but exclude each initial map-building scan from match attempts."""
    scans = [r for r in rows if r.get("slam_scans")]
    if not scans:
        return {"n": 0}
    totals = {key: sum(r[f"slam_{key}"] for r in scans)
              if all(r.get(f"slam_{key}") is not None for r in scans) else None
              for key in SLAM_COUNTS}
    attempts = totals["scans"] - len(scans)
    matches = totals["matches"]
    # This weights longer trips by their scan count. The corresponding
    # metrics.slam_mean_xy_mm.mean gives each trial equal weight.
    weighted = (sum(r["slam_mean_xy_mm"] * r["slam_scans"] for r in scans) / totals["scans"]
                if all(r.get("slam_mean_xy_mm") is not None for r in scans) else None)
    return dict(n=len(scans), **totals, match_attempts=attempts,
                match_rate=matches / attempts if attempts and matches is not None else None,
                scan_weighted_mean_xy_mm=weighted)


def summarize(rows):
    def rate(key, condition=None):
        group = [r for r in rows if condition is None or r[condition]]
        n = sum(bool(r[key]) for r in group)
        return dict(success=n, total=len(group), rate=n / len(group) if group else None)

    deviations = [r["travel_m"] - r["planned_length_m"] for r in rows if r["navigation_ok"]
                  and r["travel_m"] is not None and r["planned_length_m"] is not None]
    excess = describe(deviations)
    if excess.get("sample_std"):
        excess["cohen_dz"] = excess["mean"] / excess["sample_std"]
        excess["paired_t"] = math.sqrt(len(deviations)) * excess["cohen_dz"]
    excess["longer_count"] = sum(d > 0 for d in deviations)
    checks = {key: sum(r.get(key) or 0 for r in rows) for key in
              ("loading_samples", "sample_count", "off_basket_floor_ticks", "basket_wall_ticks")}
    counts = sorted({r.get("waypoints") for r in rows if r.get("waypoints")})
    times = {str(k): describe(r["navigation_s"] for r in rows if r["waypoints"] == k) for k in counts}
    return dict(total=len(rows), vision=rate("vision_ok", "vision_attempted"),
                grasp=rate("grasp_ok", "grasp_attempted"), loading=rate("loading_ok"),
                physics_checks=checks, travel_minus_plan_m=excess, navigation_s_by_waypoints=times,
                never_departed=sum(not r["departed"] for r in rows),
                navigation_departed=rate("navigation_ok", "departed"), navigation_all=rate("navigation_ok"),
                delivery=rate("passed"), manual_interventions=sum(r["manual_interventions"] for r in rows),
                automatic_retries=sum(r["automatic_retries"] for r in rows),
                successful_duration_s=describe([r["sim_duration_s"] for r in rows if r["passed"]]),
                tray_recheck_minus_wrist_xy_mm=paired_tray_xy(rows),
                slam_totals=slam_totals(rows),
                odom_minus_slam_last_xy_mm=paired_errors(
                    rows, ("odom", "slam_last_odom_xy_mm"), ("slam", "slam_last_xy_mm")),
                metrics={key: describe(r.get(key) for r in rows) for key in (
                    "handoff_s", "navigation_s", "sim_duration_s", "travel_m", "planned_length_m",
                    "vision_mm", "stop_error_mm", "max_shift_mm", "max_tilt_deg", *TRAY_METRICS,
                    "loading_max_bottle_tilt_deg", "max_bottle_tilt_deg", "final_bottle_tilt_deg",
                    "final_seat_offset_mm", *SLAM_METRICS)})


def plot_times(rows, path):
    import cv2
    import numpy as np
    from run_pick_place import save_rgb

    canvas = np.full((168 + 42 * len(rows), 940, 3), (248, 250, 252), dtype=np.uint8)
    ink, load, drive = (24, 48, 69), (43, 91, 156), (20, 147, 139)

    def label(x, y, s, color=ink, scale=.5, weight=1):
        cv2.putText(canvas, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, weight, cv2.LINE_AA)

    label(26, 36, "WARD DELIVERY    /    SIMULATION TIME (s)", scale=.75, weight=2)
    label(26, 74, "SEED    CAP       BED")
    label(240, 74, "RESET TO DISPATCH", load, .52, 2)
    label(478, 74, "DISPATCH TO STOP", drive, .52, 2)
    label(797, 74, "TOTAL    RESULT")
    max_time = max((r["sim_duration_s"] or 0) for r in rows)
    limit = max(10, math.ceil(max_time / 10) * 10)
    scale = 520 / limit
    for second in range(0, limit + 1, 10):
        x = 240 + round(second * scale)
        cv2.line(canvas, (x, 93), (x, canvas.shape[0] - 52), (204, 215, 224))
        label(x - 5, canvas.shape[0] - 25, str(second))
    for i, row in enumerate(rows):
        y = 116 + i * 42
        label(26, y + 5, str(row["seed"]))
        label(92, y + 5, row["target"].upper())
        label(182, y + 5, row["bed"][-2:])
        x = 240
        for key, color in (("handoff_s", load), ("navigation_s", drive)):
            seconds = row[key] or 0
            end = x + round(seconds * scale)
            if end > x:
                cv2.rectangle(canvas, (x, y - 13), (end, y + 13), color, -1)
            if end - x >= 60:
                label((x + end) // 2 - 20, y + 5, f"{seconds:.1f}", (255, 255, 255))
            x = end
        label(797, y + 5, f"{row['sim_duration_s']:.2f}" if row["sim_duration_s"] else "--")
        label(875, y + 5, "OK" if row["passed"] else "FAIL",
              drive if row["passed"] else (178, 53, 48), .52, 2)
    save_rgb(path, canvas)


def analyze(batch):
    batch = Path(batch).resolve()
    if not batch.is_relative_to((ROOT / "output" / "delivery").resolve()):
        raise ValueError("请提供项目 output/delivery 下的批次目录")
    manifest = json.loads((batch / "manifest.json").read_text(encoding="utf-8"))
    rows = []
    for case in manifest:
        folder = batch / case["round_id"]
        r = json.loads((folder / "result.json").read_text(encoding="utf-8"))
        if any(case[key] != r[key] for key in case):
            raise ValueError(f"回合与清单不匹配 {folder}")
        rows.append(row_for(r, folder))
    if not rows or len(set(r["round_id"] for r in rows)) != len(rows):
        raise ValueError("空批次或重复回合")
    with (batch / "trials.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(checks_passed=sum(r["expected"] for r in rows), total=len(rows), trials=rows)
    normal = [r for r in rows if r["scenario"] == "normal"]
    if normal:
        summary["normal"] = summarize(normal)
        plot_times(normal, batch / "times.png")
    write_json(batch / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, help="含 manifest.json 的批次目录")
    args = parser.parse_args()
    use_project_environment()
    report = analyze(args.batch)
    print(f"用例符合预期 {report['checks_passed']}/{report['total']}  {args.batch / 'summary.json'}")
