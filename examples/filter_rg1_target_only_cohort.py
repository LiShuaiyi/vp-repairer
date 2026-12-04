#!/usr/bin/env python3
"""Build an RG1 cohort that excludes cross-vehicle repair rejections.

This is an experiment-scope filter: it keeps cases where the repaired
trajectory is validated against the originally selected RG1 target and removes
cases whose dynamically feasible candidate is first rejected because another
vehicle becomes the monitor's active object.
"""

import argparse
import csv
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidates",
        type=Path,
        default=REPO_ROOT / "output/bridge_candidates_rg1_extended60.csv",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=REPO_ROOT
        / "output/vp_bridge_results_rg1_extended60_same_lane_refined.csv",
    )
    parser.add_argument(
        "--monitor-rejections",
        type=Path,
        default=REPO_ROOT
        / "output/rg1_extended60_same_lane_refined_monitor_rejections.csv",
    )
    parser.add_argument(
        "--candidates-output",
        type=Path,
        default=REPO_ROOT
        / "output/bridge_candidates_rg1_extended60_target_only.csv",
    )
    parser.add_argument(
        "--results-output",
        type=Path,
        default=REPO_ROOT
        / "output/vp_bridge_results_rg1_extended60_same_lane_refined_target_only.csv",
    )
    parser.add_argument(
        "--excluded-output",
        type=Path,
        default=REPO_ROOT
        / "output/rg1_extended60_target_only_excluded_cases.csv",
    )
    return parser.parse_args()


def read_rows(path):
    with path.open(newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        return list(reader), list(reader.fieldnames or ())


def write_rows(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def case_key(row):
    return str(row["scenario_id"]), int(row["ego_id"])


def is_true(value):
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def main():
    args = parse_args()
    rejection_rows, rejection_fields = read_rows(args.monitor_rejections)
    excluded_keys = {
        case_key(row)
        for row in rejection_rows
        if is_true(row.get("different_target", False))
    }
    if not excluded_keys:
        raise RuntimeError("No cross-vehicle monitor rejections were found")

    candidate_rows, candidate_fields = read_rows(args.candidates)
    result_rows, result_fields = read_rows(args.results)
    filtered_candidates = [
        row for row in candidate_rows if case_key(row) not in excluded_keys
    ]
    filtered_results = [
        row for row in result_rows if case_key(row) not in excluded_keys
    ]

    unique_rejections = {}
    for row in rejection_rows:
        key = case_key(row)
        if key in excluded_keys and key not in unique_rejections:
            unique_rejections[key] = row
    excluded_rows = [unique_rejections[key] for key in sorted(unique_rejections)]

    write_rows(args.candidates_output, candidate_fields, filtered_candidates)
    write_rows(args.results_output, result_fields, filtered_results)
    write_rows(args.excluded_output, rejection_fields, excluded_rows)

    successes = sum(is_true(row.get("success", False)) for row in filtered_results)
    selected_candidates_before = sum(
        is_true(row.get("candidate", False)) for row in candidate_rows
    )
    selected_candidates_after = sum(
        is_true(row.get("candidate", False)) for row in filtered_candidates
    )
    print(
        f"excluded={len(excluded_keys)} "
        f"screen_rows={len(filtered_candidates)}/{len(candidate_rows)} "
        f"selected_candidates={selected_candidates_after}/"
        f"{selected_candidates_before} "
        f"results={len(filtered_results)}/{len(result_rows)} "
        f"successes={successes}/{len(filtered_results)}"
    )


if __name__ == "__main__":
    main()
