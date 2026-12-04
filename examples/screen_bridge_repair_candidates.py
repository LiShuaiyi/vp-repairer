#!/usr/bin/env python3
"""Select trajectories whose traffic-rule violation is confined to the middle.

The bridge-repair experiment keeps the first and last state fixed.  A useful
input case must therefore contain at least one rule violation, start in a
compliant state, and recover early enough to leave a non-empty compliant
suffix.  This script evaluates the same paper cohorts and monitor
configuration as ``batch_test_vp_repairer_all_rules_updated.py`` and records
the complete violation intervals rather than only the first TV.
"""

import argparse
import csv
import math
import os
import sys
import traceback
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "examples") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "examples"))

import crrepairer.smt.monitor_wrapper as monitor_wrapper
from crrepairer.smt.monitor_wrapper import STLRuleMonitor
from batch_test_vp_repairer_all_rules_updated import (
    RULE_SPECS,
    build_config,
    configure_in3_rule_variant,
    load_group_cases,
)
from batch_test_vp_repairer_in3_in5_generated import (
    patch_rtamt_bound_alignment_for_batch,
)


FIELDNAMES = (
    "group",
    "scenario_id",
    "scenario_path",
    "ego_id",
    "rule",
    "dt",
    "trace_length",
    "trace_start_time_step",
    "first_violation_index",
    "last_violation_index",
    "recovery_index",
    "compliant_suffix_steps",
    "compliant_suffix_seconds",
    "violation_intervals",
    "minimum_robustness",
    "terminal_robustness",
    "monitor_tv",
    "monitor_future_steps",
    "k_L",
    "k_R",
    "highd_append_steps",
    "highd_backfill_prefix",
    "highd_target_final_step",
    "highd_window_start_step",
    "full_target_horizon",
    "candidate",
    "rejection_reason",
    "error",
)


def contiguous_intervals(indices):
    """Return inclusive intervals for sorted integer indices."""
    indices = [int(index) for index in indices]
    if not indices:
        return []
    intervals = []
    start = previous = indices[0]
    for index in indices[1:]:
        if index != previous + 1:
            intervals.append((start, previous))
            start = index
        previous = index
    intervals.append((start, previous))
    return intervals


def classify_middle_violation(
    rule_robustness,
    dt,
    tolerance=0.0,
    min_suffix_steps=1,
    min_suffix_seconds=0.0,
):
    """Classify a robustness trace for the fixed-endpoint experiment.

    Multiple rows represent a conjunction of rules.  A time step violates the
    conjunction if any row has robustness below ``-tolerance``.
    """
    values = np.asarray(rule_robustness, dtype=float)
    if values.ndim == 1:
        values = values[np.newaxis, :]
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("rule robustness must be a non-empty 1D/2D trace")

    combined = np.min(values, axis=0)
    violation_indices = np.flatnonzero(combined < -float(tolerance))
    required_suffix_steps = max(
        int(min_suffix_steps),
        int(math.ceil(float(min_suffix_seconds) / float(dt) - 1e-9)),
    )
    result = {
        "trace_length": int(combined.size),
        "first_violation_index": "",
        "last_violation_index": "",
        "recovery_index": "",
        "compliant_suffix_steps": 0,
        "compliant_suffix_seconds": 0.0,
        "violation_intervals": "",
        "minimum_robustness": float(np.min(combined)),
        "terminal_robustness": float(combined[-1]),
        "k_L": 0,
        "k_R": int(combined.size - 1),
        "candidate": False,
        "rejection_reason": "",
    }
    if not violation_indices.size:
        result["rejection_reason"] = "no_violation"
        return result

    first = int(violation_indices[0])
    last = int(violation_indices[-1])
    recovery = last + 1
    suffix_steps = int(combined.size - recovery)
    result.update(
        {
            "first_violation_index": first,
            "last_violation_index": last,
            "recovery_index": recovery,
            "compliant_suffix_steps": suffix_steps,
            "compliant_suffix_seconds": suffix_steps * float(dt),
            "violation_intervals": ";".join(
                f"{start}:{end}"
                for start, end in contiguous_intervals(violation_indices)
            ),
        }
    )
    if first == 0:
        result["rejection_reason"] = "initial_state_violates"
    elif last == combined.size - 1:
        result["rejection_reason"] = "terminal_state_violates"
    elif suffix_steps < required_suffix_steps:
        result["rejection_reason"] = (
            f"suffix_too_short:{suffix_steps}<{required_suffix_steps}"
        )
    elif not np.all(combined[recovery:] >= -float(tolerance)):
        # This should be implied by selecting the last violation, but keep the
        # explicit assertion in the output contract used by later experiments.
        result["rejection_reason"] = "suffix_not_continuously_compliant"
    else:
        result["candidate"] = True
    return result


def screen_case(group, case, args):
    row = {field: "" for field in FIELDNAMES}
    row.update(
        {
            "group": group,
            "scenario_id": case["scenario_id"],
            "scenario_path": case["scenario_path"],
            "ego_id": case["ego_id"],
            "rule": case["rule"],
            "candidate": False,
        }
    )
    try:
        spec = RULE_SPECS[group]
        config = build_config(
            group,
            case,
            "vp",
            spec["vp_planner"],
            spec["vp_constraint_mode"],
        )
        original_get_config = patch_rtamt_bound_alignment_for_batch(config)
        try:
            monitor = STLRuleMonitor(config)
        finally:
            if original_get_config is not None:
                monitor_wrapper.get_traffic_rule_config = original_get_config

        classification = classify_middle_violation(
            monitor.rob_rule,
            dt=float(config.scenario.dt),
            tolerance=args.tolerance,
            min_suffix_steps=args.min_suffix_steps,
            min_suffix_seconds=args.min_suffix_seconds,
        )
        row.update(classification)
        target_trace_length = (
            args.target_final_step + 1
            if args.target_final_step is not None
            else None
        )
        row.update(
            {
                "dt": float(config.scenario.dt),
                "trace_start_time_step": int(monitor.start_time_step),
                "monitor_tv": monitor.tv_time_step,
                "monitor_future_steps": monitor.future_time_step,
                "highd_append_steps": args.append_highd_steps,
                "highd_backfill_prefix": args.backfill_prefix,
                "highd_target_final_step": (
                    args.target_final_step
                    if args.target_final_step is not None
                    else ""
                ),
                "highd_window_start_step": args.window_start_step,
                "full_target_horizon": (
                    classification["trace_length"] == target_trace_length
                    if target_trace_length is not None
                    else ""
                ),
            }
        )
    except Exception as exc:
        row["rejection_reason"] = "monitor_error"
        row["error"] = f"{type(exc).__name__}: {exc}"
        if args.tracebacks:
            traceback.print_exc()
    return row


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--groups",
        default="in3,in5,rg2,in1,in4,rg1,rg3,rg1_rg3",
        help="Comma-separated groups from the unified paper cohort.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "output/bridge_repair_candidates.csv",
    )
    parser.add_argument("--limit-per-group", type=int, default=None)
    parser.add_argument("--stop-after-candidates", type=int, default=None)
    parser.add_argument("--min-suffix-steps", type=int, default=3)
    parser.add_argument("--min-suffix-seconds", type=float, default=0.0)
    parser.add_argument("--tolerance", type=float, default=0.0)
    parser.add_argument(
        "--append-highd-steps",
        type=int,
        default=0,
        help="Append exact raw highD samples; no trajectory extrapolation.",
    )
    parser.add_argument(
        "--highd-raw-root",
        type=Path,
        default=Path("/data_linux/Lab/highD-cr-scenarios/highd"),
    )
    parser.add_argument(
        "--backfill-prefix",
        action="store_true",
        help=(
            "Use exact raw samples before the converted window when the ego "
            "track has too few future samples."
        ),
    )
    parser.add_argument(
        "--target-final-step",
        type=int,
        default=None,
        help="Require the extended ego trajectory to end at this time index.",
    )
    parser.add_argument(
        "--window-start-step",
        type=int,
        default=0,
        help=(
            "Shift the fixed-length raw highD window forward by this many "
            "source samples and reset its time index to zero."
        ),
    )
    parser.add_argument(
        "--in3-rule-variant", choices=("full", "hand_draft"), default="full"
    )
    parser.add_argument("--tracebacks", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    os.environ["CRREPAIR_VP_BRIDGE_MODE"] = "1"
    os.environ["CRREPAIR_VP_HIGHD_APPEND_STEPS"] = str(args.append_highd_steps)
    os.environ["CRREPAIR_VP_HIGHD_RAW_ROOT"] = str(args.highd_raw_root)
    os.environ["CRREPAIR_VP_HIGHD_ALLOW_PARTIAL"] = "1"
    os.environ["CRREPAIR_VP_HIGHD_BACKFILL_PREFIX"] = (
        "1" if args.backfill_prefix else "0"
    )
    if args.target_final_step is None:
        os.environ.pop("CRREPAIR_VP_HIGHD_TARGET_FINAL_STEP", None)
    else:
        os.environ["CRREPAIR_VP_HIGHD_TARGET_FINAL_STEP"] = str(
            args.target_final_step
        )
    os.environ["CRREPAIR_VP_HIGHD_WINDOW_START_STEP"] = str(
        args.window_start_step
    )
    configure_in3_rule_variant(args.in3_rule_variant)
    groups = [item.strip() for item in args.groups.split(",") if item.strip()]
    unknown = [group for group in groups if group not in RULE_SPECS]
    if unknown:
        raise ValueError(f"unknown groups: {unknown}")

    rows = []
    candidate_count = 0
    for group in groups:
        cases = load_group_cases(group)
        if args.limit_per_group is not None:
            cases = cases[: args.limit_per_group]
        print(f"[{group}] screening {len(cases)} cases", flush=True)
        for index, case in enumerate(cases, start=1):
            row = screen_case(group, case, args)
            rows.append(row)
            candidate_count += int(bool(row["candidate"]))
            write_rows(args.output, rows)
            print(
                f"[{group}] {index}/{len(cases)} candidate={row['candidate']} "
                f"violations={row['violation_intervals']} "
                f"suffix={row['compliant_suffix_steps']} "
                f"total_candidates={candidate_count}",
                flush=True,
            )
            if (
                args.stop_after_candidates is not None
                and candidate_count >= args.stop_after_candidates
            ):
                print(f"wrote {len(rows)} rows to {args.output}", flush=True)
                return
    print(f"wrote {len(rows)} rows to {args.output}", flush=True)


if __name__ == "__main__":
    main()
