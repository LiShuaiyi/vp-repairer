#!/usr/bin/env python3
"""Run fixed-endpoint VP bridge repair on screened candidate scenarios."""

import argparse
import csv
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import batch_test_vp_repairer_all_rules_updated as batch


SCREEN_COLUMNS = (
    "first_violation_index",
    "last_violation_index",
    "recovery_index",
    "compliant_suffix_steps",
    "violation_intervals",
    "minimum_robustness",
    "terminal_robustness",
    "k_L",
    "k_R",
    "highd_append_steps",
    "highd_backfill_prefix",
    "highd_target_final_step",
    "highd_window_start_step",
    "full_target_horizon",
)


def _is_true(value):
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--candidates",
        type=Path,
        default=REPO_ROOT / "output/bridge_repair_candidates.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "output/vp_bridge_results.csv",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument(
        "--free-terminal-acceleration",
        action="store_true",
        help="Fix only terminal position/velocity, not incoming acceleration.",
    )
    parser.add_argument(
        "--append-highd-steps",
        type=int,
        default=0,
        help="Append exact raw highD samples; no trajectory extrapolation.",
    )
    parser.add_argument(
        "--terminal-position-tolerance",
        type=float,
        default=0.0,
        help="Allowed longitudinal terminal-position deviation in metres.",
    )
    parser.add_argument(
        "--terminal-velocity-tolerance",
        type=float,
        default=0.0,
        help="Allowed terminal-speed deviation in metres per second.",
    )
    parser.add_argument(
        "--highd-raw-root",
        type=Path,
        default=Path("/data_linux/Lab/highD-cr-scenarios/highd"),
    )
    parser.add_argument(
        "--backfill-prefix",
        action="store_true",
        help="Backfill missing future samples with exact raw prefix samples.",
    )
    parser.add_argument(
        "--target-final-step",
        type=int,
        default=None,
        help="Require every extended ego trajectory to end at this index.",
    )
    parser.add_argument(
        "--window-start-step",
        type=int,
        default=0,
        help="Shift the fixed-length raw highD window forward in the source.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.environ[batch.VP_BRIDGE_MODE_ENV] = "1"
    os.environ[batch.VP_SAT_SOLVER_MODE_ENV] = "domain_dpll"
    os.environ[batch.VP_BRIDGE_FIX_TERMINAL_ACCELERATION_ENV] = (
        "0" if args.free_terminal_acceleration else "1"
    )
    os.environ[batch.VP_BRIDGE_TERMINAL_POSITION_TOLERANCE_ENV] = str(
        max(0.0, args.terminal_position_tolerance)
    )
    os.environ[batch.VP_BRIDGE_TERMINAL_VELOCITY_TOLERANCE_ENV] = str(
        max(0.0, args.terminal_velocity_tolerance)
    )
    os.environ[batch.VP_HIGHD_APPEND_STEPS_ENV] = str(args.append_highd_steps)
    os.environ[batch.VP_HIGHD_RAW_ROOT_ENV] = str(args.highd_raw_root)
    os.environ[batch.VP_HIGHD_ALLOW_PARTIAL_ENV] = "1"
    os.environ[batch.VP_HIGHD_BACKFILL_PREFIX_ENV] = (
        "1" if args.backfill_prefix else "0"
    )
    if args.target_final_step is None:
        os.environ.pop(batch.VP_HIGHD_TARGET_FINAL_STEP_ENV, None)
    else:
        os.environ[batch.VP_HIGHD_TARGET_FINAL_STEP_ENV] = str(
            args.target_final_step
        )
    os.environ[batch.VP_HIGHD_WINDOW_START_STEP_ENV] = str(
        args.window_start_step
    )

    with args.candidates.open(newline="") as csv_file:
        candidates = [
            row for row in csv.DictReader(csv_file) if _is_true(row["candidate"])
        ]
    if args.limit is not None:
        candidates = candidates[: args.limit]

    results = []
    for index, row in enumerate(candidates, start=1):
        group = row["group"]
        case = {
            "scenario_id": row["scenario_id"],
            "scenario_path": row["scenario_path"],
            "ego_id": int(row["ego_id"]),
            "rule": row["rule"],
        }
        print(
            f"[bridge {index}/{len(candidates)}] {group} "
            f"{case['scenario_id']} ego={case['ego_id']}",
            flush=True,
        )
        result = batch.run_case_isolated(group, case, "vp", args.timeout)
        for column in SCREEN_COLUMNS:
            result[f"screen_{column}"] = row.get(column, "")
        results.append(result)
        print(
            f"[bridge {index}/{len(candidates)}] "
            f"success={result['success']} error={result['error']}",
            flush=True,
        )

    output_columns = list(batch.FIELDNAMES) + [
        f"screen_{column}" for column in SCREEN_COLUMNS
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=output_columns)
        writer.writeheader()
        writer.writerows(results)
    successes = sum(_is_true(result["success"]) for result in results)
    print(
        f"[bridge] wrote {len(results)} rows ({successes} successful) "
        f"to {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
