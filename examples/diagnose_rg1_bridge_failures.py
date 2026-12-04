#!/usr/bin/env python3
"""Replay failed RG1 bridge cases and classify the dominant failure stage."""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        default=REPO_ROOT / "output/vp_bridge_results_rg1_extended60_current.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "output/rg1_extended60_failure_diagnostics.csv",
    )
    parser.add_argument("--timeout", type=int, default=300)
    return parser.parse_args()


def is_true(value):
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def main():
    args = parse_args()
    with args.results.open(newline="") as csv_file:
        failed = [
            row for row in csv.DictReader(csv_file) if not is_true(row["success"])
        ]

    diagnostics = []
    for index, row in enumerate(failed, start=1):
        case = {
            "scenario_id": row["scenario_id"],
            "scenario_path": row.get("scenario_path", ""),
            "ego_id": int(row["ego_id"]),
            "rule": "R_G1",
        }
        env = os.environ.copy()
        env.update(
            {
                "MPLCONFIGDIR": "/tmp/matplotlib-cache",
                "CRREPAIR_VP_BRIDGE_MODE": "1",
                "CRREPAIR_VP_SAT_SOLVER_MODE": "domain_dpll",
                "CRREPAIR_VP_BRIDGE_FIX_TERMINAL_ACCELERATION": "0",
                "CRREPAIR_VP_HIGHD_APPEND_STEPS": "40",
                "CRREPAIR_VP_HIGHD_RAW_ROOT": "/data_linux/Lab/highD-cr-scenarios/highd",
                "CRREPAIR_VP_HIGHD_ALLOW_PARTIAL": "1",
                "CRREPAIR_VP_FEASIBILITY_DEBUG": "1",
            }
        )
        command = [
            sys.executable,
            str(REPO_ROOT / "examples/batch_test_vp_repairer_all_rules_updated.py"),
            "--case",
            "rg1",
            "vp",
            json.dumps(case),
        ]
        try:
            completed = subprocess.run(
                command,
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=args.timeout,
            )
            output = completed.stdout + "\n" + completed.stderr
        except subprocess.TimeoutExpired as exc:
            output = (exc.stdout or "") + "\n" + (exc.stderr or "")

        coupled = re.findall(
            r"coupled safe-distance feasibility diagnostic: rows=(\d+), "
            r"base_without_safe_distance=(True|False), "
            r"first_infeasible_lp_index=([^\s]+)",
            output,
        )
        candidate_tvs = re.findall(
            r"candidate remains non-compliant \(updated TV=([^\)]+)\)",
            output,
        )
        bridge_lp_failures = output.count(
            "bridge LP is infeasible for this temporal SAT model"
        )
        unsupported_models = output.count("rejecting unsupported SAT model")
        if coupled:
            category = "safe_distance_dynamic_infeasible"
        elif candidate_tvs:
            category = "lp_feasible_monitor_rejected"
        elif bridge_lp_failures:
            category = "other_bridge_lp_infeasible"
        elif unsupported_models:
            category = "unsupported_sat_models"
        else:
            category = "unclassified"
        first_coupled = coupled[0] if coupled else ("", "", "")
        diagnostic = {
            "scenario_id": row["scenario_id"],
            "ego_id": row["ego_id"],
            "category": category,
            "safe_distance_rows": first_coupled[0],
            "base_without_safe_distance_feasible": first_coupled[1],
            "first_infeasible_lp_index": first_coupled[2],
            "monitor_rejection_tvs": ";".join(candidate_tvs),
            "bridge_lp_failures": bridge_lp_failures,
            "unsupported_models": unsupported_models,
        }
        diagnostics.append(diagnostic)
        print(
            f"[{index}/{len(failed)}] {row['scenario_id']} ego={row['ego_id']} "
            f"{category}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(diagnostics[0]))
        writer.writeheader()
        writer.writerows(diagnostics)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
