#!/usr/bin/env python3
"""Inspect dynamically feasible RG1 bridge candidates rejected by the monitor."""

import argparse
import csv
import sys
from pathlib import Path
from types import SimpleNamespace


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import crrepairer.smt.monitor_wrapper as monitor_wrapper

import batch_test_vp_repairer_all_rules_updated as batch
from crrepairer.repairer.vp_repairer import VPTrajectoryRepairer
from crrepairer.smt.monitor_wrapper import STLRuleMonitor
from crrepairer.utils.repair import retrieve_ego_vehicle
from visualize_rg1_bridge_animation import (
    capture_bridge_candidates,
    evaluate_rule_trace,
    other_id_at,
)

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--diagnostics",
        type=Path,
        default=REPO_ROOT
        / "output/rg1_extended60_same_lane_refined_failure_diagnostics.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT
        / "output/rg1_extended60_same_lane_refined_monitor_rejections.csv",
    )
    return parser.parse_args()


def build_repairer(scenario_id, ego_id):
    args = SimpleNamespace(
        scenario_id=scenario_id,
        ego_id=int(ego_id),
        append_highd_steps=40,
    )
    # Use the same configuration as the production batch, including a free
    # terminal acceleration and the inexpensive interval-box projection.
    from visualize_rg1_bridge_animation import make_config

    config = make_config(args)
    ego_vehicle = retrieve_ego_vehicle(config)
    original_get_config = batch.patch_rtamt_bound_alignment_for_batch(config)
    try:
        rule_monitor = STLRuleMonitor(config)
    finally:
        if original_get_config is not None:
            monitor_wrapper.get_traffic_rule_config = original_get_config
    repairer = VPTrajectoryRepairer(rule_monitor, ego_vehicle, config)
    batch.disable_visualization(repairer)
    return repairer


def main():
    args = parse_args()
    with args.diagnostics.open(newline="") as csv_file:
        cases = [
            row
            for row in csv.DictReader(csv_file)
            if row["category"] == "lp_feasible_monitor_rejected"
        ]

    rows = []
    for index, case in enumerate(cases, start=1):
        repairer = build_repairer(case["scenario_id"], case["ego_id"])
        original_target_id = repairer.rule_monitor.other_id
        candidates = capture_bridge_candidates(repairer)
        for candidate_index, candidate in enumerate(candidates, start=1):
            trace, other_ids = evaluate_rule_trace(
                repairer, candidate["trajectory"].state_list
            )
            terminal_robustness = float(trace[-1])
            terminal_other_id = other_id_at(other_ids, len(other_ids) - 1)
            candidate_violating_id = candidate["violating_id"]
            rows.append(
                {
                    "scenario_id": case["scenario_id"],
                    "ego_id": case["ego_id"],
                    "candidate_index": candidate_index,
                    "original_target_id": original_target_id,
                    "candidate_tv": candidate["updated_tv"],
                    "candidate_violating_id": candidate_violating_id,
                    "different_target": (
                        candidate_violating_id is not None
                        and int(candidate_violating_id) != int(original_target_id)
                    ),
                    "terminal_robustness": terminal_robustness,
                    "terminal_violating": terminal_robustness < 0.0,
                    "terminal_other_id": terminal_other_id,
                    "terminal_different_target": (
                        terminal_other_id is not None
                        and int(terminal_other_id) != int(original_target_id)
                    ),
                    "selected": ";".join(candidate["selected"]),
                }
            )
        print(
            f"[{index}/{len(cases)}] {case['scenario_id']} ego={case['ego_id']} "
            f"target={original_target_id} candidates={len(candidates)}",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with args.output.open("w", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"wrote {args.output} rows={len(rows)}", flush=True)


if __name__ == "__main__":
    main()
