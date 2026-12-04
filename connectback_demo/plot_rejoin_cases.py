#!/usr/bin/env python3
"""Re-run selected connect-back attempts and plot their longitudinal profiles.

Each case is given as ``group:scenario_id:ego_id:rule`` and the attempts are
read from a ``*_summary.csv`` written by ``run_rejoin_scan.py`` (one-sided,
earliest time-indexed rejoin, and minimum-delay rejoin when available).
"""

import argparse
import contextlib
import csv
import os
import sys
from pathlib import Path

import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
for path in (REPO_ROOT, REPO_ROOT / "examples"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def project_to_polyline(points, polyline):
    """Arc-length coordinate of each point on the nominal polyline."""
    seg = np.diff(polyline, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.concatenate(([0.0], np.cumsum(seg_len)))
    result = []
    for p in points:
        best, best_s = np.inf, 0.0
        for i, (a, d, length) in enumerate(zip(polyline[:-1], seg, seg_len)):
            if length <= 1e-9:
                continue
            u = float(np.clip(np.dot(p - a, d) / length**2, 0.0, 1.0))
            dist = np.linalg.norm(a + u * d - p)
            if dist < best:
                best, best_s = dist, cum[i] + u * length
        result.append(best_s)
    return np.asarray(result)


def run_attempts(group, case, attempts, limits):
    import batch_test_vp_repairer_all_rules_updated as batch
    import crrepairer.smt.monitor_wrapper as monitor_wrapper
    from crrepairer.smt.monitor_wrapper import STLRuleMonitor
    from crrepairer.utils.repair import retrieve_ego_vehicle

    from connectback_demo.rejoin_repairer import RejoinVPTrajectoryRepairer

    spec = batch.RULE_SPECS[group]
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        config = batch.build_config(
            group, case, "vp", spec["vp_planner"], spec["vp_constraint_mode"]
        )
        if limits:
            q = config.vehicle.qp_veh_config
            q.a_lon_min, q.a_lon_max, q.j_lon_min, q.j_lon_max = limits
        ego = retrieve_ego_vehicle(config)
        original = batch.patch_rtamt_bound_alignment_for_batch(config)
        try:
            monitor = STLRuleMonitor(config)
        finally:
            if original is not None:
                monitor_wrapper.get_traffic_rule_config = original
        repairer = RejoinVPTrajectoryRepairer(monitor, ego, config)
        batch.disable_visualization(repairer)
        nominal = [ego.initial_state] + list(ego.prediction.trajectory.state_list)
        results = {"nominal": nominal}
        for label, bridge, rejoin in attempts:
            config.repair.bridge_mode = bridge
            if rejoin is None:
                repairer.clear_rejoin()
            else:
                repairer.set_rejoin(*rejoin)
            trajectory = repairer.repair(check_flag=True)
            if trajectory is not None:
                results[label] = trajectory.state_list
    return results, float(config.scenario.dt)


def plot_case(title, results, dt, markers, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nominal = results["nominal"]
    polyline = np.asarray([s.position for s in nominal], dtype=float)
    s_nom = project_to_polyline(polyline, polyline)
    t = np.arange(len(nominal)) * dt
    styles = {
        "nominal": dict(color="black", lw=2.0, ls="--"),
        "one-sided": dict(color="#d62728", lw=1.6),
        "rejoin (time-indexed)": dict(color="#1f77b4", lw=1.6),
        "rejoin at T": dict(color="#9467bd", lw=1.2, ls=":"),
        "delayed rejoin": dict(color="#2ca02c", lw=1.6),
    }
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 7.2), sharex=True)
    for label, states in results.items():
        positions = np.asarray([s.position for s in states], dtype=float)
        velocities = np.asarray([float(s.velocity) for s in states])
        s = project_to_polyline(positions, polyline)
        n = min(len(s), len(s_nom))
        axes[0].plot(t[:n], s[:n] - s_nom[:n], label=label, **styles.get(label, {}))
        axes[1].plot(t[: len(velocities)], velocities, **styles.get(label, {}))
        acc = np.diff(velocities) / dt
        axes[2].plot(t[1 : len(velocities)], acc, **styles.get(label, {}))
    for label, index in markers.items():
        for ax in axes:
            ax.axvline(index * dt, color=styles.get(label, {}).get("color", "gray"),
                       alpha=0.35, lw=1.0)
    axes[0].set_ylabel("s - s_nom [m]")
    axes[1].set_ylabel("v [m/s]")
    axes[2].set_ylabel("a [m/s^2]")
    axes[2].set_xlabel("t [s]")
    axes[0].set_title(title, fontsize=9)
    axes[0].legend(fontsize=7, loc="best")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--limits", default="")
    parser.add_argument("--output-dir", type=Path, default=DEMO_DIR / "results" / "figures")
    parser.add_argument("--append-highd-steps", type=int, default=0)
    parser.add_argument("--backfill-prefix", action="store_true")
    parser.add_argument("--target-final-step", type=int, default=None)
    args = parser.parse_args()
    # Same environment contract as run_rejoin_scan.py.
    os.environ["CRREPAIR_VP_BRIDGE_MODE"] = "1"
    os.environ["CRREPAIR_VP_SAT_SOLVER_MODE"] = "domain_dpll"
    os.environ["CRREPAIR_VP_BRIDGE_FIX_TERMINAL_ACCELERATION"] = "0"
    os.environ["CRREPAIR_VP_HIGHD_APPEND_STEPS"] = str(args.append_highd_steps)
    os.environ["CRREPAIR_VP_HIGHD_ALLOW_PARTIAL"] = "1"
    os.environ["CRREPAIR_VP_HIGHD_BACKFILL_PREFIX"] = "1" if args.backfill_prefix else "0"
    if args.target_final_step is not None:
        os.environ["CRREPAIR_VP_HIGHD_TARGET_FINAL_STEP"] = str(args.target_final_step)
    limits = [float(x) for x in args.limits.split(",")] if args.limits else None
    with args.summary.open(newline="") as handle:
        summaries = {
            (r["group"], r["scenario_id"], str(r["ego_id"])): r
            for r in csv.DictReader(handle)
        }
    for spec in args.cases:
        group, scenario_id, ego_id, rule = spec.split(":")
        row = summaries[(group, scenario_id, ego_id)]
        attempts = [("one-sided", False, None)]
        markers = {}
        horizon = int(row["horizon"])
        if row.get("rejoin_at_end_success") == "True":
            attempts.append(("rejoin at T", True, (horizon, 0)))
        if row.get("rejoin_success") == "True":
            c = int(row["rejoin_index"])
            attempts.append(("rejoin (time-indexed)", True, (c, 0)))
            markers["rejoin (time-indexed)"] = c
        if row.get("delay_success") == "True":
            c, d = int(row["delay_rejoin_index"]), int(row["delay"])
            attempts.append(("delayed rejoin", True, (c, d)))
            markers["delayed rejoin"] = c
        case = {"scenario_id": scenario_id, "scenario_path": row.get("scenario_path", ""),
                "ego_id": int(ego_id), "rule": rule}
        results, dt = run_attempts(group, case, attempts, limits)
        title = (f"{group} {scenario_id} ego {ego_id}: "
                 + ", ".join(f"{k}@{v}" for k, v in markers.items()))
        plot_case(title, results, dt, markers,
                  args.output_dir / f"{group}_{scenario_id}_{ego_id}.png")
        print(f"plotted {group} {scenario_id} ego {ego_id}: {sorted(results)}", flush=True)


if __name__ == "__main__":
    main()
