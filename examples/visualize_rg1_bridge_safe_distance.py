#!/usr/bin/env python3
"""Visualize RG1 bridge reachability and safe-distance infeasibility."""

import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "examples") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "examples"))

import batch_test_vp_repairer_all_rules_updated as batch
from crrepairer.repairer.vp.constraints import VPConstraintExtraction
from crrepairer.repairer.vp.optimization import VPOptimization


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario-id", default="DEU_LocationALower-11_131_T-1"
    )
    parser.add_argument("--ego-id", type=int, default=18)
    parser.add_argument("--append-highd-steps", type=int, default=40)
    parser.add_argument("--violation-start", type=int, default=9)
    parser.add_argument("--violation-end", type=int, default=22)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT
        / "output/rg1_bridge_safe_distance_11_131_ego18.png",
    )
    return parser.parse_args()


def safe_caps(rows, velocities, horizon):
    caps = np.full(horizon, np.nan, dtype=float)
    for index in range(horizon):
        candidates = [
            bound - coefficient * velocities[index]
            for row_index, coefficient, bound in rows
            if int(row_index) == index
        ]
        if candidates:
            caps[index] = min(candidates)
    return caps


def compress_lead_timeline(lead_ids):
    active = [(time, ids) for time, ids in sorted(lead_ids.items()) if ids]
    if not active:
        return "none"
    runs = []
    run_start, run_end, run_ids = active[0][0], active[0][0], active[0][1]
    for time, ids in active[1:]:
        if time == run_end + 1 and ids == run_ids:
            run_end = time
            continue
        runs.append((run_start, run_end, run_ids))
        run_start, run_end, run_ids = time, time, ids
    runs.append((run_start, run_end, run_ids))
    return ", ".join(
        f"t{start}{f'-{end}' if end != start else ''}:"
        f"{'/'.join(map(str, ids))}"
        for start, end, ids in runs
    )


def main():
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    os.environ[batch.VP_BRIDGE_MODE_ENV] = "1"
    os.environ[batch.VP_SAT_SOLVER_MODE_ENV] = "domain_dpll"
    os.environ[batch.VP_BRIDGE_FIX_TERMINAL_ACCELERATION_ENV] = "0"
    os.environ[batch.VP_HIGHD_APPEND_STEPS_ENV] = str(args.append_highd_steps)
    os.environ[batch.VP_HIGHD_RAW_ROOT_ENV] = str(
        Path("/data_linux/Lab/highD-cr-scenarios/highd")
    )
    os.environ[batch.VP_HIGHD_ALLOW_PARTIAL_ENV] = "1"

    captured = {}
    lead_ids = {}
    original_solver = VPOptimization._solve_velocity_planning_lp
    original_leads = VPConstraintExtraction._rg1_safe_distance_lead_ids

    def record_leads(self, time_step):
        result = original_leads(self, time_step)
        if (
            getattr(self, "_vp_repair_mode", "") == "bridge"
            and result is not None
        ):
            lead_ids.setdefault(int(time_step), tuple(result))
        return result

    def capture_solver(self, *solver_args, **solver_kwargs):
        rows = tuple(getattr(self, "_vp_coupled_sv_upper_constraints", ()))
        is_target = (
            not captured
            and solver_kwargs.get("repair_mode") == "bridge"
            and bool(rows)
        )
        if not is_target:
            return original_solver(self, *solver_args, **solver_kwargs)
        try:
            return original_solver(self, *solver_args, **solver_kwargs)
        except RuntimeError as full_error:
            all_rows = rows
            feasible_prefix = None
            feasible_cutoff = None
            for cutoff in sorted({int(row[0]) for row in all_rows}):
                self._vp_coupled_sv_upper_constraints = tuple(
                    row for row in all_rows if int(row[0]) <= cutoff
                )
                try:
                    feasible_prefix = original_solver(
                        self, *solver_args, **solver_kwargs
                    )
                    feasible_cutoff = cutoff
                except RuntimeError:
                    break
            self._vp_coupled_sv_upper_constraints = all_rows
            captured.update(
                {
                    "kwargs": {
                        key: (
                            np.asarray(value, dtype=float).copy()
                            if key
                            in {
                                "s_hat",
                                "v_hat",
                                "smin",
                                "smax",
                                "vmin",
                                "vmax",
                            }
                            else value
                        )
                        for key, value in solver_kwargs.items()
                    },
                    "rows": all_rows,
                    "prefix": feasible_prefix,
                    "cutoff": feasible_cutoff,
                    "error": str(full_error),
                }
            )
            raise

    VPConstraintExtraction._rg1_safe_distance_lead_ids = record_leads
    VPOptimization._solve_velocity_planning_lp = capture_solver
    try:
        result = batch.run_case(
            "rg1",
            {
                "scenario_id": args.scenario_id,
                "scenario_path": "",
                "ego_id": args.ego_id,
                "rule": "R_G1",
            },
            "vp",
        )
    finally:
        VPOptimization._solve_velocity_planning_lp = original_solver
        VPConstraintExtraction._rg1_safe_distance_lead_ids = original_leads

    if not captured:
        raise RuntimeError(
            "The target RG1 safe-distance LP was not captured; result="
            f"{result}"
        )

    data = captured["kwargs"]
    rows = captured["rows"]
    prefix = captured["prefix"]
    if prefix is None:
        raise RuntimeError("No feasible safe-distance prefix was found")

    horizon = len(data["s_hat"])
    time_offset = int(data.get("time_offset", 1))
    times = time_offset + np.arange(horizon)
    original_caps = safe_caps(rows, data["v_hat"], horizon)
    prefix_caps = safe_caps(rows, prefix["v"], horizon)
    original_slack = original_caps - data["s_hat"]
    prefix_slack = prefix_caps - prefix["s"]
    first_unconstrained_index = int(captured["cutoff"]) + 1
    first_unconstrained_time = time_offset + first_unconstrained_index

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    ax_s, ax_v, ax_slack, ax_phase = axes.flat
    violation_span = (args.violation_start, args.violation_end)
    for axis in (ax_s, ax_v, ax_slack):
        axis.axvspan(
            violation_span[0],
            violation_span[1],
            color="tab:red",
            alpha=0.10,
            label="original RG1 violation" if axis is ax_s else None,
        )
        axis.axvline(
            first_unconstrained_time,
            color="black",
            linestyle=":",
            linewidth=1.5,
        )

    ax_s.fill_between(
        times,
        data["smin"],
        data["smax"],
        color="tab:blue",
        alpha=0.12,
        label="forward ∩ backward position box",
    )
    ax_s.plot(times, data["s_hat"], color="0.35", label="original trajectory")
    ax_s.plot(
        times,
        prefix["s"],
        color="tab:orange",
        linewidth=2.2,
        label=f"last feasible safe prefix (through t={captured['cutoff'] + time_offset})",
    )
    ax_s.plot(
        times,
        prefix_caps,
        color="tab:green",
        linestyle="--",
        label="safe-distance position ceiling at candidate speed",
    )
    ax_s.set(title="Longitudinal progress", xlabel="time step", ylabel="s [m]")
    ax_s.annotate(
        "adding this frame's global safe-distance rows\nmakes the bridge LP infeasible",
        xy=(first_unconstrained_time, prefix["s"][first_unconstrained_index]),
        xytext=(first_unconstrained_time - 10, data["smax"][first_unconstrained_index] + 10),
        arrowprops={"arrowstyle": "->", "color": "black"},
        fontsize=8,
    )
    ax_s.legend(fontsize=8, loc="upper left")
    ax_s.grid(alpha=0.25)

    ax_v.fill_between(
        times,
        data["vmin"],
        data["vmax"],
        color="tab:blue",
        alpha=0.12,
        label="forward ∩ backward velocity box",
    )
    ax_v.plot(times, data["v_hat"], color="0.35", label="original speed")
    ax_v.plot(times, prefix["v"], color="tab:orange", linewidth=2.2, label="candidate speed")
    ax_v.set(title="Velocity and bridge envelope", xlabel="time step", ylabel="v [m/s]")
    ax_v.legend(fontsize=8)
    ax_v.grid(alpha=0.25)

    ax_slack.axhline(0.0, color="black", linewidth=1.0)
    ax_slack.plot(
        times,
        original_slack,
        color="0.35",
        label="original safe-distance slack",
    )
    ax_slack.plot(
        times,
        prefix_slack,
        color="tab:orange",
        linewidth=2.2,
        label="candidate slack against all-time RG1 constraint",
    )
    ax_slack.fill_between(
        times,
        prefix_slack,
        0.0,
        where=np.isfinite(prefix_slack) & (prefix_slack < 0.0),
        color="tab:red",
        alpha=0.25,
    )
    ax_slack.set(
        title="Safe-distance slack (negative means violation)",
        xlabel="time step",
        ylabel="safe ceiling − ego s [m]",
    )
    ax_slack.legend(fontsize=8)
    ax_slack.grid(alpha=0.25)

    phase_index = first_unconstrained_index
    phase_time = time_offset + phase_index
    phase_rows = [row for row in rows if int(row[0]) == phase_index]
    velocity_grid = np.linspace(
        data["vmin"][phase_index], data["vmax"][phase_index], 300
    )
    safe_curve = np.min(
        np.asarray(
            [
                bound - coefficient * velocity_grid
                for _, coefficient, bound in phase_rows
            ]
        ),
        axis=0,
    )
    ax_phase.axhspan(
        data["smin"][phase_index],
        data["smax"][phase_index],
        color="tab:blue",
        alpha=0.12,
        label="reachable s interval",
    )
    ax_phase.plot(
        velocity_grid,
        safe_curve,
        color="tab:green",
        linewidth=2.0,
        label="piecewise-linear safe ceiling",
    )
    ax_phase.fill_between(
        velocity_grid,
        data["smin"][phase_index],
        np.minimum(safe_curve, data["smax"][phase_index]),
        where=safe_curve >= data["smin"][phase_index],
        color="tab:green",
        alpha=0.13,
        label="instantaneously safe part",
    )
    ax_phase.scatter(
        [data["v_hat"][phase_index]],
        [data["s_hat"][phase_index]],
        color="0.25",
        marker="o",
        label="original state",
        zorder=4,
    )
    ax_phase.scatter(
        [prefix["v"][phase_index]],
        [prefix["s"][phase_index]],
        color="tab:orange",
        marker="x",
        s=70,
        linewidth=2.0,
        label="prefix candidate",
        zorder=5,
    )
    ax_phase.set(
        title=f"Reachable/safe cross-section at t={phase_time}",
        xlabel="v [m/s]",
        ylabel="s [m]",
    )
    ax_phase.legend(fontsize=8)
    ax_phase.grid(alpha=0.25)

    active_leads = compress_lead_timeline(lead_ids)
    fig.suptitle(
        f"RG1 bridge diagnosis — {args.scenario_id}, ego {args.ego_id}\n"
        f"Full safe-distance LP infeasible; last feasible prefix ends at "
        f"t={captured['cutoff'] + time_offset}. Active lead samples: {active_leads}",
        fontsize=12,
    )
    fig.savefig(args.output, dpi=180)
    plt.close(fig)
    print(f"wrote {args.output}")
    pointwise_intersects = bool(
        np.max(safe_curve) >= data["smin"][phase_index]
    )
    print(
        "first_infeasible_frame_summary "
        f"time_step={phase_time} "
        f"reachable_s=[{data['smin'][phase_index]:.6f},"
        f"{data['smax'][phase_index]:.6f}] "
        f"reachable_v=[{data['vmin'][phase_index]:.6f},"
        f"{data['vmax'][phase_index]:.6f}] "
        f"max_safe_s_over_velocity_box={np.max(safe_curve):.6f} "
        f"pointwise_intersection={pointwise_intersects}"
    )


if __name__ == "__main__":
    main()
