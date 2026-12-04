#!/usr/bin/env python3
"""Summarize where RG1 safe-distance bridge problems become infeasible."""

import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--diagnostics",
        type=Path,
        default=REPO_ROOT
        / "output/rg1_extended60_same_lane_refined_failure_diagnostics.csv",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=REPO_ROOT
        / "output/vp_bridge_results_rg1_extended60_same_lane_refined_target_only.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT
        / "output/rg1_safe_distance_dynamic_infeasible_summary.png",
    )
    return parser.parse_args()


def read_rows(path):
    with path.open(newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def key(row):
    return row["scenario_id"], int(row["ego_id"])


def short_label(row):
    match = re.search(r"LocationALower-(.+?)_T-1", row["scenario_id"])
    scenario = match.group(1) if match else row["scenario_id"]
    return f"{scenario} / e{row['ego_id']}"


def parse_intervals(value):
    intervals = []
    for item in str(value or "").split(";"):
        if not item:
            continue
        start, end = item.split(":", 1)
        intervals.append((int(start), int(end)))
    return intervals


def main():
    args = parse_args()
    diagnostics = [
        row
        for row in read_rows(args.diagnostics)
        if row["category"] == "safe_distance_dynamic_infeasible"
    ]
    results = {key(row): row for row in read_rows(args.results)}
    rows = []
    for diagnostic in diagnostics:
        result = results.get(key(diagnostic))
        if result is None:
            continue
        terminal = int(result["screen_k_R"])
        # The recorded value is the zero-based LP variable index.  Bridge
        # trajectories include the fixed initial state at offset one.
        infeasible_time = int(diagnostic["first_infeasible_lp_index"]) + 1
        rows.append(
            {
                **diagnostic,
                "terminal": terminal,
                "infeasible_time": infeasible_time,
                "relative": infeasible_time / max(terminal, 1),
                "intervals": parse_intervals(result["screen_violation_intervals"]),
            }
        )
    rows.sort(key=lambda row: (row["relative"], row["scenario_id"]))
    if not rows:
        raise RuntimeError("No safe-distance dynamic-infeasibility rows found")

    fig = plt.figure(figsize=(16, 13), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=(2.2, 1.0))
    ax_timeline = fig.add_subplot(grid[:, 0])
    ax_hist = fig.add_subplot(grid[0, 1])
    ax_scatter = fig.add_subplot(grid[1, 1])

    y_positions = np.arange(len(rows))
    for y, row in zip(y_positions, rows):
        ax_timeline.plot(
            [0, row["terminal"]], [y, y], color="0.78", linewidth=3,
            solid_capstyle="round"
        )
        for start, end in row["intervals"]:
            ax_timeline.plot(
                [start, end], [y, y], color="tab:red", linewidth=5,
                solid_capstyle="butt"
            )
        ax_timeline.scatter(
            [row["infeasible_time"]], [y], marker="X", s=58,
            color="black", zorder=4
        )
        ax_timeline.scatter(
            [row["terminal"]], [y], marker="|", s=80,
            color="tab:blue", zorder=3
        )
    ax_timeline.set_yticks(y_positions)
    ax_timeline.set_yticklabels([short_label(row) for row in rows], fontsize=8)
    ax_timeline.set_xlabel("trajectory time step")
    ax_timeline.set_ylabel("scenario / ego")
    ax_timeline.set_title(
        "30 target-only RG1 failures\n"
        "red = original violation, X = first cumulative LP infeasibility, blue = fixed terminal"
    )
    ax_timeline.grid(axis="x", alpha=0.2)

    relative = np.asarray([row["relative"] for row in rows])
    ax_hist.hist(
        relative, bins=np.linspace(0.0, 1.0, 11),
        color="tab:orange", edgecolor="white"
    )
    ax_hist.axvline(np.median(relative), color="black", linestyle="--")
    ax_hist.set(
        title=f"Failure location (median={np.median(relative):.2f} of horizon)",
        xlabel="first infeasible step / terminal step",
        ylabel="number of cases",
        xlim=(0.0, 1.0),
    )
    ax_hist.grid(axis="y", alpha=0.2)

    constraint_rows = np.asarray(
        [int(row["safe_distance_rows"]) for row in rows]
    )
    terminal_steps = np.asarray([row["terminal"] for row in rows])
    points = ax_scatter.scatter(
        terminal_steps,
        constraint_rows,
        c=relative,
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        s=55,
        edgecolor="black",
        linewidth=0.35,
    )
    fig.colorbar(points, ax=ax_scatter, label="relative failure location")
    ax_scatter.set(
        title="Constraint load versus horizon",
        xlabel="fixed terminal step",
        ylabel="piecewise safe-distance LP rows",
    )
    ax_scatter.grid(alpha=0.2)

    fig.suptitle(
        "RG1 bridge: safe-distance constraints make the globally connected trajectory infeasible",
        fontsize=14,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=170)
    plt.close(fig)
    print(
        f"wrote {args.output} cases={len(rows)} "
        f"median_relative_failure={np.median(relative):.6f}"
    )


if __name__ == "__main__":
    main()
