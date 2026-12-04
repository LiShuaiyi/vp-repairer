#!/usr/bin/env python3
"""Compare the LP objective variants of rejoin at T on the original cohort.

Uses ``results/objective/<variant>_attempts.csv``.  Deviation, effective rejoin
point and peak acceleration are compared on the cases that succeed with both the
current objective and the variant; ``c*`` is the earliest rejoin found by the
per-step scan in ``rg_exact60_comfort_summary.csv``.
"""

import argparse
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
KEY = ["group", "scenario_id", "ego_id"]
VARIANTS = ("current", "wrapper_check", "no_smooth", "nominal_smooth", "residual_velocity",
            "weight_linear", "weight_quadratic", "weight_geometric", "weight_geometric_tight",
            "weight_geometric_tight_no_residual")
TOL = "effective_rejoin_0.2"


def load(name):
    frame = pd.read_csv(RESULTS / "objective" / f"{name}_attempts.csv").drop_duplicates(KEY)
    frame = frame[frame["mode"] == "rejoin_at_end"].copy()
    frame["ok"] = frame.success.astype(str).str.lower() == "true"
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "objective" / "comparison.csv")
    args = parser.parse_args()
    current = load("current")
    scan = pd.read_csv(RESULTS / "rg_exact60_comfort_summary.csv").drop_duplicates(KEY)
    scan = scan[KEY + ["rejoin_index"]].rename(columns={"rejoin_index": "c_star"})
    rows, changed = [], []
    for name in VARIANTS:
        path = RESULTS / "objective" / f"{name}_attempts.csv"
        if not path.exists():
            continue
        frame = load(name)
        merged = current.merge(frame, on=KEY, suffixes=("_cur", "_new")).merge(scan, on=KEY, how="left")
        changed.append(merged[merged.ok_cur != merged.ok_new][KEY + ["ok_cur", "ok_new"]].assign(variant=name))
        for group, part in list(merged.groupby("group")) + [("all", merged)]:
            both = part[part.ok_cur & part.ok_new]
            with_star = both[both.c_star.notna()]
            rows.append({
                "variant": name, "group": group, "cases": len(part),
                "success": int(part.ok_new.sum()),
                "gained": int((part.ok_new & ~part.ok_cur).sum()),
                "lost": int((part.ok_cur & ~part.ok_new).sum()),
                "paired": len(both),
                "sum_dev": both.sum_position_dev_new.median(),
                "sum_dev_cur": both.sum_position_dev_cur.median(),
                "last_quarter_dev": both.last_quarter_position_dev_new.median(),
                "last_quarter_dev_cur": both.last_quarter_position_dev_cur.median(),
                "rejoin_0.05": both["effective_rejoin_0.05_new"].median(),
                "rejoin_0.2": both[f"{TOL}_new"].median(),
                "rejoin_0.2_cur": both[f"{TOL}_cur"].median(),
                "c_star": with_star.c_star.median(),
                "rejoin_minus_c_star": (with_star[f"{TOL}_new"] - with_star.c_star).median(),
                "kept_ge_5_steps": int((both[f"{TOL}_new"] <= 55).sum()),
                "peak_a": both.max_abs_acceleration_new.median(),
                "peak_a_cur": both.max_abs_acceleration_cur.median(),
                "peak_a_max": both.max_abs_acceleration_new.max(),
                "core_ms": 1000 * both.core_time_new.median(),
            })
    table = pd.DataFrame(rows).round(2)
    table.to_csv(args.output, index=False)
    pd.set_option("display.width", 250, "display.max_columns", None)
    print(table.to_string(index=False))
    pd.concat(changed).to_csv(args.output.with_name("comparison_changed.csv"), index=False)


if __name__ == "__main__":
    main()
