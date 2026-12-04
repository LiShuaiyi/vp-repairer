#!/usr/bin/env python3
"""Compare repairs with the original and the fixed DomainDPLL (historical runs; the fix is now always used).

For each cohort: one-sided and rejoin-at-T success with both solvers, cases
gained and lost, and the pre-filter verdicts against the fixed solver (a
filtered case that rejoins with the fixed solver would be a false filtering).
"""

import argparse
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
KEY = ["group", "scenario_id", "ego_id"]
COHORTS = {
    "original": {
        "onesided": "rg_exact60_comfort_summary.csv",
        "at_t": "rg_exact60_comfort_atT_exactjunction_summary.csv",
        "filter": "rg_exact60_comfort_filter.csv",
        "fixed": "rg_exact60_comfort_atT_exactjunction_fixeddpll_summary.csv",
    },
    "prescan": {
        "onesided": "prescan_comfort_atT_exactjunction_summary.csv",
        "at_t": "prescan_comfort_atT_exactjunction_summary.csv",
        "filter": "prescan_comfort_filter.csv",
        "fixed": "prescan_comfort_atT_exactjunction_fixeddpll_summary.csv",
    },
    "prescan_rg1": {
        "onesided": "prescan_rg1_comfort_atT_exactjunction_summary.csv",
        "at_t": "prescan_rg1_comfort_atT_exactjunction_summary.csv",
        "filter": "prescan_rg1_comfort_filter.csv",
        "fixed": "prescan_rg1_comfort_atT_exactjunction_fixeddpll_summary.csv",
    },
}


def flag(series):
    return series.astype(str).str.strip().str.lower() == "true"


def load(name, column, alias):
    frame = pd.read_csv(RESULTS / name).drop_duplicates(KEY)
    return frame[KEY + [column]].assign(**{alias: lambda f: flag(f[column])})[KEY + [alias]]


def cohort_table(files):
    frame = load(files["at_t"], "rejoin_at_end_success", "old_at_t")
    frame = frame.merge(load(files["onesided"], "onesided_success", "old_one"), on=KEY)
    frame = frame.merge(load(files["filter"], "filtered", "filtered"), on=KEY)
    fixed = pd.read_csv(RESULTS / files["fixed"]).drop_duplicates(KEY)
    fixed = fixed.assign(new_at_t=flag(fixed.rejoin_at_end_success),
                         new_one=flag(fixed.onesided_success), new_error=fixed.error.fillna(""))
    return frame.merge(fixed[KEY + ["new_at_t", "new_one", "new_error"]], on=KEY)


def summarize(frame, label):
    rows = []
    for group, part in list(frame.groupby("group")) + [("all", frame)]:
        undetermined = ~part.old_at_t & ~part.filtered
        rows.append({
            "cohort": label, "group": group, "cases": len(part),
            "one_old": int(part.old_one.sum()), "one_new": int(part.new_one.sum()),
            "one_gained": int((part.new_one & ~part.old_one).sum()),
            "one_lost": int((part.old_one & ~part.new_one).sum()),
            "at_t_old": int(part.old_at_t.sum()), "at_t_new": int(part.new_at_t.sum()),
            "at_t_gained": int((part.new_at_t & ~part.old_at_t).sum()),
            "at_t_lost": int((part.old_at_t & ~part.new_at_t).sum()),
            "gained_from_undetermined": int((part.new_at_t & undetermined).sum()),
            "undetermined_old": int(undetermined.sum()),
            "undetermined_new": int((~part.new_at_t & ~part.filtered).sum()),
            "false_filter_new": int((part.new_at_t & part.filtered).sum()),
            "errors_new": int((part.new_error != "").sum()),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "fixed_dpll_comparison.csv")
    args = parser.parse_args()
    rows, changed = [], []
    for label, files in COHORTS.items():
        if not (RESULTS / files["fixed"]).exists():
            print(f"skip {label}: {files['fixed']} missing")
            continue
        frame = cohort_table(files)
        rows += summarize(frame, label)
        diff = frame[(frame.old_at_t != frame.new_at_t) | (frame.old_one != frame.new_one)]
        changed.append(diff.assign(cohort=label))
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(args.output, index=False)
    if changed:
        pd.concat(changed).to_csv(args.output.with_name(args.output.stem + "_changed.csv"), index=False)


if __name__ == "__main__":
    main()
