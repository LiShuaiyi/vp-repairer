#!/usr/bin/env python3
"""Compare rejoin at T with and without theory propagation (both with the fixed DPLL).

Reads ``results/theory/<cohort>_attempts.csv`` and ``<cohort>_base_attempts.csv`` (same batch).
Checks that the success sets agree (a lost success would mean an invalid lemma)
and reports iterations, monitor checks, time and how failures are explained.
"""

from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
KEY = ["group", "scenario_id", "ego_id"]
# Baselines run in the same batch as the theory runs (same load, rejoin at T only).
COHORTS = {cohort: f"theory/{cohort}_base_attempts.csv" for cohort in ("original", "prescan", "prescan_rg1", "in")}


def load(path):
    frame = pd.read_csv(path).drop_duplicates(KEY + ["mode"])
    frame = frame[frame["mode"] == "rejoin_at_end"].copy()
    frame["ok"] = frame.success.astype(str).str.strip().str.lower() == "true"
    return frame


def main():
    rows, changed = [], []
    for cohort, baseline in COHORTS.items():
        new_path = RESULTS / "theory" / f"{cohort}_attempts.csv"
        if not new_path.exists() or not (RESULTS / baseline).exists():
            print(f"skip {cohort}")
            continue
        merged = load(RESULTS / baseline).merge(load(new_path), on=KEY, suffixes=("_base", "_new"))
        changed.append(merged[merged.ok_base != merged.ok_new][KEY + ["ok_base", "ok_new"]].assign(cohort=cohort))
        refuted = merged.theory_refuted_at_start.astype(str).str.lower() == "true"
        for group, part in list(merged.groupby("group")) + [("all", merged)]:
            fail = part[~part.ok_new]
            ref = refuted.loc[part.index]
            rows.append({
                "cohort": cohort, "group": group, "cases": len(part),
                "ok_base": int(part.ok_base.sum()), "ok_new": int(part.ok_new.sum()),
                "lost": int((part.ok_base & ~part.ok_new).sum()), "gained": int((part.ok_new & ~part.ok_base).sum()),
                "failures": len(fail), "refuted_at_start": int(ref.loc[fail.index].sum()),
                "failures_with_cores": int((fail.theory_cores > 0).sum()),
                "failures_monitor_or_unexplained": int((fail.theory_full_blocks > 0).sum()),
                "iters_fail_base": fail.iterations_base.mean(), "iters_fail_new": fail.iterations_new.mean(),
                "iters_ok_base": part[part.ok_new].iterations_base.mean(), "iters_ok_new": part[part.ok_new].iterations_new.mean(),
                "wall_fail_base": fail.wall_time_base.median(), "wall_fail_new": fail.wall_time_new.median(),
                "wall_ok_base": part[part.ok_new].wall_time_base.median(), "wall_ok_new": part[part.ok_new].wall_time_new.median(),
                "wall_sum_base": part.wall_time_base.sum(), "wall_sum_new": part.wall_time_new.sum(),
                "theory_ms_med": 1000 * part.theory_time.median(),
            })
    table = pd.DataFrame(rows).round(2)
    pd.set_option("display.width", 260, "display.max_columns", None)
    print(table.to_string(index=False))
    out = RESULTS / "theory"
    table.to_csv(out / "comparison.csv", index=False)
    if changed:
        pd.concat(changed).to_csv(out / "comparison_changed.csv", index=False)
        print(pd.concat(changed).to_string(index=False))


if __name__ == "__main__":
    main()
