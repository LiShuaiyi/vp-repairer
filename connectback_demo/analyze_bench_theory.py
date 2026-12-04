#!/usr/bin/env python3
"""Summarize ``results/theory/bench.csv`` (paired runs of ``bench_theory.py``).

Times are without monitor validation (``*_nonmonitor_s``).  Cases are split by
outcome: rejoined, refuted at phase start by the theory lemmas, other failures.
"""

from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results" / "theory"


def is_true(series):
    return series.astype(str).str.strip().str.lower() == "true"


def summarize(part):
    base, new = part.base_nonmonitor_s, part.theory_nonmonitor_s
    return {
        "cases": len(part),
        "iters_base": part.base_iterations.mean(), "iters_theory": part.theory_iterations.mean(),
        "time_base_med_ms": 1000 * base.median(), "time_theory_med_ms": 1000 * new.median(),
        "paired_diff_med_ms": 1000 * (new - base).median(),
        "time_base_sum_s": base.sum(), "time_theory_sum_s": new.sum(),
        "faster_pct": 100 * (new < base).mean(),
    }


def main():
    data = pd.read_csv(RESULTS / "bench.csv")
    errors = data[data.error.fillna("") != ""]
    data = data[data.error.fillna("") == ""].copy()
    data["base"], data["theory"] = is_true(data.base_ok), is_true(data.theory_ok)
    data["refuted"] = is_true(data.theory_refuted_at_start)
    data["rule_set"] = data.group.where(~data.group.str.startswith("in"), "in")
    data["outcome"] = "other failure"
    data.loc[data.theory, "outcome"] = "rejoined"
    data.loc[~data.theory & data.refuted, "outcome"] = "refuted at start"
    print(f"cases {len(data)}, errors {len(errors)}")
    print("lost", int((data.base & ~data.theory).sum()), "gained", int((data.theory & ~data.base).sum()))
    lost = data[data.base != data.theory]
    if len(lost):
        print(lost[["cohort", "group", "scenario_id", "ego_id", "base", "theory"]].to_string(index=False))
    rows = []
    for (rule_set, outcome), part in data.groupby(["rule_set", "outcome"]):
        rows.append({"rule_set": rule_set, "outcome": outcome, **summarize(part)})
    for rule_set, part in list(data.groupby(data.rule_set.str.startswith("in").map({True: "IN", False: "RG"}))):
        rows.append({"rule_set": rule_set, "outcome": "all", **summarize(part)})
    rows.append({"rule_set": "all", "outcome": "all", **summarize(data)})
    table = pd.DataFrame(rows).round(2)
    pd.set_option("display.width", 250, "display.max_columns", None)
    print(table.to_string(index=False))
    table.to_csv(RESULTS / "bench_summary.csv", index=False)
    failures = data[~data.theory]
    print("failures:", len(failures), "refuted at start", int(failures.refuted.sum()),
          "with cores", int((failures.theory_cores > 0).sum()),
          "monitor or unexplained blocks", int((failures.theory_full_blocks > 0).sum()))
    print("theory time ms median", round(1000 * data.theory_time.median(), 1),
          "p90", round(1000 * data.theory_time.quantile(0.9), 1))


if __name__ == "__main__":
    main()
