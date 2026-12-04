#!/usr/bin/env python3
"""IN cases whose propositional abstraction does not see the nominal violation.

Two cohorts:

* ``screened``: the 79 candidates of ``results/in_candidates.csv`` (monitor
  screening: compliant suffix of at least 3 steps at the end);
* ``tail_violation``: the 35 cases the screening rejected because the last
  monitor outputs violate (``terminal_state_violates``, ``suffix_too_short``),
  ``results/in_tail_violation_candidates.csv``.  With the future operators of
  IN pastified, the last output is the verdict at ``T - H`` and depends on
  states before T, so these cases are not excluded from rejoining a priori.

For each cohort, ``check_in_alignment.py`` (rows in candidate order) gives the
first step at which the CNF is false with every proposition read at the same
output index (``no_shift``; the reading of the pastified rule, 9.20).  A case
is excluded when it is never false although the monitor reports a violation.
(Until 9.20 the code's reading with ``future_index`` was used, which shifts
``once[a,a]`` propositions by H; old lists in ``results/before_in_alignment/``.)  Writes ``results/in_exclusions.csv``
and prints the IN tables of the method doc (9.8) without these cases.

Run: python connectback_demo/build_in_exclusions.py
"""

import json
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
KEY = ["group", "scenario_id", "ego_id"]
COHORTS = {
    "screened": dict(candidates="in_candidates.csv", alignment="undetermined/in_alignment.jsonl",
                     summary="in_comfort_atT_exactjunction_summary.csv", filter="in_comfort_filter.csv"),
    "tail_violation": dict(candidates="in_tail_violation_candidates.csv",
                           alignment="undetermined/in_tail_alignment.jsonl",
                           summary="in_tail_comfort_atT_exactjunction_summary.csv",
                           filter="in_tail_comfort_filter.csv"),
}


def flag(series):
    return series.astype(str).str.strip().str.lower() == "true"


def cohort_frame(name, files):
    candidates = pd.read_csv(RESULTS / files["candidates"])
    candidates = candidates[flag(candidates.candidate)].reset_index(drop=True)
    rows = [json.loads(line) for line in open(RESULTS / files["alignment"])]
    if [r["scenario_id"] for r in rows] != list(candidates.scenario_id):
        raise SystemExit(f"{files['alignment']} does not follow the candidate order")
    candidates["code_convention_step"] = [
        next(v for k, v in r.items() if k.startswith(f"veh{r['other']}_") and k.endswith("_code_convention"))
        for r in rows]
    candidates["no_shift_step"] = [r.get(f"veh{r['other']}_no_shift") for r in rows]
    candidates["monitor_tv"] = [r["tv"] for r in rows]
    candidates["check_step"] = [r["check_step"] for r in rows]
    summary = pd.read_csv(RESULTS / files["summary"]).drop_duplicates(KEY)
    filt = pd.read_csv(RESULTS / files["filter"]).drop_duplicates(KEY)
    d = summary.merge(filt[KEY + ["filtered", "pruned", "filter_time", "setup_time", "error"]]
                      .rename(columns={"error": "filter_error"}), on=KEY)
    d = d.merge(candidates[KEY + ["code_convention_step", "no_shift_step", "monitor_tv", "check_step"]], on=KEY)
    d["cohort"] = name
    return d


def table(d):
    rows = []
    for rule, g in list(d.groupby("group")) + [("all", d)]:
        fail = ~g.rejoin
        err = g.filter_error.notna()
        rows.append({"rule": rule, "cases": len(g), "one": int(g.one.sum()), "rejoin": int(g.rejoin.sum()),
                     "fail": int(fail.sum()), "filtered": int((g.filtered & fail).sum()),
                     "wrong": int((g.filtered & g.rejoin).sum()),
                     "undetermined": int((~g.filtered & fail & ~err).sum()), "filter_error": int(err.sum()),
                     "filter_ms_med": round(1000 * g.filter_time.median(), 1),
                     "filter_ms_max": round(1000 * g.filter_time.max(), 1),
                     "setup_ms_med": round(1000 * g.setup_time.median(), 1)})
    return pd.DataFrame(rows)


def main():
    d = pd.concat([cohort_frame(n, f) for n, f in COHORTS.items()], ignore_index=True)
    excluded = d[d.no_shift_step.isna()]
    excluded[["cohort"] + KEY + ["monitor_tv", "check_step", "no_shift_step"]].assign(
        reason="CNF never false with all propositions at the same output index").to_csv(
        RESULTS / "in_exclusions.csv", index=False)
    print("excluded:", excluded.groupby(["cohort", "group"]).size().to_dict())
    d = d[d.no_shift_step.notna()].copy()
    d["one"], d["rejoin"], d["filtered"] = flag(d.onesided_success), flag(d.rejoin_at_end_success), flag(d.filtered)
    pd.set_option("display.width", 200)
    for name, part in list(d.groupby("cohort")) + [("merged", d)]:
        print(f"== {name}")
        print(table(part).to_string(index=False))
    print("== undetermined / filter errors")
    print(d[~d.filtered & ~d.rejoin][["cohort"] + KEY + ["pruned", "filter_error"]].to_string(index=False))


if __name__ == "__main__":
    main()
