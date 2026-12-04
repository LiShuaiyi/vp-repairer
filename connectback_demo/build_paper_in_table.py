#!/usr/bin/env python3
"""Connect-back on the IN dataset of the VP repair paper.

Candidates (``results/paper_in/``): the vp/domain_dpll rows of the paper's IN
evaluation, ``candidates_main.csv`` (in1, in3 with ``R_IN3``, in4, in5) and
``candidates_in3_hand_draft.csv`` (in3 with ``R_IN3_hand_draft``, the variant of
the paper's main IN3 table).  No monitor screening: every case is attempted.

The scan of ``candidates_main.csv`` was interrupted after 30 cases and resumed
on the rest (``main_atT_*`` + ``main_rest_atT_*``); the in3 cases are in
``main_in3_atT_*``.  Cases whose propositional
abstraction never sees the violation (``check_in_alignment.py``, every
proposition at the same output index since 9.20) are excluded as in
``build_in_exclusions.py``.  Writes
``results/paper_in/exclusions.csv`` and prints the tables.

Run: python connectback_demo/build_paper_in_table.py
"""

import json
from pathlib import Path

import pandas as pd

from build_in_exclusions import KEY, flag, table

P = Path(__file__).resolve().parent / "results" / "paper_in"
SETS = {
    # main_rest failed on the 85 in3 cases (relative scenario paths), rerun as
    # main_in3; listed first so drop_duplicates keeps the rerun.
    "main": dict(candidates="candidates_main.csv",
                 summaries=["main_in3_atT_summary.csv", "main_atT_summary.csv", "main_rest_atT_summary.csv"]),
    "in3_hand_draft": dict(candidates="candidates_in3_hand_draft.csv", summaries=["in3_hand_draft_atT_summary.csv"]),
}


def frame(name, files):
    cand = pd.read_csv(P / files["candidates"])
    cand = cand[flag(cand.candidate)].reset_index(drop=True)
    rows = [json.loads(line) for line in open(P / f"{name}_alignment.jsonl")]
    if [r["scenario_id"] for r in rows] != list(cand.scenario_id):
        raise SystemExit(f"{name}_alignment.jsonl does not follow the candidate order")
    cand["alignment_error"] = [r.get("error") for r in rows]
    cand["code_convention_step"] = [
        next((v for k, v in r.items() if k.startswith(f"veh{r.get('other')}_") and k.endswith("_code_convention")), None)
        for r in rows]
    cand["no_shift_step"] = [r.get(f"veh{r.get('other')}_no_shift") for r in rows]
    cand["monitor_tv"] = [r.get("tv") for r in rows]
    cand["check_step"] = [r.get("check_step") for r in rows]
    # A single complete run writes only the first-batch file; skip the others.
    summary = pd.concat([pd.read_csv(P / s) for s in files["summaries"] if (P / s).exists()])
    summary = summary[summary.error.isna()].drop_duplicates(KEY)
    filt = pd.read_csv(P / f"{name}_filter.csv").drop_duplicates(KEY)
    d = cand.merge(summary.drop(columns=["scenario_path", "rule"], errors="ignore"), on=KEY, how="left")
    d = d.merge(filt[KEY + ["filtered", "pruned", "filter_time", "setup_time", "error"]]
                .rename(columns={"error": "filter_error"}), on=KEY, how="left")
    d["set"] = name
    return d


def main():
    pd.set_option("display.width", 220)
    for name, files in SETS.items():
        d = frame(name, files)
        missing = d.onesided_success.isna()
        print(f"######## {name}: {len(d)} cases, scan missing {int(missing.sum())}, "
              f"scan errors {int(d.error.notna().sum())}, alignment errors {int(d.alignment_error.notna().sum())}")
        excluded = d[d.no_shift_step.isna() & d.alignment_error.isna()]
        excluded[["set"] + KEY + ["monitor_tv", "check_step"]].to_csv(
            P / f"{name}_exclusions.csv", index=False)
        print("excluded:", excluded.groupby("group").size().to_dict())
        d = d[d.no_shift_step.notna() & ~missing].copy()
        d["one"], d["rejoin"], d["filtered"] = (flag(d.onesided_success), flag(d.rejoin_at_end_success),
                                                flag(d.filtered))
        print(table(d).to_string(index=False))
        d["paper"] = flag(d.paper_vp_success)
        print("paper one-sided success (default limits) vs ours (comfort limits):")
        print(d.groupby("group").agg(cases=("paper", "size"), paper=("paper", "sum"), ours=("one", "sum"),
                                     rejoin=("rejoin", "sum")).to_string())
        print("rejoin cases:")
        print(d[d.rejoin][KEY].to_string(index=False))
        print("undetermined / filter errors:")
        print(d[~d.filtered & ~d.rejoin][KEY + ["pruned", "filter_error"]].to_string(index=False))


if __name__ == "__main__":
    main()
