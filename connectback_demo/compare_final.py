#!/usr/bin/env python3
"""Current method (``results/final/``) vs the previous main results (``results/unified_k/``).

``results/final/<cohort>_atT_*``: ``tools/run_full_final.sh``, i.e. the
``unified_k`` options plus ``--embedded-filter --no-lp-smoothing
--counterexample-leads`` (9.16, 9.17).  The filter verdict of the new run is
the embedded one (``ef_*`` columns of the rejoin attempt); that of
``unified_k`` is the separate filter run (``<cohort>_filter.csv``).  Cases as
in the main tables: RG without ``tv_exclusions.csv``, IN without the
exclusions of 9.8 / 9.9.

Prints per cohort and rule: one-sided success, rejoin at T, filtered,
wrong filter verdicts, undetermined (old -> new); the cases whose outcome
changed (written to ``results/final/changes.csv``); and, for the cases that
rejoin in both, deviation, peak |a|, peak |jerk| and how often the
counterexample leads were needed.

Run: cd connectback_demo && python compare_final.py
"""

from pathlib import Path

import pandas as pd

from build_in_exclusions import KEY, flag
from compare_unified_anchors import in_excluded

R = Path(__file__).resolve().parent / "results"
U = R / "unified_k"
F = R / "final"
COHORTS = ("original", "prescan", "prescan_rg1", "in", "in_tail", "paper_main", "paper_hand_draft")
QUALITY = ["sum_position_dev", "max_abs_acceleration", "max_abs_jerk", "iterations"]


def rejoin_attempts(path):
    a = pd.read_csv(path)
    return a[a["mode"] == "rejoin_at_end"].drop_duplicates(KEY)


def old_frame(cohort):
    s = pd.read_csv(U / f"{cohort}_atT_summary.csv")
    s = s[s.error.isna()].drop_duplicates(KEY)
    f = pd.read_csv(U / f"{cohort}_filter.csv").drop_duplicates(KEY)[KEY + ["filtered", "error"]]
    d = s[KEY + ["onesided_success", "rejoin_at_end_success"]].merge(
        f.rename(columns={"error": "filter_error"}), on=KEY, how="left")
    q = rejoin_attempts(U / f"{cohort}_atT_attempts.csv")[KEY + [c for c in QUALITY]]
    return d.merge(q, on=KEY, how="left")


def new_frame(cohort):
    s = pd.read_csv(F / f"{cohort}_atT_summary.csv")
    s = s[s.error.isna()].drop_duplicates(KEY)
    a = rejoin_attempts(F / f"{cohort}_atT_attempts.csv")
    a = a[KEY + QUALITY + ["ef_filtered", "ef_error", "cex_resolves", "core_time", "ef_time"]].rename(
        columns={"ef_filtered": "filtered", "ef_error": "filter_error"})
    return s[KEY + ["onesided_success", "rejoin_at_end_success"]].merge(a, on=KEY, how="left")


def prepare(d):
    d["one"], d["rejoin"], d["filtered"] = (flag(d.onesided_success), flag(d.rejoin_at_end_success),
                                            flag(d.filtered))
    return d


def excluded(cohort):
    if cohort in ("original", "prescan", "prescan_rg1"):
        e = pd.read_csv(R / "tv_exclusions.csv")
        return e[e.cohort == cohort][KEY] if "cohort" in e else e[KEY]
    return in_excluded(cohort)


def counts(d):
    fail = ~d.rejoin
    return {"cases": len(d), "one": int(d.one.sum()), "rejoin": int(d.rejoin.sum()),
            "filtered": int((d.filtered & fail).sum()), "wrong": int((d.filtered & d.rejoin).sum()),
            "undet": int((~d.filtered & fail & d.filter_error.isna()).sum())}


def main():
    pd.set_option("display.width", 220)
    rows, changes, both = [], [], []
    for cohort in COHORTS:
        if not (F / f"{cohort}_atT_summary.csv").exists():
            print(f"skip {cohort} (no new results yet)")
            continue
        old, new = prepare(old_frame(cohort)), prepare(new_frame(cohort))
        ex = excluded(cohort).assign(x=1)
        old = old.merge(ex, on=KEY, how="left")
        old = old[old.x.isna()].drop(columns="x")
        d = old.merge(new, on=KEY, suffixes=("_old", "_new"))
        missing = len(old) - len(d)
        for rule, g in list(d.groupby("group")) + [("all", d)]:
            o = counts(g.rename(columns=lambda c: c[:-4] if c.endswith("_old") else c))
            n = counts(g.rename(columns=lambda c: c[:-4] if c.endswith("_new") else c))
            rows.append({"cohort": cohort, "rule": rule, "cases": o["cases"],
                         **{m: f"{o[m]} -> {n[m]}" for m in ("one", "rejoin", "filtered", "wrong", "undet")},
                         "missing_new": missing if rule == "all" else ""})
        for col in ("one", "rejoin", "filtered"):
            for _, r in d[d[f"{col}_old"] != d[f"{col}_new"]].iterrows():
                changes.append({"cohort": cohort, "group": r.group, "scenario_id": r.scenario_id,
                                "ego_id": r.ego_id, "what": col, "old": r[f"{col}_old"], "new": r[f"{col}_new"],
                                "cex_resolves": r.cex_resolves})
        b = d[d.rejoin_old & d.rejoin_new].copy()
        b["cohort"] = cohort
        both.append(b)
    print(pd.DataFrame(rows).to_string(index=False))
    if changes:
        ch = pd.DataFrame(changes)
        ch.to_csv(F / "changes.csv", index=False)
        print(ch.groupby(["cohort", "what", "old", "new"]).size().to_string())
        print("changed cases written to results/final/changes.csv")
    if both:
        b = pd.concat(both, ignore_index=True)
        b["domain"] = b.cohort.map(lambda c: "RG" if c in ("original", "prescan", "prescan_rg1") else "IN")
        print("\ncases rejoined in both (median old -> new):")
        for dom, g in b.groupby("domain"):
            print(dom, len(g), {c: f"{g[c + '_old'].median():.2f} -> {g[c + '_new'].median():.2f}" for c in QUALITY})
        print("rejoined in both with counterexample re-solves:", int((b.cex_resolves.fillna(0) > 0).sum()))
    new_all = pd.concat([prepare(new_frame(c)).assign(cohort=c) for c in COHORTS
                         if (F / f"{c}_atT_summary.csv").exists()], ignore_index=True)
    ok = new_all[new_all.rejoin]
    print("\nnew run, rejoined cases: with counterexample re-solves", int((ok.cex_resolves.fillna(0) > 0).sum()),
          "of", len(ok))


if __name__ == "__main__":
    main()
