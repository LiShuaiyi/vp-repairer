#!/usr/bin/env python3
"""Per-variable anchors K_i (current results) vs rule-level anchors K (``results/unified_k/``).

``results/unified_k/<cohort>_atT_*`` and ``<cohort>_filter.csv`` come from
``run_rejoin_scan.py`` / ``run_rejoin_filter.py`` with ``--unified-anchors``
(``unified_anchors.py``), same options as the baselines otherwise.  Cases are
the baseline's (RG: ``results/current``, without the tv exclusions; IN: the
exclusions of 9.8 / 9.9 removed).  Prints, per cohort and rule, one-sided
success, rejoin at T, filtered, wrong filter verdicts and undetermined cases
for K_i -> K, then the cases whose outcome changed.

Run: cd connectback_demo && python compare_unified_anchors.py
"""

from pathlib import Path

import pandas as pd

from build_in_exclusions import KEY, flag

R = Path(__file__).resolve().parent / "results"
U = R / "unified_k"
P = R / "paper_in"


def frame(summaries, filt):
    s = pd.concat([pd.read_csv(f) for f in summaries if Path(f).exists()])
    s = s[s.error.isna()].drop_duplicates(KEY)
    f = pd.read_csv(filt).drop_duplicates(KEY)[KEY + ["filtered", "error"]].rename(columns={"error": "filter_error"})
    d = s[KEY + ["onesided_success", "rejoin_at_end_success"]].merge(f, on=KEY, how="left")
    d["one"], d["rejoin"], d["filtered"] = (flag(d.onesided_success), flag(d.rejoin_at_end_success),
                                            flag(d.filtered))
    return d[KEY + ["one", "rejoin", "filtered", "filter_error"]]


def in_excluded(cohort):
    if cohort in ("in", "in_tail"):
        e = pd.read_csv(R / "in_exclusions.csv")
        e = e[e.cohort == ("screened" if cohort == "in" else "tail_violation")]
    else:
        e = pd.read_csv(P / f"{'main' if cohort == 'paper_main' else 'in3_hand_draft'}_exclusions.csv")
    return e[KEY]


COHORTS = {
    "original": ([R / "current/summary_original.csv"], R / "current/filter_original.csv"),
    "prescan": ([R / "current/summary_prescan.csv"], R / "current/filter_prescan.csv"),
    "prescan_rg1": ([R / "current/summary_prescan_rg1.csv"], R / "current/filter_prescan_rg1.csv"),
    "in": ([R / "in_comfort_atT_exactjunction_summary.csv"], R / "in_comfort_filter.csv"),
    "in_tail": ([R / "in_tail_comfort_atT_exactjunction_summary.csv"], R / "in_tail_comfort_filter.csv"),
    "paper_main": ([P / f"{n}_summary.csv" for n in ("main_in3_atT", "main_atT", "main_rest_atT")],
                   P / "main_filter.csv"),
    "paper_hand_draft": ([P / "in3_hand_draft_atT_summary.csv"], P / "in3_hand_draft_filter.csv"),
}


def counts(d):
    fail = ~d.rejoin
    return {"cases": len(d), "one": int(d.one.sum()), "rejoin": int(d.rejoin.sum()),
            "filtered": int((d.filtered & fail).sum()), "wrong": int((d.filtered & d.rejoin).sum()),
            "undet": int((~d.filtered & fail & d.filter_error.isna()).sum())}


def main():
    pd.set_option("display.width", 220)
    rows, changes = [], []
    for cohort, (summaries, filt) in COHORTS.items():
        new_summary = U / f"{cohort}_atT_summary.csv"
        if not new_summary.exists() or not (U / f"{cohort}_filter.csv").exists():
            print(f"skip {cohort} (no K results yet)")
            continue
        base = frame(summaries, filt)
        if cohort.startswith(("in", "paper")):
            base = base.merge(in_excluded(cohort).assign(x=1), on=KEY, how="left")
            base = base[base.x.isna()].drop(columns="x")
        new = frame([new_summary], U / f"{cohort}_filter.csv")
        d = base.merge(new, on=KEY, suffixes=("_ki", "_k"))
        missing = len(base) - len(d)
        for rule, g in list(d.groupby("group")) + [("all", d)]:
            ki = counts(g.rename(columns=lambda c: c[:-3] if c.endswith("_ki") else c))
            k = counts(g.rename(columns=lambda c: c[:-2] if c.endswith("_k") else c))
            rows.append({"cohort": cohort, "rule": rule, "cases": ki["cases"],
                         **{f"{m}": f"{ki[m]} -> {k[m]}" for m in ("one", "rejoin", "filtered", "wrong", "undet")},
                         "missing_in_K": missing if rule == "all" else ""})
        for col in ("one", "rejoin", "filtered"):
            diff = d[d[f"{col}_ki"] != d[f"{col}_k"]]
            for _, r in diff.iterrows():
                changes.append({"cohort": cohort, "group": r.group, "scenario_id": r.scenario_id,
                                "ego_id": r.ego_id, "what": col, "K_i": r[f"{col}_ki"], "K": r[f"{col}_k"]})
    print(pd.DataFrame(rows).to_string(index=False))
    if changes:
        ch = pd.DataFrame(changes)
        ch.to_csv(U / "changes.csv", index=False)
        print(ch.groupby(["cohort", "what", "K_i", "K"]).size().to_string())
        print("changed cases written to results/unified_k/changes.csv")


if __name__ == "__main__":
    main()
