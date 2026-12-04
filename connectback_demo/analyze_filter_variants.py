#!/usr/bin/env python3
"""Current filter vs simplification A (polytope only) vs B (model enumeration).

Reads ``results/filter_variants/<cohort>.csv`` (``run_rejoin_filter.py
--unified-anchors --variants``, 3 processes) and the K-anchor results of
``results/unified_k/`` (repair outcome; the current filter's verdict, which the
replay must reproduce).  Cases and exclusions as in ``compare_unified_anchors.py``.

Run: cd connectback_demo && python analyze_filter_variants.py
"""

from pathlib import Path

import pandas as pd

from build_in_exclusions import KEY, flag
from compare_unified_anchors import in_excluded

R = Path(__file__).resolve().parent / "results"
V = R / "filter_variants"
U = R / "unified_k"
COHORTS = ["original", "prescan", "prescan_rg1", "in", "in_tail", "paper_main", "paper_hand_draft"]


def load(cohort):
    v = pd.read_csv(V / f"{cohort}.csv").drop_duplicates(KEY)
    s = pd.read_csv(U / f"{cohort}_atT_summary.csv")
    s = s[s.error.isna()].drop_duplicates(KEY)[KEY + ["rejoin_at_end_success"]]
    f = pd.read_csv(U / f"{cohort}_filter.csv").drop_duplicates(KEY)[KEY + ["filtered", "pruned"]]
    d = v.merge(s, on=KEY).merge(f, on=KEY, how="left")
    if cohort.startswith(("in", "paper")):
        d = d.merge(in_excluded(cohort).assign(x=1), on=KEY, how="left")
        d = d[d.x.isna()].drop(columns="x")
    else:
        ex = pd.read_csv(R / "tv_exclusions.csv")
        d = d.merge(ex[[c for c in KEY if c in ex]].drop_duplicates().assign(x=1), how="left")
        d = d[d.x.isna()].drop(columns="x")
    d["rejoin"] = flag(d.rejoin_at_end_success)
    d["ok"] = d.error.isna() | (d.error.astype(str) == "")
    for c in ("cur_filtered", "a_filtered", "b_filtered", "filtered"):
        d[c] = flag(d[c])
    d["cohort"] = cohort
    return d


def main():
    pd.set_option("display.width", 250)
    frames = [load(c) for c in COHORTS if (V / f"{c}.csv").exists()]
    d = pd.concat(frames)
    ok = d[d.ok]
    rows = []
    for (cohort, group), g in list(ok.groupby(["cohort", "group"])) + [(("all", "all"), ok)]:
        fail = ~g.rejoin
        und = fail & ~g.cur_filtered
        rows.append({
            "cohort": cohort, "group": group, "cases": len(g),
            "replay_mismatch": int(((g.cur_filtered != g.filtered) |
                                    (g.cur_pruned.fillna("") != g.pruned.fillna(""))).sum()),
            "cur_filtered": int((g.cur_filtered & fail).sum()),
            "a_filtered": int((g.a_filtered & fail).sum()),
            "a_vs_cur_diff": int((g.a_filtered != g.cur_filtered).sum()),
            "a_wrong": int((g.a_filtered & g.rejoin).sum()),
            "a_unknown": int(g.a_unknown.fillna(0).sum()),
            "undet": int(und.sum()),
            "b_refuted": int((und & g.b_filtered).sum()),
            "b_witness": int((und & (g.b_status == "witness")).sum()),
            "b_aborted": int((und & (g.b_status == "aborted")).sum()),
            "b_wrong": int((g.b_filtered & g.rejoin).sum()),
            "cur_ms": round(1000 * g.cur_time.median(), 1),
            "a_ms": round(1000 * g.a_time.median(), 1),
            "cur_p90": round(1000 * g.cur_time.quantile(0.9), 1),
            "a_p90": round(1000 * g.a_time.quantile(0.9), 1),
            "b_ms_undet": round(1000 * g[und].b_time.median(), 1) if und.any() else None,
            "setup_ms": round(1000 * g.setup_time.median(), 1),
        })
    print(pd.DataFrame(rows).to_string(index=False))
    print("errors:", d[~d.ok][KEY + ["error"]].to_string(index=False))
    und = ok[~ok.rejoin & ~ok.cur_filtered]
    print("\nB on undetermined cases:")
    print(und[["cohort"] + KEY + ["cur_pruned", "b_status", "b_checks", "b_witness"]].to_string(index=False))
    diff = ok[ok.a_filtered != ok.cur_filtered]
    if len(diff):
        print("\nA differs from current:")
        print(diff[["cohort"] + KEY + ["cur_pruned", "a_pruned", "rejoin"]].to_string(index=False))
    d.to_csv(V / "combined.csv", index=False)


if __name__ == "__main__":
    main()
