#!/usr/bin/env python3
"""Serial timing of the current filter vs simplification A vs B (``filter_variants.py``).

``results/filter_variants/serial/<cohort>.csv``: one process pinned to one
E-core, ``FILTER_VARIANTS_CLOCK=cpu`` (process CPU time).  Sample: 15 random
cases per rule group (seed 0, after the exclusions; the "random" rows below)
plus every undetermined case of the K-anchor run (for B).  Times in ms:
setup (bridge tube, PVE, SAT; shared with the repair), cur / A (common part +
the extractions each variant performs + its decision), B (extra time on top of
cur, on the cases cur does not filter).

Run: cd connectback_demo && python analyze_filter_timing.py
"""

from pathlib import Path

import pandas as pd

from build_in_exclusions import KEY, flag
from compare_unified_anchors import in_excluded

R = Path(__file__).resolve().parent / "results"
S = R / "filter_variants" / "serial"
CANDIDATES = {
    "original": "../output/bridge_candidates_rg_all_exact60_backfilled_with_partial.csv",
    "prescan": "results/highd_prescan_screen.csv",
    "prescan_rg1": "results/highd_prescan_rg1_screen.csv",
    "paper_main": "results/paper_in/candidates_main.csv",
    "paper_hand_draft": "results/paper_in/candidates_in3_hand_draft.csv",
}
LABEL = {"rg1": "RG1", "rg1_rg3": "RG1+RG3", "rg2": "RG2", "rg3": "RG3",
         "in1": "IN1", "in3": "IN3", "in4": "IN4", "in5": "IN5"}


def random_keys(cohort):
    """The random part of the sample (same selection as when the sample was drawn)."""
    tv = pd.read_csv(R / "tv_exclusions.csv")[KEY]
    d = pd.read_csv(Path(__file__).resolve().parent / CANDIDATES[cohort])
    d = d[flag(d.candidate)].drop_duplicates(KEY)
    ex = in_excluded(cohort) if cohort.startswith("paper") else tv
    d = d.merge(ex.drop_duplicates().assign(x=1), on=KEY, how="left")
    d = d[d.x.isna()].drop(columns="x")
    s = d.groupby("group", group_keys=False).apply(lambda g: g.sample(min(len(g), 15), random_state=0))
    return s[KEY]


def stats(x):
    x = 1000 * x.dropna()
    return f"{x.median():.1f} / {x.quantile(0.9):.1f} / {x.max():.0f}" if len(x) else "–"


def main():
    pd.set_option("display.width", 250)
    frames = []
    for cohort in CANDIDATES:
        if not (S / f"{cohort}.csv").exists():
            continue
        d = pd.read_csv(S / f"{cohort}.csv").drop_duplicates(KEY)
        d = d[d.error.isna() | (d.error.astype(str) == "")]
        d = d.merge(random_keys(cohort).assign(random=True), on=KEY, how="left")
        d["random"] = d["random"].fillna(False).astype(bool)
        d["cohort"] = cohort
        d["rule"] = d.group.map(LABEL) + ("（hand_draft）" if cohort == "paper_hand_draft" else "")
        # B runs on every case the current filter lets through (it cannot know
        # which of them the repair will solve), so that is where its cost counts.
        d["undet"] = (d.b_status != "cur_filtered")
        frames.append(d)
    d = pd.concat(frames)
    rows = []
    for rule, g in list(d.groupby("rule", sort=False)) + [("合计", d)]:
        r = g[g.random]
        u = g[g.undet]
        rows.append({"rule": rule, "random": len(r), "setup": stats(r.setup_time), "cur": stats(r.cur_time),
                     "A": stats(r.a_time), "A/cur": round((r.a_time / r.cur_time).median(), 2),
                     "polytope runs cur/A": f"{r.cur_poly_runs.median():.0f} / {r.a_poly_runs.median():.0f}",
                     "not filtered": len(u), "B (not filtered)": stats(u.b_time),
                     "B checks max": int(u.b_checks.max()) if len(u) else 0})
    print("ms: median / P90 / max (random sample); B on the sampled cases cur does not filter")
    print(pd.DataFrame(rows).to_string(index=False))
    d.to_csv(S / "combined.csv", index=False)


if __name__ == "__main__":
    main()
