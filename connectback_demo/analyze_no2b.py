#!/usr/bin/env python3
"""Filter without level 2b (level 2, then the combination check 2c) vs the current filter (2 + 2b + 2c).

Reads ``results/filter_variants/no2b/<cohort>.csv`` (verdicts, parallel) and
``results/filter_variants/no2b/serial/<cohort>.csv`` (one process on one
E-core, CPU time), written by ``run_rejoin_filter.py --unified-anchors --variants``.
Current filter = ``cur`` + ``b`` (b only where cur does not filter); without
2b = ``c``.  Cases and exclusions as in ``analyze_filter_variants.py``.

Run: cd connectback_demo && python analyze_no2b.py
"""

from pathlib import Path

import pandas as pd

import analyze_filter_variants as afv
from analyze_filter_timing import random_keys, LABEL
from build_in_exclusions import KEY, flag

N = afv.R / "filter_variants" / "no2b"


def main():
    pd.set_option("display.width", 220)
    afv.V = N
    frames = [afv.load(c) for c in afv.COHORTS if (N / f"{c}.csv").exists()]
    d = pd.concat(frames)
    d = d[d.ok]
    d["c_filtered"] = flag(d.c_filtered)
    d["with2b"] = d.cur_filtered | d.b_filtered
    rows = []
    for (cohort, group), g in list(d.groupby(["cohort", "group"])) + [(("all", "all"), d)]:
        fail = ~g.rejoin
        rows.append({"cohort": cohort, "group": group, "cases": len(g),
                     "filtered (2+2b+2c)": int((g.with2b & fail).sum()),
                     "filtered (2+2c)": int((g.c_filtered & fail).sum()),
                     "verdict diff": int((g.with2b != g.c_filtered).sum()),
                     "wrong (2+2c)": int((g.c_filtered & g.rejoin).sum()),
                     "aborted": int((g.c_status == "aborted").sum()),
                     "2c checks max": int(g.c_checks.max())})
    print("verdicts (parallel run)")
    print(pd.DataFrame(rows).to_string(index=False))
    diff = d[d.with2b != d.c_filtered]
    if len(diff):
        print(diff[["cohort"] + KEY + ["cur_pruned", "b_status", "c_status", "rejoin"]].to_string(index=False))

    frames = []
    for cohort in ("original", "prescan", "prescan_rg1", "paper_main", "paper_hand_draft"):
        f = N / "serial" / f"{cohort}.csv"
        if not f.exists():
            continue
        s = pd.read_csv(f).drop_duplicates(KEY)
        s = s[s.error.isna() | (s.error.astype(str) == "")]
        s = s.merge(random_keys(cohort).assign(random=True), on=KEY, how="inner")
        s["rule"] = s.group.map(LABEL) + ("（hand_draft）" if cohort == "paper_hand_draft" else "")
        frames.append(s)
    if not frames:
        return
    s = pd.concat(frames)
    s["with2b_time"] = s.cur_time + s.b_time.fillna(0)
    rows = []
    for rule, g in list(s.groupby("rule", sort=False)) + [("合计", s)]:
        rows.append({"rule": rule, "sample": len(g),
                     "2+2b+2c ms (median/P90/max)": "{:.1f} / {:.1f} / {:.0f}".format(
                         *(1000 * g.with2b_time.quantile([0.5, 0.9, 1.0]))),
                     "2+2c ms (median/P90/max)": "{:.1f} / {:.1f} / {:.0f}".format(
                         *(1000 * g.c_time.quantile([0.5, 0.9, 1.0]))),
                     "ratio (median)": round((g.c_time / g.with2b_time).median(), 2),
                     "2+2c faster": f"{int((g.c_time < g.with2b_time).sum())}/{len(g)}"})
    print("\nserial timing (random sample, CPU time)")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
