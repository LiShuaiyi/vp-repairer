#!/usr/bin/env python3
"""Filter speed-up check: current code vs the code before the speed-up.

Before: ``results/layers/l3_ablation/run1/<cohort>_full.csv`` (filter only,
eager order, Python interval propagation).  After: ``results/layers/speedup/
run1/<cohort>.csv`` (on-demand literal extraction, C++ interval propagation).
Same 222 cases (stratified sample plus every level-3 case), same machine,
serially on one E-core.

Checks that the verdict, the level and, for filtered cases, the unusable
literals are identical, and compares the filter CPU time per stratum, with
totals weighted by the population (``results/layers/population.csv``).

Run: cd connectback_demo && python analyze_speedup.py
"""

from pathlib import Path

import pandas as pd

from build_in_exclusions import KEY, flag

R = Path(__file__).resolve().parent / "results" / "layers"
COHORTS = ("original", "prescan", "prescan_rg1", "in", "in_tail", "paper_main", "paper_hand_draft")


def load(kind):
    rows = []
    for c in COHORTS:
        f = R / "l3_ablation" / "run1" / f"{c}_full.csv" if kind == "before" else R / "speedup" / "run1" / f"{c}.csv"
        if f.exists():
            x = pd.read_csv(f)
            x["cohort"] = c
            rows.append(x)
    a = pd.concat(rows, ignore_index=True)
    a["filtered"] = flag(a.filtered)
    for col in ("level", "pruned", "enum_status"):
        a[col] = a[col].fillna("") if col in a else ""
    return a


def main():
    pd.set_option("display.width", 220)
    pop = pd.read_csv(R / "population.csv")
    pop = pop[pop.cls != "other"]
    sizes = pop.groupby(["domain", "cls"]).size()
    b, a = load("before"), load("after")
    m = b.merge(a, on=KEY + ["cohort"], suffixes=("_b", "_a")).merge(pop[KEY + ["cohort", "domain", "cls"]],
                                                                       on=KEY + ["cohort"])
    print("cases:", len(m), "(before", len(b), "after", len(a), ")")
    errors = m[(m.error_b.fillna("") != "") | (m.error_a.fillna("") != "")]
    print("cases with an error:", len(errors))
    diff = m[(m.filtered_b != m.filtered_a) | (m.level_b != m.level_a)]
    print("verdict or level different:", len(diff))
    if len(diff):
        print(diff[KEY + ["cohort", "filtered_b", "filtered_a", "level_b", "level_a"]].to_string(index=False))
    f = m[m.filtered_b]
    pr = f[f.pruned_b != f.pruned_a]
    print("filtered cases with different unusable literals:", len(pr))
    if len(pr):
        print(pr[KEY + ["cohort", "pruned_b", "pruned_a"]].to_string(index=False))

    m["b_ms"] = 1000 * m.filter_cpu_b
    m["a_ms"] = 1000 * m.filter_cpu_a
    t = m.groupby(["domain", "cls"]).agg(n=("b_ms", "size"), before=("b_ms", "mean"), after=("a_ms", "mean"),
                                         before_med=("b_ms", "median"), after_med=("a_ms", "median"))
    t["N"] = sizes
    t["saved ms"] = t.before - t.after
    print("\nfilter CPU per case (ms; decision part, without the shared initialization)")
    print(t.round(1).to_string())
    for dom in ("RG", "IN"):
        x = t.loc[dom]
        print(dom, "population total (s): before", round((x.N * x.before).sum() / 1000, 1),
              "after", round((x.N * x.after).sum() / 1000, 1))


if __name__ == "__main__":
    main()
