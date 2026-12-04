#!/usr/bin/env python3
"""Is the pre-filter worth its time?  Direct repair vs repair with the embedded filter.

Current method (``--no-lp-smoothing --counterexample-leads``), layered sample
(``results/layers``), two passes with the E-cores swapped
(``results/final_timing/pass{1,2}/{R,E3}``; R and E3 of a pass run at the same
time).

Time per case (ms) = repair core time (``core_time``: all repair steps except
the monitor check) + filter time (``ef_time``, E3 only); both wall time on a
dedicated E-core, mean of the two passes.  Totals are weighted by the stratum
sizes of ``results/layers/population.csv``.  The rejoin outcome must be the
same in R and E3.

Run: cd connectback_demo && python analyze_final_timing.py
"""

from pathlib import Path

import pandas as pd

from build_in_exclusions import KEY, flag

HERE = Path(__file__).resolve().parent
F = HERE / "results" / "final_timing"
L = HERE / "results" / "layers"
COHORTS = ("original", "prescan", "prescan_rg1", "in", "in_tail", "paper_main", "paper_hand_draft")


def load():
    rows = []
    for p in ("pass1", "pass2"):
        for cfg in ("R", "E3"):
            for c in COHORTS:
                for s in ("sample", "extra"):
                    f = F / p / cfg / f"{c}_{s}_attempts.csv"
                    if not f.exists():
                        continue
                    a = pd.read_csv(f)
                    a = a[a["mode"] == "rejoin_at_end"].drop_duplicates(KEY).copy()
                    a["cohort"], a["cfg"], a["pass"] = c, cfg, p
                    rows.append(a)
    a = pd.concat(rows, ignore_index=True)
    a["success"] = flag(a.success)
    a["ef_time"] = a.ef_time.fillna(0.0) if "ef_time" in a else 0.0
    a["t"] = 1000 * (a.core_time + a.ef_time)
    a["t_filter"] = 1000 * a.ef_time
    return a


def main():
    pd.set_option("display.width", 220)
    pop = pd.read_csv(L / "population.csv")
    pop = pop[pop.cls != "other"]
    sizes = pop.groupby(["domain", "cls"]).size()
    keys = KEY + ["cohort"]
    a = load().merge(pop[keys + ["domain", "cls"]], on=keys)
    print("runs:", a.groupby(["cfg", "pass"]).size().to_dict())
    out = a.groupby(keys + ["cfg"]).success.nunique()
    print("cases with different outcome across passes:", int((out > 1).sum()))
    w = a.groupby(keys + ["domain", "cls", "cfg"])[["t", "t_filter"]].mean().unstack("cfg")
    s = a.groupby(keys + ["cfg"]).success.first().unstack("cfg")
    print("cases with different outcome R vs E3:", int((s.R != s.E3).sum()), "of", len(s))
    w.columns = [f"{x}_{y}" for x, y in w.columns]
    w = w.reset_index()
    rows = []
    tot = {}
    for (dom, cls), x in w.groupby(["domain", "cls"]):
        n = int(sizes.get((dom, cls), 0))
        r, e, f = x.t_R.mean(), x.t_E3.mean(), x.t_filter_E3.mean()
        rows.append({"domain": dom, "class": cls, "n": len(x), "N": n, "direct ms": round(r, 1),
                     "with filter ms": round(e, 1), "of which filter": round(f, 1),
                     "diff ms": round(e - r, 1), "diff %": round(100 * (e - r) / r, 1)})
        t = tot.setdefault(dom, [0.0, 0.0])
        t[0] += n * r / 1000
        t[1] += n * e / 1000
    print(pd.DataFrame(rows).to_string(index=False))
    print("\npopulation totals (s): direct / with filter / difference")
    for dom, (r, e) in tot.items():
        print(dom, round(r, 1), round(e, 1), f"{e - r:+.1f} ({100 * (e - r) / r:+.1f}%)")
    r = sum(v[0] for v in tot.values())
    e = sum(v[1] for v in tot.values())
    print("all", round(r, 1), round(e, 1), f"{e - r:+.1f} ({100 * (e - r) / r:+.1f}%)")


if __name__ == "__main__":
    main()
