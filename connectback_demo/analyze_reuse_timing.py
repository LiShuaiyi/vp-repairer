#!/usr/bin/env python3
"""Filter speed-ups (constraint reuse, faster polytope): direct repair vs embedded filter.

Timing run ``results/reuse_timing/pass{1,2}/{R,E3old,E3new}`` (``tools/run_reuse_timing.sh``):
R = direct repair, E3old = embedded filter as in 9.17 (no constraint reuse,
original polytope), E3new = with constraint reuse and the faster polytope.
Current method, layered sample of 9.14, the three configurations of a pass
at the same time on three E-cores, cores rotated in the second pass.

Time per case = repair core time (``core_time``, all steps except the
monitor) + filter time (``ef_time``), the faster of the two passes (the doc's
numbers, 9.19; one-off stalls of ~150 ms dominate the mean of 25 cases) and,
for comparison, the mean of the two passes; weighted by the stratum sizes of
``results/layers/population.csv``.
The monitor check is not part of the repair time (as in 9.17).

Run: cd connectback_demo && python analyze_reuse_timing.py [run_dir]
(default ``results/reuse_timing``; ``results/reuse_timing_rg`` is the RG-only
rerun after the reuse cache stopped deep-copying, ``tools/run_reuse_timing.sh``
with ``COHORTS``).
"""

import os
import sys
from pathlib import Path

import pandas as pd

from build_in_exclusions import KEY, flag

HERE = Path(__file__).resolve().parent
T = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE / "results" / "reuse_timing"
L = HERE / "results" / "layers"
COHORTS = ("original", "prescan", "prescan_rg1", "in", "in_tail", "paper_main", "paper_hand_draft")
#: Configurations (direct repair first); ``TIMING_CFGS=R,E3nocap,E3cap`` for
#: ``tools/run_vertex_cap_timing.sh``.
CFGS = tuple(os.environ.get("TIMING_CFGS", "R,E3old,E3new").split(","))
R0, OLD, NEW = CFGS


def load():
    rows = []
    for p in ("pass1", "pass2"):
        for cfg in CFGS:
            for c in COHORTS:
                for s in ("sample", "extra"):
                    f = T / p / cfg / f"{c}_{s}_attempts.csv"
                    if not f.exists():
                        continue
                    a = pd.read_csv(f)
                    a = a[a["mode"] == "rejoin_at_end"].drop_duplicates(KEY).copy()
                    a["cohort"], a["cfg"], a["pass"] = c, cfg, p
                    rows.append(a)
    a = pd.concat(rows, ignore_index=True)
    a["success"] = flag(a.success)
    for col in ("ef_time", "ef_cpu_l2_extract", "ef_cpu_l3_poly", "ef_reuse_hits", "rt_constraint_extraction",
                "rt_constraint_conversion"):
        a[col] = pd.to_numeric(a.get(col), errors="coerce").fillna(0.0)
    a["t"] = 1000 * (a.core_time + a.ef_time)
    return a


def main():
    for agg in ("min", "mean"):
        print(f"===== per case: {agg} of the two passes =====")
        report(agg)


def report(agg):
    pd.set_option("display.width", 250)
    pop = pd.read_csv(L / "population.csv")
    pop = pop[pop.cls != "other"]
    sizes = pop.groupby(["domain", "cls"]).size()
    keys = KEY + ["cohort"]
    a = load().merge(pop[keys + ["domain", "cls"]], on=keys)
    print("runs:", a.groupby(["cfg", "pass"]).size().to_dict())
    s = a.groupby(keys + ["cfg"]).success.agg(["first", "nunique"])
    print("cases with different outcome across passes:", int((s["nunique"] > 1).sum()))
    s = s["first"].unstack("cfg")
    print(f"different outcome vs {R0}:", {c: int((s[c] != s[R0]).sum()) for c in CFGS[1:]}, "of", len(s))
    w = a.groupby(keys + ["domain", "cls", "cfg"])[["t", "ef_time", "ef_cpu_l2_extract", "ef_cpu_l3_poly",
                                                    "ef_reuse_hits", "rt_constraint_extraction",
                                                    "rt_constraint_conversion"]].agg(agg).unstack("cfg")
    w.columns = [f"{x}_{y}" for x, y in w.columns]
    w = w.reset_index()
    rows, tot = [], {}
    for (dom, cls), x in w.groupby(["domain", "cls"]):
        n = int(sizes.get((dom, cls), 0))
        r = x[f"t_{R0}"].mean()
        o, e = x[f"t_{OLD}"].mean(), x[f"t_{NEW}"].mean()
        rows.append({"domain": dom, "class": cls, "n": len(x), "N": n,
                     "direct ms": round(r, 1),
                     f"{OLD} ms": round(o, 1), f"{NEW} ms": round(e, 1),
                     "filter old": round(1000 * x[f"ef_time_{OLD}"].mean(), 1),
                     "filter new": round(1000 * x[f"ef_time_{NEW}"].mean(), 1),
                     "poly old": round(1000 * x[f"ef_cpu_l3_poly_{OLD}"].mean(), 1),
                     "poly new": round(1000 * x[f"ef_cpu_l3_poly_{NEW}"].mean(), 1),
                     "repair extr+conv old": round(1000 * (x[f"rt_constraint_extraction_{OLD}"]
                                                           + x[f"rt_constraint_conversion_{OLD}"]).mean(), 1),
                     "repair extr+conv new": round(1000 * (x[f"rt_constraint_extraction_{NEW}"]
                                                           + x[f"rt_constraint_conversion_{NEW}"]).mean(), 1),
                     "reuse hits": round(x[f"ef_reuse_hits_{NEW}"].mean(), 2)})
        t = tot.setdefault(dom, [0.0, 0.0, 0.0])
        t[0] += n * r / 1000
        t[1] += n * o / 1000
        t[2] += n * e / 1000
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\npopulation totals (s): {R0}, {OLD}, {NEW}")
    allt = [0.0, 0.0, 0.0]
    for dom, t in list(tot.items()) + [("all", None)]:
        if t is None:
            t = allt
        else:
            allt = [u + v for u, v in zip(allt, t)]
        print(dom, [round(v, 1) for v in t],
              f"{OLD} {100 * (t[1] - t[0]) / t[0]:+.1f}%, {NEW} {100 * (t[2] - t[0]) / t[0]:+.1f}%")


if __name__ == "__main__":
    main()
