#!/usr/bin/env python3
"""Timing with the latest filter (9.20.8), direct repair vs embedded filter, RG and IN.

Latest: ``results/latest_timing/pass{1,2}/{R,E3}`` (``tools/run_latest_timing.sh``).
lpfix: the same with the time of failed (infeasible) LP solves counted in the
LP time (``vp_repairer.py``; before, only successful solves were counted, so
failing direct repairs looked cheaper): ``results/lpfix_timing``.
Previous: RG ``results/vertex_cap_timing300`` (R, E3cap; 9.20.3), IN
``results/in_timing_aligned`` (R, E3; 9.20.7).  Same layered samples, two passes
with the cores swapped.  Time per case = repair core time (no monitor) + filter
time, the faster of the two passes; weighted by the stratum sizes of
``results/layers/population.csv``.

Run: cd connectback_demo && python analyze_latest_timing.py
"""

from pathlib import Path

import pandas as pd

from build_in_exclusions import KEY, flag

HERE = Path(__file__).resolve().parent
R = HERE / "results"
COHORTS = {"RG": ("original", "prescan", "prescan_rg1"),
           "IN": ("in", "in_tail", "paper_main", "paper_hand_draft")}
RUNS = {"previous": {"RG": (R / "vertex_cap_timing300", {"R": "R", "E3": "E3cap"}),
                     "IN": (R / "in_timing_aligned", {"R": "R", "E3": "E3"})},
        "latest": {"RG": (R / "latest_timing", {"R": "R", "E3": "E3"}),
                   "IN": (R / "latest_timing", {"R": "R", "E3": "E3"})},
        "lpfix": {"RG": (R / "lpfix_timing", {"R": "R", "E3": "E3"}),
                  "IN": (R / "lpfix_timing", {"R": "R", "E3": "E3"})}}
CLASSES = ("L2", "L3", "U_ok", "U_fail")


def load(run, dom):
    base, cfgs = RUNS[run][dom]
    rows = []
    for p in ("pass1", "pass2"):
        for cfg, d in cfgs.items():
            for c in COHORTS[dom]:
                for s in ("sample", "extra"):
                    f = base / p / d / f"{c}_{s}_attempts.csv"
                    if not f.exists():
                        continue
                    a = pd.read_csv(f)
                    a = a[a["mode"] == "rejoin_at_end"].drop_duplicates(KEY).copy()
                    a["cohort"], a["cfg"], a["pass"] = c, cfg, p
                    rows.append(a)
    a = pd.concat(rows, ignore_index=True)
    a["success"] = flag(a.success)
    for col in ("core_time", "ef_time"):
        a[col] = pd.to_numeric(a.get(col), errors="coerce").fillna(0.0) * 1000
    a["t"] = a.core_time + a.ef_time
    a["filtered"] = a.get("ef_verdict", pd.Series("", index=a.index)).astype(str).str.startswith("infeasible")
    return a


def main():
    pd.set_option("display.width", 220)
    pop = pd.read_csv(R / "layers" / "population.csv")
    pop = pop[pop.cls != "other"]
    keys = KEY + ["cohort"]
    for dom in ("RG", "IN"):
        sizes = pop[pop.domain == dom].groupby("cls").size()
        w, out, totals = {}, [], {}
        for run in [r for r in RUNS if (RUNS[r][dom][0] / "pass1").exists()]:
            a = load(run, dom).merge(pop[pop.domain == dom][keys + ["cls"]], on=keys)
            print(dom, run, "runs:", a.groupby(["cfg", "pass"]).size().to_dict())
            s = a.groupby(keys + ["cfg"]).success.agg(["first", "nunique"])
            print("  outcome differs across passes:", int((s["nunique"] > 1).sum()),
                  "| R vs E3:", int((s["first"].unstack("cfg").R != s["first"].unstack("cfg").E3).sum()))
            w[run] = a.groupby(keys + ["cls", "cfg"])[["t", "ef_time", "success"]].agg(
                {"t": "min", "ef_time": "min", "success": "first"}).unstack("cfg")
        runs = list(w)
        for r0, r1 in zip(runs, runs[1:]):
            both = w[r0].index.intersection(w[r1].index)
            for cfg in ("R", "E3"):
                d = (w[r0].loc[both, ("success", cfg)] != w[r1].loc[both, ("success", cfg)]).sum()
                print(f"  {cfg} outcome {r0} vs {r1} differs on {int(d)} of {len(both)} cases")
        for cls in CLASSES:
            row = {"class": cls, "N": int(sizes.get(cls, 0))}
            for run in w:
                lv = w[run].index.get_level_values("cls")
                if cls not in lv:
                    continue
                x = w[run].xs(cls, level="cls")
                row[f"n {run}"] = len(x)
                row[f"R {run}"] = round(x[("t", "R")].mean(), 1)
                row[f"E3 {run}"] = round(x[("t", "E3")].mean(), 1)
                row[f"filter {run}"] = round(x[("ef_time", "E3")].mean(), 1)
                t = totals.setdefault(run, [0.0, 0.0])
                t[0] += row["N"] * x[("t", "R")].mean() / 1000
                t[1] += row["N"] * x[("t", "E3")].mean() / 1000
            out.append(row)
        print(pd.DataFrame(out).to_string(index=False))
        for run, (r, e) in totals.items():
            print(f"  {dom} {run}: direct {r:.1f} s, filter-first {e:.1f} s ({100 * (e - r) / r:+.1f}%)")
        print()


if __name__ == "__main__":
    main()
