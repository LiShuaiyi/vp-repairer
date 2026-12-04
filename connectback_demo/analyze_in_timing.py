#!/usr/bin/env python3
"""IN timing before / after the 9.20 fixes, direct repair vs embedded filter.

Before: ``results/reuse_timing/pass{1,2}/{R,E3new}`` (code before the fixes);
after: ``results/in_timing_aligned/pass{1,2}/{R,E3}`` (``tools/run_in_timing.sh``).
Same IN layered sample, two passes with the cores rotated.  Time per case =
repair core time (no monitor) + filter time, the faster of the two passes;
weighted by the stratum sizes of ``results/layers/population.csv``.  Also the
PVE time (``rt_domain_dict``) and the case-level preprocessing of the turning
samples (``pre_turning_samples_cpu``, outside the attempt times).

Run: cd connectback_demo && python analyze_in_timing.py
"""

from pathlib import Path

import pandas as pd

from build_in_exclusions import KEY

HERE = Path(__file__).resolve().parent
R = HERE / "results"
COHORTS = ("in", "in_tail", "paper_main", "paper_hand_draft")
RUNS = {"before": (R / "reuse_timing", {"R": "R", "E3": "E3new"}),
        "after": (R / "in_timing_aligned", {"R": "R", "E3": "E3"})}


def load(run):
    base, cfgs = RUNS[run]
    rows = []
    for p in ("pass1", "pass2"):
        for cfg, d in cfgs.items():
            for c in COHORTS:
                for s in ("sample", "extra"):
                    f = base / p / d / f"{c}_{s}_attempts.csv"
                    if not f.exists():
                        continue
                    a = pd.read_csv(f)
                    a = a[a["mode"] == "rejoin_at_end"].drop_duplicates(KEY).copy()
                    sm = pd.read_csv(base / p / d / f"{c}_{s}_summary.csv").drop_duplicates(KEY)
                    if "pre_turning_samples_cpu" in sm:
                        a = a.merge(sm[KEY + ["pre_turning_samples_cpu"]], on=KEY, how="left")
                    a["cohort"], a["cfg"], a["pass"] = c, cfg, p
                    rows.append(a)
    a = pd.concat(rows, ignore_index=True)
    for col in ("core_time", "ef_time", "rt_domain_dict", "pre_turning_samples_cpu"):
        a[col] = (pd.to_numeric(a[col], errors="coerce").fillna(0.0) if col in a else 0.0) * 1000
    a["t"] = a.core_time + a.ef_time
    a["success"] = a.success.astype(str).str.lower() == "true"
    return a


def main():
    pd.set_option("display.width", 220)
    pop = pd.read_csv(R / "layers" / "population.csv")
    pop = pop[(pop.cls != "other") & (pop.domain == "IN")]
    sizes = pop.groupby("cls").size()
    keys = KEY + ["cohort"]
    out, totals = [], {}
    w = {}
    for run in RUNS:
        a = load(run).merge(pop[keys + ["cls"]], on=keys)
        g = a.groupby(keys + ["cls", "cfg"])[["t", "ef_time", "rt_domain_dict", "pre_turning_samples_cpu"]].min()
        w[run] = g.unstack("cfg")
    for cls in ("L2", "L3", "U_ok", "U_fail"):
        row = {"class": cls, "N": int(sizes.get(cls, 0))}
        for run in RUNS:
            x = w[run].xs(cls, level="cls") if cls in w[run].index.get_level_values("cls") else None
            if x is None:
                continue
            row[f"n {run}"] = len(x)
            for cfg in ("R", "E3"):
                row[f"{cfg} {run}"] = round(x[("t", cfg)].mean(), 1)
            row[f"filter {run}"] = round(x[("ef_time", "E3")].mean(), 1)
            row[f"PVE {run}"] = round(x[("rt_domain_dict", "R")].mean(), 1)
            t = totals.setdefault(run, [0.0, 0.0])
            t[0] += row["N"] * x[("t", "R")].mean() / 1000
            t[1] += row["N"] * x[("t", "E3")].mean() / 1000
        out.append(row)
    print(pd.DataFrame(out).to_string(index=False))
    for run, (r, e) in totals.items():
        print(f"{run}: IN totals direct {r:.1f} s, filter-first {e:.1f} s ({100 * (e - r) / r:+.1f}%)")
    pre = w["after"][("pre_turning_samples_cpu", "R")]
    print(f"turning-sample preprocessing (after, per case, outside the attempts): median {pre.median():.1f} ms, "
          f"mean {pre.mean():.1f} ms, max {pre.max():.1f} ms")


if __name__ == "__main__":
    main()
