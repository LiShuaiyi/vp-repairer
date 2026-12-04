#!/usr/bin/env python3
"""Counterexample-guided safe-distance leads and the smoothing LP: sample comparison.

Configurations (rejoin at T, no filter, layered sample of ``results/layers``):

* base    -- current repair (``results/layers/run1/<cohort>_R[_extra]_attempts.csv``);
* cex_smooth   -- ``--counterexample-leads`` (``results/cex/cex_smooth``);
* cex_nosmooth -- ``--counterexample-leads --no-lp-smoothing`` (``results/cex/cex_nosmooth``).

Reports per stratum (``results/layers/population.csv`` classes): rejoin
successes, cases whose outcome changed, deviation and jerk of the cases that
rejoin in both, and the repair time without the monitor (``core_time``).

Run: cd connectback_demo && python analyze_cex.py
"""

from pathlib import Path

import pandas as pd

from build_in_exclusions import KEY, flag

HERE = Path(__file__).resolve().parent
L = HERE / "results" / "layers"
C = HERE / "results" / "cex"
COHORTS = ("original", "prescan", "prescan_rg1", "in", "in_tail", "paper_main", "paper_hand_draft")


def load(cfg):
    rows = []
    for c in COHORTS:
        for s in ("sample", "extra"):
            if cfg == "base":
                f = L / "run1" / (f"{c}_R_attempts.csv" if s == "sample" else f"{c}_R_extra_attempts.csv")
            else:
                f = C / cfg / f"{c}_{s}_attempts.csv"
            if f.exists():
                a = pd.read_csv(f)
                a = a[a["mode"] == "rejoin_at_end"].drop_duplicates(KEY).copy()
                a["cohort"] = c
                rows.append(a)
    a = pd.concat(rows, ignore_index=True)
    a["success"] = flag(a.success)
    a["cfg"] = cfg
    return a


def main():
    pd.set_option("display.width", 220)
    pop = pd.read_csv(L / "population.csv")
    data = {cfg: load(cfg) for cfg in ("base", "cex_smooth", "cex_nosmooth")}
    keys = KEY + ["cohort"]
    m = data["base"][keys + ["success", "sum_position_dev", "max_abs_jerk", "core_time", "iterations"]]
    for cfg in ("cex_smooth", "cex_nosmooth"):
        x = data[cfg][keys + ["success", "sum_position_dev", "max_abs_jerk", "core_time", "iterations"]
                      + [c for c in ("cex_resolves",) if c in data[cfg]]]
        m = m.merge(x, on=keys, suffixes=("", f"_{cfg}"))
    m = m.merge(pop[keys + ["domain", "cls"]], on=keys)
    print("cases:", len(m))
    rows = []
    for (dom, cls), x in m.groupby(["domain", "cls"]):
        r = {"domain": dom, "class": cls, "n": len(x)}
        for cfg, suf in (("base", ""), ("cex_smooth", "_cex_smooth"), ("cex_nosmooth", "_cex_nosmooth")):
            r[f"ok {cfg}"] = int(x[f"success{suf}"].sum())
            r[f"core ms {cfg}"] = round(1000 * x[f"core_time{suf}"].mean(), 1)
        for cfg in ("cex_smooth", "cex_nosmooth"):
            r[f"won {cfg}"] = int((~x.success & x[f"success_{cfg}"]).sum())
            r[f"lost {cfg}"] = int((x.success & ~x[f"success_{cfg}"]).sum())
            if f"cex_resolves_{cfg}" in x:
                r[f"resolves {cfg}"] = int(x[f"cex_resolves_{cfg}"].fillna(0).sum())
        rows.append(r)
    t = pd.DataFrame(rows)
    print(t.T.to_string())
    print("\ncases rejoined in all three: deviation (sum, m) and max |jerk| (median)")
    both = m[m.success & m.success_cex_smooth & m.success_cex_nosmooth]
    for col in ("sum_position_dev", "max_abs_jerk"):
        print(col, {cfg: round(both[col + suf].median(), 2)
                    for cfg, suf in (("base", ""), ("cex_smooth", "_cex_smooth"), ("cex_nosmooth", "_cex_nosmooth"))})
    print("\nchanged outcomes:")
    ch = m[(m.success != m.success_cex_smooth) | (m.success != m.success_cex_nosmooth)]
    print(ch[keys + ["cls", "success", "success_cex_smooth", "success_cex_nosmooth"]].to_string(index=False))


if __name__ == "__main__":
    main()
