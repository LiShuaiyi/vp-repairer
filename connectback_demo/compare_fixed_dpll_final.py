#!/usr/bin/env python3
"""Current method before vs after a change, per case (9.20).

Default: the original vs the fixed DomainDPLL (``results/final_fixed_dpll``);
``python compare_fixed_dpll_final.py results/final_in_turning`` compares the
run after the IN turning-region fix (PVE, ``semantic_predicate_regions.py``).

``results/final/``: current method as in 9.18 (original DomainDPLL);
``results/final_fixed_dpll/``: the same ``tools/run_full_final.sh`` after the
backtracking of ``DomainDPLL`` was fixed (11.3 item 8).  Cases as in the main
tables (``compare_final.excluded``).

Prints per cohort: one-sided success, rejoin at T, filtered, wrong filter
verdicts, undetermined (old -> new); cases whose outcome, filter verdict or
level changed (written to ``results/final_fixed_dpll/changes.csv``); for the
cases with the same outcome: how many have the same solution (deviation, peak
|a|), the same number of iterations, and the core time (median, total).

Run: cd connectback_demo && python compare_fixed_dpll_final.py
"""

from pathlib import Path

import sys

import pandas as pd

from build_in_exclusions import KEY, flag
from compare_final import excluded

R = Path(__file__).resolve().parent / "results"
OLD = R / "final"
NEW = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else R / "final_fixed_dpll"
COHORTS = ("original", "prescan", "prescan_rg1", "in", "in_tail", "paper_main", "paper_hand_draft")
COLS = ["sum_position_dev", "max_abs_acceleration", "iterations", "core_time", "ef_filtered", "ef_level", "ef_time",
        "rt_domain_dict", "wall_time"]


def frame(d, cohort):
    s = pd.read_csv(d / f"{cohort}_atT_summary.csv")
    s = s[s.error.isna()].drop_duplicates(KEY).set_index(KEY)
    a = pd.read_csv(d / f"{cohort}_atT_attempts.csv").drop_duplicates(KEY + ["mode"])
    r = a[a["mode"] == "rejoin_at_end"].set_index(KEY)
    o = a[a["mode"] == "onesided"].set_index(KEY)
    f = s[["onesided_success", "rejoin_at_end_success"]].copy()
    for c in COLS:
        f[f"r_{c}"] = r[c] if c in r else None
    for c in ("sum_position_dev", "iterations", "core_time"):
        f[f"o_{c}"] = o[c] if c in o else None
    f = f.reset_index()
    ex = excluded(cohort).assign(x=1)
    f = f.merge(ex, on=KEY, how="left")
    f = f[f.x.isna()].drop(columns="x")
    f["one"], f["rejoin"], f["filt"] = (flag(f.onesided_success), flag(f.rejoin_at_end_success),
                                        flag(f.r_ef_filtered))
    return f


def counts(f):
    fail = ~f.rejoin
    return (int(f.one.sum()), int(f.rejoin.sum()), int((f.filt & fail).sum()), int((f.filt & f.rejoin).sum()),
            int((~f.filt & fail).sum()))


def main():
    pd.set_option("display.width", 250)
    rows, changes, same = [], [], []
    for c in COHORTS:
        if not (NEW / f"{c}_atT_summary.csv").exists():
            print(c, "missing")
            continue
        o, n = frame(OLD, c), frame(NEW, c)
        m = o.merge(n, on=KEY, suffixes=("_old", "_new"))
        co, cn = counts(o), counts(n)
        rows.append({"cohort": c, "cases": f"{len(o)} -> {len(n)} (both {len(m)})",
                     **{k: f"{a} -> {b}" for k, a, b in zip(("one-sided", "rejoin", "filtered", "wrong", "undet."),
                                                         co, cn)}})
        diff = ((m.one_old != m.one_new) | (m.rejoin_old != m.rejoin_new) | (m.filt_old != m.filt_new)
                | (m.r_ef_level_old.astype(str) != m.r_ef_level_new.astype(str)))
        if diff.any():
            changes.append(m[diff].assign(cohort=c))
        k = m[~diff].assign(cohort=c)
        same.append(k)
    print(pd.DataFrame(rows).to_string(index=False))
    if changes:
        ch = pd.concat(changes, ignore_index=True)
        ch.to_csv(NEW / "changes.csv", index=False)  # noqa
        print(f"\n{len(ch)} changed cases (outcome / filter verdict / level):")
        print(ch[["cohort"] + KEY + ["one_old", "one_new", "rejoin_old", "rejoin_new", "filt_old", "filt_new",
                                     "r_ef_level_old", "r_ef_level_new"]].to_string(index=False))
    else:
        print("\nno case changed outcome, filter verdict or level")
    k = pd.concat(same, ignore_index=True)

    def eq(a, b, tol=1e-6):
        return ((a - b).abs() <= tol) | (a.isna() & b.isna())

    ok = k[k.rejoin_old]
    print(f"\nrejoined in both: {len(ok)}; same deviation {int(eq(ok.r_sum_position_dev_old, ok.r_sum_position_dev_new).sum())},"
          f" same peak |a| {int(eq(ok.r_max_abs_acceleration_old, ok.r_max_abs_acceleration_new).sum())}")
    one = k[k.one_old]
    print(f"one-sided success in both: {len(one)}; same deviation "
          f"{int(eq(one.o_sum_position_dev_old, one.o_sum_position_dev_new).sum())},"
          f" same iterations {int(eq(one.o_iterations_old, one.o_iterations_new).sum())}")
    k["dom"] = k.cohort.map(lambda c: "RG" if c in ("original", "prescan", "prescan_rg1") else "IN")
    k["state"] = k.rejoin_old.map({True: "rejoin"}).fillna(k.filt_old.map({True: "filtered", False: "undet."}))
    k["it_same"] = eq(k.r_iterations_old, k.r_iterations_new)
    g = k.groupby(["dom", "group", "state"]).agg(
        n=("it_same", "size"), same_iterations=("it_same", "sum"),
        it_old=("r_iterations_old", "mean"), it_new=("r_iterations_new", "mean"),
        core_old_ms=("r_core_time_old", lambda x: 1000 * x.median()),
        core_new_ms=("r_core_time_new", lambda x: 1000 * x.median()))
    print("\nrejoin attempt with unchanged outcome, by rule (core time: median, ms; separate runs, noisy):")
    print(g.round(2).to_string())
    allm = pd.concat([frame(OLD, c).merge(frame(NEW, c), on=KEY, suffixes=("_old", "_new")).assign(cohort=c)
                      for c in COHORTS if (NEW / f"{c}_atT_summary.csv").exists()], ignore_index=True)
    allm["dom"] = allm.cohort.map(lambda c: "RG" if c in ("original", "prescan", "prescan_rg1") else "IN")
    print("\nPVE (domain dict) and attempt time per case, all cases (ms; median / mean):")
    for dom, x in allm.groupby("dom"):
        for col in ("r_rt_domain_dict", "r_core_time", "r_wall_time", "r_ef_time"):
            o, n = 1000 * x[f"{col}_old"], 1000 * x[f"{col}_new"]
            print(f"  {dom} {col[2:]:15s} old {o.median():7.1f} / {o.mean():7.1f}   new {n.median():7.1f} / {n.mean():7.1f}")


if __name__ == "__main__":
    main()
