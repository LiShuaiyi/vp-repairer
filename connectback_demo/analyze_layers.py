#!/usr/bin/env python3
"""Per-level ablation of the embedded rejoin filter: what each level costs and
what it excludes.

Configurations (``run_rejoin_scan.py``, rejoin at T only):

* R  -- plain rejoin repair, no filter;
* E1 -- embedded filter, levels 0-1 (``--embedded-filter --filter-max-level 1``);
* E2 -- levels 0-2 (literals found unusable also reject SAT models);
* E3 -- levels 0-3, the method (literal sets found infeasible also reject models).

The marginal effect of level k is E_k - E_{k-1} (level 0-1 together: E1 - R).

Sample (``results/layers/sample.csv``): all cases (7 cohorts) classified by the
current filter verdict (``filter_variants/no2b``) and the stand-alone repair
(``unified_k``) into L2 (filtered at level 2), L3 (filtered at level 3), U_ok
(undecided, rejoined), U_fail (undecided, repair fails), separately for RG and
IN; 15 random cases per stratum (``sample.csv``) plus 10 more
(``sample_extra.csv``, ``*_extra_*`` files, run after the first batch with the
same protocol; RG U_fail has only 22 cases in all).  Each configuration runs twice, serially on
one E-core, in the order R E1 E2 E3 | E3 E2 E1 R; the per-case time is the mean
of the two runs (process CPU time of the rejoin attempt, including the
initialization and the filter).  Totals are weighted by the stratum sizes of
``results/layers/population.csv`` (cohorts overlap for IN; counted as run).

Run: cd connectback_demo && python analyze_layers.py
"""

from pathlib import Path

import pandas as pd

from build_in_exclusions import KEY, flag

R = Path(__file__).resolve().parent / "results" / "layers"
CONFIGS = ("R", "E1", "E2", "E3")
COHORTS = ("original", "prescan", "prescan_rg1", "in", "in_tail", "paper_main", "paper_hand_draft")
LEVEL_COLS = ("ef_cpu_ctx", "ef_cpu_l0", "ef_cpu_l1", "ef_cpu_l2", "ef_cpu_l2_extract", "ef_cpu_l3", "ef_cpu_l3_poly")


def load():
    rows = []
    for run in ("run1", "run2"):
        for cfg in CONFIGS:
            for c in COHORTS:
                for f in (R / run / f"{c}_{cfg}_attempts.csv", R / run / f"{c}_{cfg}_extra_attempts.csv"):
                    if not f.exists():
                        continue
                    a = pd.read_csv(f)
                    a = a[a["mode"] == "rejoin_at_end"].drop_duplicates(KEY).copy()
                    a["cohort"], a["cfg"], a["run"] = c, cfg, run
                    rows.append(a)
    a = pd.concat(rows, ignore_index=True)
    a["success"] = flag(a.success)
    for col in ("ef_filtered",):
        if col in a:
            a[col] = flag(a[col])
    return a


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    sample = pd.concat([pd.read_csv(R / f) for f in ("sample.csv", "sample_extra.csv") if (R / f).exists()])
    pop = pd.read_csv(R / "population.csv")
    pop = pop[pop.cls != "other"]
    sizes = pop.groupby(["domain", "cls"]).size().rename("N")
    a = load().merge(sample[KEY + ["cohort", "domain", "cls"]], on=KEY + ["cohort"])
    runs = a.groupby("cfg").run.nunique().to_dict()
    print("runs per configuration:", runs)

    # Correctness: the same rejoin outcome and deviation in every configuration and run.
    dev = a.sum_position_dev if "sum_position_dev" in a else pd.Series(float("nan"), index=a.index)
    a["dev"] = dev.round(6)
    g = a.groupby(KEY + ["cohort"])
    bad = g.success.nunique().gt(1) | g.dev.nunique(dropna=False).gt(1)
    print("cases with different outcome/deviation across configurations:", int(bad.sum()))
    if bad.any():
        print(a.set_index(KEY + ["cohort"]).loc[bad[bad].index][["cfg", "run", "success", "dev", "iterations"]])
    e = a[a.cfg != "R"]
    exp = {"E1": {"L2": False, "L3": False}, "E2": {"L2": True, "L3": False}, "E3": {"L2": True, "L3": True}}
    wrong = e[e.apply(lambda r: bool(r.ef_filtered) != exp[r.cfg].get(r.cls, False), axis=1)]
    print("filter verdicts different from the class:", len(wrong))
    if len(wrong):
        print(wrong[KEY + ["cohort", "cfg", "cls", "ef_filtered", "ef_level", "ef_error"]].to_string(index=False))

    # Per-case mean over the two runs.
    num = ["cpu_time", "iterations", "ef_cpu", "ef_skips", "ef_bad_literals", "ef_infeasible_sets"] + list(LEVEL_COLS)
    num = [c for c in num if c in a]
    m = a.groupby(KEY + ["cohort", "domain", "cls", "cfg"])[num].mean().reset_index()
    w = m.pivot_table(index=KEY + ["cohort", "domain", "cls"], columns="cfg", values="cpu_time").reset_index()
    it = m.pivot_table(index=KEY + ["cohort", "domain", "cls"], columns="cfg", values="iterations").reset_index()
    w["d01"] = w.E1 - w.R      # levels 0-1 (and the embedding)
    w["d2"] = w.E2 - w.E1      # level 2
    w["d3"] = w.E3 - w.E2      # level 3
    w["dall"] = w.E3 - w.R

    print("\nmean CPU time per case (ms) by stratum; Δ = marginal of a level (negative = saves time)")
    rows = []
    for (dom, cls), x in w.groupby(["domain", "cls"]):
        i = it[(it.domain == dom) & (it.cls == cls)]
        rows.append({"domain": dom, "class": cls, "n": len(x), "N": int(sizes.get((dom, cls), 0)),
                     **{f"{c} ms": round(1000 * x[c].mean(), 1) for c in CONFIGS},
                     "Δ0-1": round(1000 * x.d01.mean(), 1), "Δ2": round(1000 * x.d2.mean(), 1),
                     "Δ3": round(1000 * x.d3.mean(), 1), "Δall": round(1000 * x.dall.mean(), 1),
                     "iter R/E1/E2/E3": "/".join(f"{i[c].mean():.2f}" for c in CONFIGS)})
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))

    print("\nweighted totals over the population (s): N x stratum mean")
    tot = {}
    for col in ("R", "E1", "E2", "E3", "d01", "d2", "d3", "dall"):
        tot[col] = sum(sizes.get((dom, cls), 0) * x[col].mean() for (dom, cls), x in w.groupby(["domain", "cls"]))
    print({k: round(v, 1) for k, v in tot.items()})
    for dom in ("RG", "IN"):
        sub = {col: sum(sizes.get((dom, cls), 0) * x[col].mean() for (d, cls), x in w.groupby(["domain", "cls"]) if d == dom)
               for col in ("R", "E3", "d01", "d2", "d3")}
        print(dom, {k: round(v, 1) for k, v in sub.items()})

    print("\nfilter CPU per level in E3 (ms, mean) and exclusions")
    f3 = m[m.cfg == "E3"]
    rows = []
    for (dom, cls), x in f3.groupby(["domain", "cls"]):
        rows.append({"domain": dom, "class": cls, **{c.replace("ef_cpu_", ""): round(1000 * x[c].mean(), 2) for c in LEVEL_COLS},
                     "filter total": round(1000 * x.ef_cpu.mean(), 1), "repair part": round(1000 * (x.cpu_time - x.ef_cpu).mean(), 1),
                     "unusable literals": round(x.ef_bad_literals.mean(), 2), "infeasible sets": round(x.ef_infeasible_sets.mean(), 2),
                     "models skipped": round(x.ef_skips.mean(), 2)})
    print(pd.DataFrame(rows).to_string(index=False))

    # Estimate with less noise.  The total-time differences of undecided cases are
    # dominated by run-to-run noise of the monitor (std ~50-65 ms per case for RG),
    # while the filter's own CPU per level is measured directly.  So: cost of level
    # k = its measured CPU on every case it runs on (E3 columns); saving of level
    # k = the drop of the repair part (CPU minus filter) on the cases it decides
    # (L2 cases: E1 -> E2, L3 cases: E2 -> E3); the repair part of undecided cases
    # is taken as unchanged (skipped models save ~ms).
    m["rep"] = m.cpu_time - m.ef_cpu.fillna(0)
    rep = m.pivot_table(index=["domain", "cls"], columns="cfg", values="rep")
    cost = f3.groupby(["domain", "cls"])[list(LEVEL_COLS)].mean()
    cost["c01"] = cost.ef_cpu_ctx + cost.ef_cpu_l0 + cost.ef_cpu_l1
    print("\nestimate: measured filter CPU per level, saving = drop of the repair part on decided cases (s, population)")
    est = []
    for dom in ("RG", "IN"):
        n = {cls: int(sizes.get((dom, cls), 0)) for cls in ("L2", "L3", "U_ok", "U_fail")}
        c = cost.loc[dom]
        cost01 = sum(n[k] * c.loc[k, "c01"] for k in n)
        cost2 = sum(n[k] * c.loc[k, "ef_cpu_l2"] for k in n)
        cost3 = sum(n[k] * c.loc[k, "ef_cpu_l3"] for k in n)
        save2 = n["L2"] * (rep.loc[(dom, "L2"), "E1"] - rep.loc[(dom, "L2"), "E2"])
        save3 = n["L3"] * (rep.loc[(dom, "L3"), "E2"] - rep.loc[(dom, "L3"), "E3"])
        base = sum(n[k] * (rep.loc[(dom, k), "R"]) for k in n)
        est.append({"domain": dom, "R total": round(base, 1), "cost 0-1": round(cost01, 1),
                    "cost 2": round(cost2, 1), "saved 2": round(save2, 1), "net 2": round(cost2 - save2, 1),
                    "cost 3": round(cost3, 1), "saved 3": round(save3, 1), "net 3": round(cost3 - save3, 1),
                    "net all": round(cost01 + cost2 - save2 + cost3 - save3, 1),
                    "saved per decided case L2/L3 (ms)": f"{1000 * save2 / max(n['L2'], 1):.0f}/{1000 * save3 / max(n['L3'], 1):.0f}"})
    print(pd.DataFrame(est).to_string(index=False))
    save3 = {dom: rep.loc[(dom, "L3"), "E2"] - rep.loc[(dom, "L3"), "E3"] for dom in ("RG", "IN")}

    print("\nmodels skipped (mean per case) E2 / E3")
    for (dom, cls), x in m[m.cfg.isin(["E2", "E3"])].groupby(["domain", "cls"]):
        print(dom, cls, x.groupby("cfg").ef_skips.mean().round(2).to_dict())

    print("\ncases decided per level (population, current filter)")
    print(pd.crosstab(pop.cls, pop.domain))
    if (R / "l3_ablation" / "run1").exists():
        l3_ablation(pop, sizes, save3)


def l3_ablation(pop, sizes, save3):
    """Level 3 with / without the polytope (``--no-l3-polytope``), filter only.

    Run on the sample plus the level-3 cases not in it (all 75), twice
    (full nopoly | nopoly full).  Splits level 3 into the interval part (literal
    sets refuted by interval propagation, i.e. combination conflicts) and the
    polytope part (sets only the polytope refutes).
    """
    rows = []
    for run in ("run1", "run2"):
        for f in sorted((R / "l3_ablation" / run).glob("*.csv")):
            cohort, cfg = f.stem.rsplit("_", 1)
            x = pd.read_csv(f)
            x["cohort"], x["cfg"], x["run"] = cohort, cfg, run
            rows.append(x)
    a = pd.concat(rows, ignore_index=True)
    a["filtered"] = flag(a.filtered)
    # Absent when the level (or its polytope) did not run.
    a[["cpu_l3", "cpu_l3_poly"]] = a[["cpu_l3", "cpu_l3_poly"]].fillna(0.0)
    a = a.merge(pop[KEY + ["cohort", "domain", "cls"]], on=KEY + ["cohort"])
    print("\n=== level 3 with / without the polytope (filter only) ===")
    print("runs:", a.groupby("cfg").run.nunique().to_dict(), "cases:", a[KEY + ["cohort"]].drop_duplicates().shape[0])
    full = a[a.cfg == "full"]
    exp = full.cls.isin(["L2", "L3"])
    print("full: verdicts different from the class:", int((full.filtered != exp).sum()))
    nop = a[a.cfg == "nopoly"]
    print("nopoly: filtered cases outside L2/L3:", int((nop.filtered & ~nop.cls.isin(["L2", "L3"])).sum()))
    l3 = a[(a.cls == "L3") & (a.run == "run1")].pivot_table(index=KEY + ["cohort", "domain"], columns="cfg", values="filtered", aggfunc="first").reset_index()
    f1 = full[(full.cls == "L3") & (full.run == "run1")][KEY + ["cohort", "enum_checks", "interval_empty", "polytope_empty", "polytope_runs"]]
    l3 = l3.merge(f1, on=KEY + ["cohort"])
    print("\nlevel-3 cases: decided without the polytope, and how the full level 3 refuted them")
    print(l3.groupby(["domain", "group", "nopoly", "enum_checks", "interval_empty", "polytope_empty"]).size().rename("cases").reset_index().to_string(index=False))
    dec = {dom: {"intervals": int(x.nopoly.sum()), "polytope": int((~x.nopoly.astype(bool)).sum())} for dom, x in l3.groupby("domain")}
    # Cost: level-3 CPU per stratum (mean of the two runs per case), weighted by the population.
    c = a.groupby(KEY + ["cohort", "domain", "cls", "cfg"])[["cpu_l3", "cpu_l3_poly"]].mean().reset_index()
    t = c.pivot_table(index=["domain", "cls"], columns="cfg", values="cpu_l3")
    print("\nlevel-3 CPU per case (ms): full / nopoly; polytope part of full")
    pp = c[c.cfg == "full"].groupby(["domain", "cls"]).cpu_l3_poly.mean()
    print(pd.DataFrame({"full": (1000 * t["full"]).round(2), "nopoly": (1000 * t["nopoly"]).round(2), "poly in full": (1000 * pp).round(2)}).to_string())
    out = []
    for dom in ("RG", "IN"):
        cf = sum(sizes.get((dom, k), 0) * t.loc[(dom, k), "full"] for k in ("L3", "U_ok", "U_fail") if (dom, k) in t.index)
        cn = sum(sizes.get((dom, k), 0) * t.loc[(dom, k), "nopoly"] for k in ("L3", "U_ok", "U_fail") if (dom, k) in t.index)
        d = dec.get(dom, {"intervals": 0, "polytope": 0})
        out.append({"domain": dom, "interval part: cost s": round(cn, 1), "decided": d["intervals"], "saved s": round(d["intervals"] * save3[dom], 1),
                    "polytope part: cost s": round(cf - cn, 1), "decided ": d["polytope"], "saved s ": round(d["polytope"] * save3[dom], 1),
                    "saved per case ms": round(1000 * save3[dom], 0)})
    print("\nsplit of level 3 over the population (cost = level-3 CPU; saved = decided x saving per decided case)")
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    main()
