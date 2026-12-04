#!/usr/bin/env python3
"""Headline tables (method doc 9.0): per dataset and per rule.

Variants: ``original_tv`` (earlier runs, monitor's original tv); ``tv_fix``
(the 70 cases whose tv changes replaced by the reruns with ``tv_patch``,
``results/tv_fix/``); ``tv_fix_kept`` / ``tv_fix_excluded`` (without / only
the cases of ``tv_exclusions.csv``, whose tv is still not the first
violation).

Columns: cases, one-sided success, rejoin-at-T success (original solver ->
fixed DomainDPLL), not rejoinable, filtered (interval filter of the earlier
runs, and the default filter with the C++ polytope), wrongly filtered
(filtered although rejoin at T succeeds with either solver), undetermined.
All counts are per (group, scenario, ego), duplicates removed.

Run: python connectback_demo/summarize_headline.py
"""

from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
KEY = ["group", "scenario_id", "ego_id"]
GROUP_NAME = {"rg1": "RG1", "rg1_rg3": "RG1+RG3", "rg2": "RG2", "rg3": "RG3"}
DATASETS = {
    "original": dict(onesided="rg_exact60_comfort_summary.csv",
                     rejoin="rg_exact60_comfort_atT_exactjunction_summary.csv",
                     fixed="rg_exact60_comfort_atT_exactjunction_fixeddpll_summary.csv",
                     filter_box="rg_exact60_comfort_filter.csv", filter_poly="polytope/full/original.csv"),
    "prescan": dict(onesided="prescan_comfort_atT_exactjunction_summary.csv",
                    rejoin="prescan_comfort_atT_exactjunction_summary.csv",
                    fixed="prescan_comfort_atT_exactjunction_fixeddpll_summary.csv",
                    filter_box="prescan_comfort_filter.csv", filter_poly="polytope/full/prescan.csv"),
    "prescan_rg1": dict(onesided="prescan_rg1_comfort_atT_exactjunction_summary.csv",
                        rejoin="prescan_rg1_comfort_atT_exactjunction_summary.csv",
                        fixed="prescan_rg1_comfort_atT_exactjunction_fixeddpll_summary.csv",
                        filter_box="prescan_rg1_comfort_filter.csv", filter_poly="polytope/full/prescan_rg1.csv"),
}


def flag(series):
    return series.astype(str).str.strip().str.lower() == "true"


def load(name, column, new):
    d = pd.read_csv(RESULTS / name if not isinstance(name, Path) else name).drop_duplicates(KEY)
    return d[KEY + [column]].rename(columns={column: new}).assign(**{new: lambda x: flag(x[new])})


def dataset_frame(cohort, files):
    d = load(files["onesided"], "onesided_success", "one")
    d = d.merge(load(files["rejoin"], "rejoin_at_end_success", "rejoin"), on=KEY)
    fixed = load(files["fixed"], "rejoin_at_end_success", "rejoin_fixed")
    fixed = fixed.merge(load(files["fixed"], "onesided_success", "one_fixed"), on=KEY)
    d = d.merge(fixed, on=KEY)
    d = d.merge(load(files["filter_box"], "filtered", "filtered_box"), on=KEY)
    d = d.merge(load(files["filter_poly"], "filtered", "filtered_poly"), on=KEY)
    d["cohort"] = cohort
    return d


def counts(d):
    out = {"cases": len(d), "one": int(d.one.sum()), "one_fixed": int(d.one_fixed.sum()),
           "rejoin": int(d.rejoin.sum()), "rejoin_fixed": int(d.rejoin_fixed.sum())}
    for solver, col in (("", "rejoin"), ("_fixed", "rejoin_fixed")):
        fail = ~d[col]
        out[f"fail{solver}"] = int(fail.sum())
        for f in ("box", "poly"):
            filtered = d[f"filtered_{f}"]
            out[f"filtered_{f}{solver}"] = int((filtered & fail).sum())
            out[f"undetermined_{f}{solver}"] = int((~filtered & fail).sum())
    out["wrongly_filtered"] = int(((d.filtered_box | d.filtered_poly) & (d.rejoin | d.rejoin_fixed)).sum())
    return out


def table(d, by):
    rows = [{by: k, **counts(g)} for k, g in d.groupby(by, sort=True)]
    rows.append({by: "total", **counts(d)})
    return pd.DataFrame(rows)


def with_tv_fix(d):
    """Replace the cases whose tv changes by the reruns with ``tv_patch``."""
    fix = RESULTS / "tv_fix"
    new = load(fix / "changed_atT_summary.csv", "onesided_success", "one")
    new = new.merge(load(fix / "changed_atT_summary.csv", "rejoin_at_end_success", "rejoin"), on=KEY)
    new = new.merge(load(fix / "changed_atT_fixeddpll_summary.csv", "onesided_success", "one_fixed"), on=KEY)
    new = new.merge(load(fix / "changed_atT_fixeddpll_summary.csv", "rejoin_at_end_success", "rejoin_fixed"), on=KEY)
    new = new.merge(load(fix / "changed_filter.csv", "filtered", "filtered_poly"), on=KEY)
    out = d.set_index(KEY)
    new = new.set_index(KEY)
    missing = new.index.difference(out.index)
    if len(missing):
        raise SystemExit(f"tv-fix rows not in the base table: {list(missing)[:3]}")
    for column in new.columns:
        out.loc[new.index, column] = new[column]
    out.loc[new.index, "filtered_box"] = False  # interval-only filter not rerun (column dropped)
    out["tv_changed"] = out.index.isin(new.index)
    return out.reset_index()


def main():
    d = pd.concat([dataset_frame(c, f) for c, f in DATASETS.items()], ignore_index=True)
    d["rule"] = d.group.map(GROUP_NAME)
    variants = {"original_tv": d}
    if (RESULTS / "tv_fix" / "changed_filter.csv").exists():
        fixed = with_tv_fix(d)
        for column in ("one", "rejoin", "one_fixed", "rejoin_fixed", "filtered_poly"):
            fixed[column] = fixed[column].astype(bool)
        variants["tv_fix"] = fixed
        excl_path = RESULTS / "tv_exclusions.csv"
        if excl_path.exists():
            excl = pd.read_csv(excl_path)[["cohort"] + KEY].drop_duplicates().assign(excluded=True)
            m = fixed.merge(excl, on=["cohort"] + KEY, how="left")
            m["excluded"] = m.excluded.eq(True)
            variants["tv_fix_excluded"] = m[m.excluded].drop(columns="excluded")
            variants["tv_fix_kept"] = m[~m.excluded].drop(columns="excluded")
    pd.set_option("display.width", 250, "display.max_columns", None)
    for name, part in variants.items():
        for by in ("cohort", "rule"):
            t = table(part, by)
            if name != "original_tv":
                t = t.drop(columns=[c for c in t.columns if "_box" in c])
            print(f"== {name} by {by}")
            print(t.to_string(index=False))
            t.to_csv(RESULTS / f"headline_{name}_by_{by}.csv", index=False)


if __name__ == "__main__":
    main()
