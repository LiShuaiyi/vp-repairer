#!/usr/bin/env python3
"""Embedded pre-filter (``embedded_filter.py``) vs the stand-alone filter + repair.

Serial timing (``results/embedded_filter/serial/``; one process on one E-core,
process CPU time; the random sample of ``analyze_filter_timing.py``):

* stand-alone: filter (``setup_cpu + filter_cpu``) and, if not filtered, the
  rejoin repair attempt (``<cohort>_plain``);
* embedded: the rejoin repair attempt with the filter inside (``<cohort>_emb``);
* embedded without rejecting known-infeasible models (``<cohort>_embnoskip``).

Verdicts (``results/embedded_filter/verify/``, parallel; the 191 unfiltered cases
with more than one iteration or a failed repair, the only ones the model
rejection can change): the embedded repair vs
the stand-alone runs of ``results/unified_k/`` (rejoin success, iterations,
deviation) and the current filter verdicts (``filter_variants/no2b``, variant C).

Run: cd connectback_demo && python analyze_embedded.py
"""

from pathlib import Path

import pandas as pd

from analyze_filter_timing import random_keys, LABEL
from build_in_exclusions import KEY, flag

R = Path(__file__).resolve().parent / "results"
E = R / "embedded_filter"
COHORTS = ("original", "prescan", "prescan_rg1", "in", "in_tail", "paper_main", "paper_hand_draft")


def rejoin_rows(path):
    a = pd.read_csv(path)
    return a[a["mode"] == "rejoin_at_end"].drop_duplicates(KEY)


def serial():
    frames = []
    for c in COHORTS:
        s = E / "serial"
        if not (s / f"{c}_embnoskip_attempts.csv").exists():
            continue
        f = pd.read_csv(s / f"{c}_filter.csv").drop_duplicates(KEY)
        f = f[f.error.isna() | (f.error.astype(str) == "")]
        f["filtered"] = flag(f.filtered)
        f["filter_total"] = f.setup_cpu + f.filter_cpu
        p = rejoin_rows(s / f"{c}_plain_attempts.csv")[KEY + ["success", "iterations", "cpu_time", "rt_compliance_check"]]
        e = rejoin_rows(s / f"{c}_emb_attempts.csv")[KEY + ["success", "iterations", "cpu_time", "ef_cpu", "ef_skips", "ef_filtered", "rt_compliance_check"]]
        n = rejoin_rows(s / f"{c}_embnoskip_attempts.csv")[KEY + ["success", "cpu_time"]]
        m = (f[KEY + ["filtered", "filter_total", "setup_cpu", "filter_cpu"]]
             .merge(p.add_prefix("p_").rename(columns={f"p_{k}": k for k in KEY}), on=KEY)
             .merge(e.add_prefix("e_").rename(columns={f"e_{k}": k for k in KEY}), on=KEY)
             .merge(n.add_prefix("n_").rename(columns={f"n_{k}": k for k in KEY}), on=KEY)
             .merge(random_keys(c), on=KEY, how="inner"))
        m["rule"] = m.group.map(LABEL) + ("（hand_draft）" if c == "paper_hand_draft" else "")
        frames.append(m)
    if not frames:
        return
    m = pd.concat(frames)
    for col in ("p_success", "e_success", "n_success", "e_ef_filtered"):
        m[col] = flag(m[col])
    m["standalone"] = m.filter_total + m.p_cpu_time.where(~m.filtered, 0.0)
    m["embedded"] = m.e_cpu_time
    m["embedded_noskip"] = m.n_cpu_time
    m["outcome"] = m.filtered.map({True: "被过滤"}).fillna(m.p_success.map({True: "接回成功", False: "修复失败"}))
    print("consistency: success plain/emb/noskip differ:",
          int(((m.p_success != m.e_success) & ~m.filtered).sum()), int((m.e_success != m.n_success).sum()),
          " filter verdict differ:", int((m.filtered != m.e_ef_filtered).sum()))

    def table(by):
        rows = []
        for key, g in list(m.groupby(by, sort=False)) + [("合计", m)]:
            rows.append({by: key, "n": len(g),
                         "独立：过滤器+修复 ms": round(1000 * g.standalone.median(), 1),
                         "嵌入 ms": round(1000 * g.embedded.median(), 1),
                         "嵌入不排除 ms": round(1000 * g.embedded_noskip.median(), 1),
                         "比值(中位)": round((g.embedded / g.standalone).median(), 2),
                         "节省 ms(中位)": round(1000 * (g.standalone - g.embedded).median(), 1),
                         "初始化 ms": round(1000 * g.setup_cpu.median(), 1),
                         "过滤判定 ms": round(1000 * g.filter_cpu.median(), 1),
                         "monitor ms": round(1000 * g.p_rt_compliance_check.median(), 1),
                         "排除次数": int(g.e_ef_skips.sum())})
        print(pd.DataFrame(rows).to_string(index=False))

    print("\nserial CPU time by rule (median)")
    table("rule")
    print("\nby outcome")
    table("outcome")


def full():
    rows, diffs = [], []
    for c in COHORTS:
        f = E / "verify" / f"{c}_atT_attempts.csv"
        if not f.exists():
            continue
        e = rejoin_rows(f)
        # Cases rerun after the fix for filter errors (embedded_filter.py: a failing filter is undecided).
        fix = E / "verify" / "rerun_ef_error" / f"{c}_atT_attempts.csv"
        if fix.exists():
            x = rejoin_rows(fix)
            e = pd.concat([e.merge(x[KEY], on=KEY, how="left", indicator=True).query("_merge == 'left_only'")
                           .drop(columns="_merge"), x], ignore_index=True)
        o = rejoin_rows(R / "unified_k" / f"{c}_atT_attempts.csv")
        for d in (e, o):  # deviation columns are only written when some repair succeeded
            if "sum_position_dev" not in d:
                d["sum_position_dev"] = float("nan")
        # Current filter verdicts (three levels): variant C of the no-2b run.
        flt = pd.read_csv(R / "filter_variants" / "no2b" / f"{c}.csv").drop_duplicates(KEY)
        m = e.merge(o, on=KEY, suffixes=("", "_o")).merge(
            flt[KEY + ["c_filtered"]].rename(columns={"c_filtered": "filtered"}), on=KEY, how="left")
        m["s"], m["so"], m["fo"], m["fe"] = flag(m.success), flag(m.success_o), flag(m.filtered), flag(m.ef_filtered)
        dev = (m.sum_position_dev.fillna(-1) - m.sum_position_dev_o.fillna(-1)).abs() > 1e-6
        d = m[(m.s != m.so) | (m.fe != m.fo) | dev | (m.iterations != m.iterations_o)]
        diffs.append(d.assign(cohort=c))
        rows.append({"cohort": c, "cases": len(m), "rejoin (stand-alone)": int(m.so.sum()), "rejoin (embedded)": int(m.s.sum()),
                     "success diff": int((m.s != m.so).sum()), "filter diff": int((m.fe != m.fo).sum()),
                     "deviation diff": int(dev.sum()), "filtered & success": int((m.fe & m.so).sum()),
                     "iterations (stand-alone/embedded, unfiltered fails)":
                         f"{m[~m.fe & ~m.s].iterations_o.sum()}/{m[~m.fe & ~m.s].iterations.sum()}",
                     "skips": int(m.ef_skips.fillna(0).sum())})
    if rows:
        print("\nverification run (parallel; unfiltered cases with >1 iteration or failure) vs stand-alone results")
        print(pd.DataFrame(rows).to_string(index=False))
        d = pd.concat(diffs)
        if len(d):
            print(d[["cohort"] + KEY + ["s", "so", "fe", "fo", "iterations", "iterations_o", "error"]].to_string(index=False))


def learn():
    """Learned clauses (``--embedded-learn``): serial timing vs the embedded
    version, and all unfiltered cases vs the stand-alone results."""
    L = E / "learn"
    frames = []
    for c in COHORTS:
        f = L / "serial" / f"{c}_learn_attempts.csv"
        if not f.exists():
            continue
        s = E / "serial"
        x = rejoin_rows(f)[KEY + ["success", "iterations", "cpu_time", "ef_filtered", "ef_skips", "ef_learned"]]
        e = rejoin_rows(s / f"{c}_emb_attempts.csv")[KEY + ["success", "iterations", "cpu_time"]]
        p = rejoin_rows(s / f"{c}_plain_attempts.csv")[KEY + ["iterations", "rt_lp", "rt_compliance_check"]]
        m = (x.merge(e, on=KEY, suffixes=("", "_e")).merge(p.add_suffix("_p").rename(columns={f"{k}_p": k for k in KEY}), on=KEY)
             .merge(random_keys(c), on=KEY, how="inner"))
        frames.append(m)
    if frames:
        m = pd.concat(frames)
        for col in ("success", "success_e", "ef_filtered"):
            m[col] = flag(m[col])
        m = m[~m.ef_filtered]
        m["outcome"] = m.success.map({True: "接回成功", False: "修复失败"})
        print("\nlearned clauses, serial sample (unfiltered cases): success differs from embedded:",
              int((m.success != m.success_e).sum()))
        rows = []
        for key, g in list(m.groupby("outcome")) + [("合计", m)]:
            rows.append({"outcome": key, "n": len(g), "迭代(嵌入)": int(g.iterations_e.sum()), "迭代(子句)": int(g.iterations.sum()),
                         "嵌入 ms": round(1000 * g.cpu_time_e.median(), 1), "子句 ms": round(1000 * g.cpu_time.median(), 1),
                         "节省 ms(逐例中位)": round(1000 * (g.cpu_time_e - g.cpu_time).median(), 1),
                         "总计 s 嵌入/子句": f"{g.cpu_time_e.sum():.1f}/{g.cpu_time.sum():.1f}",
                         "跳过": int(g.ef_skips.sum()), "子句数(中位)": g.ef_learned.median()})
        print(pd.DataFrame(rows).to_string(index=False))
    rows, diffs = [], []
    for c in COHORTS:
        f = L / "verify" / f"{c}_atT_attempts.csv"
        if not f.exists():
            continue
        e = rejoin_rows(f)
        o = rejoin_rows(R / "unified_k" / f"{c}_atT_attempts.csv")
        for d in (e, o):
            if "sum_position_dev" not in d:
                d["sum_position_dev"] = float("nan")
        m = e.merge(o, on=KEY, suffixes=("", "_o"))
        m["s"], m["so"], m["fe"] = flag(m.success), flag(m.success_o), flag(m.ef_filtered)
        dev = (m.sum_position_dev.fillna(-1) - m.sum_position_dev_o.fillna(-1)).abs() > 1e-6
        d = m[(m.s != m.so) | m.fe | dev]
        diffs.append(d.assign(cohort=c))
        rows.append({"cohort": c, "cases": len(m), "rejoin (stand-alone)": int(m.so.sum()), "rejoin (learn)": int(m.s.sum()),
                     "success diff": int((m.s != m.so).sum()), "filtered": int(m.fe.sum()), "deviation diff": int(dev.sum()),
                     "iterations stand-alone/learn": f"{m.iterations_o.sum()}/{m.iterations.sum()}",
                     "iterations (fails)": f"{m[~m.s].iterations_o.sum()}/{m[~m.s].iterations.sum()}",
                     "skips": int(m.ef_skips.fillna(0).sum()), "error": int((m.ef_error.fillna("").astype(str) != "").sum())})
    if rows:
        print("\nlearned clauses, all unfiltered cases (parallel) vs stand-alone results")
        print(pd.DataFrame(rows).to_string(index=False))
        d = pd.concat(diffs)
        if len(d):
            print(d[["cohort"] + KEY + ["s", "so", "fe", "iterations", "iterations_o", "sum_position_dev", "sum_position_dev_o", "error"]].to_string(index=False))


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    serial()
    full()
    learn()
