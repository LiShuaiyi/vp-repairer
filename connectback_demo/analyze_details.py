#!/usr/bin/env python3
"""Detail tables of the method doc (9.0 quality/timing, 9.1-9.6) for the current
configuration, from ``results/current/`` (``build_current_results.py`` and the
filter reruns ``filter_<cohort>.csv``).

Run: python connectback_demo/analyze_details.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
CUR = RESULTS / "current"
KEY = ["group", "scenario_id", "ego_id"]
COHORTS = ("original", "prescan", "prescan_rg1")
RULE = {"rg1": "RG1", "rg1_rg3": "RG1+RG3", "rg2": "RG2", "rg3": "RG3"}


def flag(series):
    return series.astype(str).str.strip().str.lower() == "true"


def load():
    excl = pd.read_csv(RESULTS / "tv_exclusions.csv").set_index(KEY).index
    cases, attempts = [], []
    for cohort in COHORTS:
        s = pd.read_csv(CUR / f"summary_{cohort}.csv")
        f = pd.read_csv(CUR / f"filter_{cohort}.csv").drop_duplicates(KEY)
        f = f[~f.set_index(KEY).index.isin(excl)]
        s = s.merge(f[KEY + ["filtered", "level", "pruned", "setup_time", "filter_time", "polytope_time",
                             "polytope_runs", "error"]].rename(columns={"error": "filter_error"}), on=KEY, how="left")
        if s.filtered.isna().any():
            raise SystemExit(f"{cohort}: filter result missing for {int(s.filtered.isna().sum())} cases")
        cases.append(s)
        attempts.append(pd.read_csv(CUR / f"attempts_{cohort}.csv"))
    d = pd.concat(cases, ignore_index=True)
    for c in ("rejoin_at_end_success", "filtered"):
        d[c] = flag(d[c])
    d["onesided"] = flag(d.onesided_success)
    d["rule"] = d.group.map(RULE)
    a = pd.concat(attempts, ignore_index=True).drop_duplicates(KEY + ["mode"])  # screening files repeat rows
    a["ok"] = flag(a.success)
    return d, a


def pct(n, m):
    return f"{n}（{100 * n / m:.0f}%）" if m else str(n)


def ms(x):
    return f"{1000 * x:.1f}"


def counts_table(d, extra=None):
    rows = []
    for rule, g in list(d.groupby("rule")) + [("合计", d)]:
        ok, fail = g.rejoin_at_end_success, ~g.rejoin_at_end_success
        row = {"规则": rule, "用例": len(g), "单向": int(g.onesided.sum()), "接回": pct(int(ok.sum()), len(g)),
               "只有接回成功": int((ok & ~g.onesided).sum()), "两者都失败": int((fail & ~g.onesided).sum()),
               "接不回": int(fail.sum()), "被过滤": pct(int((g.filtered & fail).sum()), int(fail.sum())),
               "误过滤": int((g.filtered & ok).sum()), "未判定": int((~g.filtered & fail).sum())}
        if extra:
            row.update(extra(g))
        rows.append(row)
    return pd.DataFrame(rows)


def reasons(d):
    f = d[d.filtered]
    t = f.groupby(["rule", "level", "pruned"]).size().rename("用例").reset_index()
    return t.sort_values(["rule", "用例"], ascending=[True, False])


def undetermined(d):
    u = d[~d.filtered & ~d.rejoin_at_end_success]
    return u[["rule", "scenario_id", "ego_id", "pruned", "onesided"]].sort_values(["rule", "scenario_id"])


def timing(d, a):
    at = a[a["mode"] == "rejoin_at_end"].merge(d[KEY + ["rule", "rejoin_at_end_success"]], on=KEY)
    rows = []
    for rule, g in list(d.groupby("rule")) + [("全部", d)]:
        att = at[at.rule == rule] if rule != "全部" else at
        poly = g.polytope_time.fillna(0.0)
        rows.append({"规则": rule, "过滤器中位": ms(g.filter_time.median()), "P90": ms(g.filter_time.quantile(.9)),
                     "最大": ms(g.filter_time.max()), "其中多面体中位": ms(poly.median()),
                     "多面体P90": ms(poly.quantile(.9)), "运行多面体的用例": int((g.polytope_runs.fillna(0) > 0).sum()),
                     "初始化中位": ms(g.setup_time.median()), "初始化P90": ms(g.setup_time.quantile(.9)),
                     "修复核心成功": ms(att[att.ok].core_time.median()),
                     "修复核心失败": ms(att[~att.ok].core_time.median()) if (~att.ok).any() else "-",
                     "尝试总耗时（成功）": f"{att[att.ok].wall_time.median():.2f} s",
                     "尝试总耗时（全部）": f"{att.wall_time.median():.2f} s"})
    return pd.DataFrame(rows)


def quality(d, a):
    """Paired comparison of rejoin at T and one-sided repair (both successful)."""
    r = a[(a["mode"] == "rejoin_at_end") & a.ok].drop_duplicates(KEY)
    o = a[(a["mode"] == "onesided") & a.ok].drop_duplicates(KEY)
    p = r.merge(o, on=KEY + ["cohort"], suffixes=("_r", "_o")).merge(d[KEY + ["rule"]], on=KEY)
    rows = []
    for rule, g in list(p.groupby("rule")) + [("全部", p)]:
        rows.append({"规则": rule, "配对": len(g),
                     "累计偏差 接回/单向": f"{g.sum_position_dev_r.median():.1f} / {g.sum_position_dev_o.median():.1f}",
                     "接回更小": f"{100 * np.mean(g.sum_position_dev_r < g.sum_position_dev_o):.0f}%",
                     "峰值|a| 接回/单向": f"{g.max_abs_acceleration_r.median():.2f} / {g.max_abs_acceleration_o.median():.2f}",
                     "峰值|a|最大 接回/单向": f"{g.max_abs_acceleration_r.max():.2f} / {g.max_abs_acceleration_o.max():.2f}",
                     "单向终点偏差中位": f"{g.terminal_position_dev_o.median():.1f}",
                     "接回最后改动步中位": f"{g.last_changed_index_r.median():.0f}"})
    return pd.DataFrame(rows), p


def iterations(d, a):
    at = a[a["mode"] == "rejoin_at_end"].merge(d[KEY + ["rule"]], on=KEY)
    t = at.groupby(["rule", "ok", "iterations"]).size().rename("n").reset_index()
    return t


def main():
    pd.set_option("display.width", 250, "display.max_columns", None, "display.max_rows", None,
                  "display.max_colwidth", 120)
    d, a = load()
    orig = d[d.cohort == "original"]
    ext = d[d.cohort != "original"]

    print("== 9.1 original dataset")
    print(counts_table(orig, lambda g: {"原bridge": int(flag(g.bridge_success).sum()),
                                        "逐点扫描": int(flag(g.pointwise_success).sum())}).to_string(index=False))
    q, p = quality(orig, a)
    print("== 9.2 original: successes", int(orig.rejoin_at_end_success.sum()))
    r = a[(a["mode"] == "rejoin_at_end") & a.ok & (a.cohort == "original")]
    print(f"sum dev median {r.sum_position_dev.median():.1f}, peak |a| median {r.max_abs_acceleration.median():.2f}, "
          f"max {r.max_abs_acceleration.max():.2f}, last changed median {r.last_changed_index.median():.0f}")
    print(q.to_string(index=False))
    it = iterations(orig, a[a.cohort == "original"])
    print(it.to_string(index=False))
    print("== 9.3 original filtered reasons")
    print(reasons(orig).to_string(index=False))
    print("== 9.4 original undetermined")
    print(undetermined(orig).to_string(index=False))
    print("== 9.5 original timing")
    print(timing(orig, a[a.cohort == "original"]).to_string(index=False))

    at = a[(a["mode"] == "rejoin_at_end") & (a.cohort == "original")]
    for name, x in (("setup", orig.setup_time), ("filter", orig.filter_time), ("core", at.core_time),
                    ("wall", at.wall_time)):
        print(f"original {name}: median {x.median():.3f} p90 {x.quantile(.9):.3f} max {x.max():.3f}")
    print("== 9.6.1 extended")
    print(counts_table(ext).to_string(index=False))
    print("== merged")
    print(counts_table(d).to_string(index=False))
    q, p = quality(ext, a[a.cohort != "original"])
    print("== 9.6.2 extended paired")
    print(q.to_string(index=False))
    r = a[(a["mode"] == "rejoin_at_end") & a.ok & (a.cohort != "original")].merge(ext[KEY + ["rule"]], on=KEY)
    o = a[(a["mode"] == "onesided") & a.ok & (a.cohort != "original")].merge(ext[KEY + ["rule"]], on=KEY)
    print("unpaired RG1: rejoin", round(r[r.rule == "RG1"].sum_position_dev.median(), 1),
          "onesided", round(o[o.rule == "RG1"].sum_position_dev.median(), 1))
    print("onesided terminal dev median RG1", round(o[o.rule == "RG1"].terminal_position_dev.median(), 1),
          "others", round(o[o.rule != "RG1"].terminal_position_dev.median(), 1))
    print("peak |a| max rejoin RG1", round(r[r.rule == "RG1"].max_abs_acceleration.max(), 2),
          "others", round(r[r.rule != "RG1"].max_abs_acceleration.max(), 2),
          "onesided RG1", round(o[o.rule == "RG1"].max_abs_acceleration.max(), 2),
          "others", round(o[o.rule != "RG1"].max_abs_acceleration.max(), 2))
    print("rejoin last changed median", r.last_changed_index.median())
    print(iterations(ext, a[a.cohort != "original"]).query("ok").to_string(index=False))
    print("== 9.6.3 extended filtered reasons")
    print(reasons(ext).to_string(index=False))
    print("== 9.6.4 extended undetermined")
    u = undetermined(ext)
    print(u.groupby(["rule", "pruned"]).size().rename("n").reset_index().to_string(index=False))
    print("onesided also fails:", u.groupby("rule").apply(lambda g: int((~g.onesided).sum()), include_groups=False).to_dict())
    g = ext[ext.pruned.fillna("").str.contains("g:error")]
    print("g:error cases", len(g), "rejoin ok", int(g.rejoin_at_end_success.sum()),
          "filtered", int(g.filtered.sum()), "undetermined", int((~g.filtered & ~g.rejoin_at_end_success).sum()))
    print("== 9.6.5 extended timing")
    print(timing(ext, a[a.cohort != "original"]).to_string(index=False))

    print("== 9.0 quality and timing per dataset")
    for name, part in (("original", orig), ("prescan_rg1", d[d.cohort == "prescan_rg1"]),
                       ("prescan", d[d.cohort == "prescan"])):
        q, p = quality(part, a[a.cohort == part.cohort.iloc[0]])
        rj = a[(a["mode"] == "rejoin_at_end") & a.ok & (a.cohort == part.cohort.iloc[0])]
        at = a[(a["mode"] == "rejoin_at_end") & (a.cohort == part.cohort.iloc[0])]
        print(name, "rejoin sum dev", round(rj.sum_position_dev.median(), 1), "| paired:",
              q.iloc[-1].to_dict(), "| filter median ms", ms(part.filter_time.median()),
              "| attempt wall all", round(at.wall_time.median(), 2), "success", round(rj.wall_time.median(), 2))


if __name__ == "__main__":
    main()
