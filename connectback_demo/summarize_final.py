#!/usr/bin/env python3
"""Main tables (9.0) for the current method, from ``results/final/``.

Cases as in the main tables: RG without ``tv_exclusions.csv``, IN without the
exclusions of 9.8 / 9.9.  The filter verdict is the embedded one (``ef_*``).

Prints, per data set and per rule: cases, one-sided success, rejoin at T,
not rejoined, of which filtered, wrong filter verdicts (filtered but
rejoined), undetermined; then repair quality (medians): rejoin deviation,
paired one-sided deviation, share of paired cases where the rejoin deviates
less, paired peak |a|, filter time and the time of one rejoin attempt
(including the monitor check).

Run: cd connectback_demo && python summarize_final.py
"""

from pathlib import Path

import pandas as pd

from build_in_exclusions import KEY, flag
from compare_final import excluded

R = Path(__file__).resolve().parent / "results"
F = R / "final"
RG = {"original": "原数据集", "prescan": "扩展 RG2/RG3/RG1+RG3", "prescan_rg1": "扩展 RG1"}
IN = {"in": "IN 筛选", "in_tail": "IN 补充", "paper_main": "论文 IN 主数据集", "paper_hand_draft": "论文 IN3 hand_draft"}


def load(cohort):
    s = pd.read_csv(F / f"{cohort}_atT_summary.csv")
    s = s[s.error.isna()].drop_duplicates(KEY)
    a = pd.read_csv(F / f"{cohort}_atT_attempts.csv").drop_duplicates(KEY + ["mode"])
    r = a[a["mode"] == "rejoin_at_end"].set_index(KEY)
    o = a[a["mode"] == "onesided"].set_index(KEY)
    d = s.set_index(KEY)[["rule", "onesided_success", "rejoin_at_end_success"]].copy()
    for col in ("sum_position_dev", "max_abs_acceleration", "wall_time", "ef_time", "ef_filtered", "ef_error",
                "ef_level", "cex_resolves"):
        d[f"r_{col}"] = r[col]
    for col in ("sum_position_dev", "max_abs_acceleration"):
        d[f"o_{col}"] = o[col]
    d = d.reset_index()
    ex = excluded(cohort).assign(x=1)
    d = d.merge(ex, on=KEY, how="left")
    d = d[d.x.isna()].drop(columns="x")
    d["one"], d["rejoin"], d["filtered"] = (flag(d.onesided_success), flag(d.rejoin_at_end_success),
                                            flag(d.r_ef_filtered))
    d["cohort"] = cohort
    return d


def counts(d):
    fail = ~d.rejoin
    n = len(d)
    filt = int((d.filtered & fail).sum())
    return {"用例": n, "单向修复": int(d.one.sum()),
            "T 处接回": f"{int(d.rejoin.sum())}（{100 * d.rejoin.mean():.0f}%）",
            "接不回": int(fail.sum()),
            "其中被过滤": f"{filt}（{100 * filt / max(1, int(fail.sum())):.0f}%）" if fail.sum() else "–",
            "误过滤": int((d.filtered & d.rejoin).sum()),
            "未判定": int((~d.filtered & fail & d.r_ef_error.fillna("").eq("")).sum())}


def quality(d):
    ok = d[d.rejoin]
    both = d[d.rejoin & d.one]
    return {"接回解累计位置偏差": f"{ok.r_sum_position_dev.median():.1f} m",
            "单向修复累计位置偏差（配对）": f"{both.o_sum_position_dev.median():.1f} m",
            "接回偏差更小的比例（配对）": f"{100 * (both.r_sum_position_dev < both.o_sum_position_dev).mean():.0f}%",
            "峰值 |a|：接回（单向，配对）": f"{both.r_max_abs_acceleration.median():.2f}"
                                           f"（{both.o_max_abs_acceleration.median():.2f}）",
            "过滤器耗时（嵌入，全部用例）": f"{1000 * d.r_ef_time.median():.0f} ms",
            "接回一次尝试总耗时（含 monitor，成功用例）": f"{ok.r_wall_time.median():.2f} s",
            "用到反例重解的成功用例": int((ok.r_cex_resolves.fillna(0) > 0).sum())}


def table(rows, index):
    t = pd.DataFrame(rows, index=index)
    return t.to_markdown() if hasattr(t, "to_markdown") else t.to_string()


def main():
    pd.set_option("display.width", 250)
    data = {c: load(c) for c in list(RG) + list(IN) if (F / f"{c}_atT_summary.csv").exists()}
    rg = pd.concat([data[c] for c in RG if c in data], ignore_index=True)
    print("RG by data set")
    print(pd.DataFrame([counts(data[c]) for c in RG] + [counts(rg)], index=list(RG.values()) + ["合计"]).to_string())
    print("\nRG by rule")
    names = {"R_G1": "RG1", "R_G1_R_G3": "RG1+RG3", "R_G2": "RG2", "R_G3": "RG3"}
    rg["rule_name"] = rg.rule.map(lambda r: names.get(str(r).replace(" ", ""), r))
    groups = list(rg.groupby("rule_name"))
    print(pd.DataFrame([counts(g) for _, g in groups] + [counts(rg)],
                       index=[n for n, _ in groups] + ["合计"]).to_string())
    print("\nRG quality (medians)")
    print(pd.DataFrame({RG[c]: quality(data[c]) for c in RG}).to_string())
    print("\nIN by data set and rule")
    for c in IN:
        if c not in data:
            continue
        d = data[c]
        gs = list(d.groupby("group"))
        print(IN[c])
        print(pd.DataFrame([counts(g) for _, g in gs] + [counts(d)], index=[n for n, _ in gs] + ["合计"]).to_string())
    inn = pd.concat([data[c] for c in IN if c in data], ignore_index=True)
    ok = inn[inn.rejoin]
    print("\nIN rejoined:", len(ok), "deviation median", round(ok.r_sum_position_dev.median(), 2),
          "cex re-solves", int((ok.r_cex_resolves.fillna(0) > 0).sum()))


if __name__ == "__main__":
    main()
