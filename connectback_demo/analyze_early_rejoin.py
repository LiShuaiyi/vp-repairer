#!/usr/bin/env python3
"""Early rejoin (``--early-rejoin``) against the rejoin at T of the same method.

Early: ``results/early_rejoin/<cohort>_attempts.csv``; at T: ``results/early_rejoin/baseline_T_<cohort>_attempts.csv``
(same options without ``--early-rejoin``, run at the same time on another E-core), or else
``results/final/<cohort>_atT_attempts.csv`` (3 processes, times only indicative).  Per rule: success, how far the rejoin moves
forward, the modified window, the deviation and the peak acceleration, and the
extra time of the early rejoin (LP solves; the monitor checks are reported apart).

Run: cd connectback_demo && python analyze_early_rejoin.py [cohort ...]   (default: original)
"""

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
R = HERE / "results"
KEY = ["group", "scenario_id", "ego_id"]


def load(path):
    a = pd.read_csv(path)
    a = a[a["mode"] == "rejoin_at_end"].drop_duplicates(KEY).copy()
    a["success"] = a.success.astype(str).str.lower() == "true"
    return a


def main():
    pd.set_option("display.width", 220)
    for cohort in sys.argv[1:] or ["original"]:
        e = load(R / "early_rejoin" / f"{cohort}_attempts.csv")
        base = R / "early_rejoin" / f"baseline_T_{cohort}_attempts.csv"  # same machine, serial
        t = load(base if base.exists() else R / "final" / f"{cohort}_atT_attempts.csv")
        print(f"baseline at T: {base if base.exists() else 'results/final (3 processes, times indicative)'}")
        m = t.merge(e, on=KEY, suffixes=("_T", "_E"))
        print(f"== {cohort}: {len(m)} cases; success at T {int(m.success_T.sum())}, with early {int(m.success_E.sum())}, "
              f"differ {int((m.success_T != m.success_E).sum())}")
        ok = m[m.success_T & m.success_E].copy()
        horizon = ok.horizon_E if "horizon_E" in ok else 59
        ok["c"] = pd.to_numeric(ok.early_c, errors="coerce")
        for s in ("T", "E"):
            ok[f"window_{s}"] = (pd.to_numeric(ok[f"last_changed_index_{s}"], errors="coerce")
                                 - pd.to_numeric(ok[f"first_changed_index_{s}"], errors="coerce") + 1)
        print("  early_result:", ok.early_result.value_counts().to_dict())
        rows = []
        for rule, g in list(ok.groupby("group")) + [("all", ok)]:
            rows.append({
                "rule": rule, "n": len(g),
                "earlier": int((g.early_result == "earlier").sum()),
                "c median": g.c.median(), "c/T median": round((g.c / 59).median(), 2),
                "kept after c [s] median": round(((59 - g.c) * 0.2).median(), 1),
                "window T": g.window_T.median(), "window E": g.window_E.median(),
                "dev T [m]": round(g.sum_position_dev_T.median(), 1),
                "dev E [m]": round(g.sum_position_dev_E.median(), 1),
                "max|a| T": round(g.max_abs_acceleration_T.median(), 2),
                "max|a| E": round(g.max_abs_acceleration_E.median(), 2),
                "early LP ms": round(1000 * g.early_lp_time.median(), 1),
                "early LP ms P90": round(1000 * g.early_lp_time.quantile(0.9), 1),
                "LP solves": g.early_lp_solves.median(),
                "monitor calls": round(g.early_monitor_calls.mean(), 2),
                "core T ms": round(1000 * g.core_time_T.median(), 0),
                "core E ms": round(1000 * g.core_time_E.median(), 0),
            })
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
