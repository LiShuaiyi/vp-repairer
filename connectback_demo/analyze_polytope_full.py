#!/usr/bin/env python3
"""Full validation of the (default, C++) polytope filter.

Input: ``results/polytope/full/<cohort>.csv`` from
``run_rejoin_filter.py --validate-lp --validate-polytope-all``.

Per cohort:
* literal checks: polytope verdict (every box-feasible literal, no gating)
  against the exact LP with the same constraints -> unsound (empty, LP
  feasible), inexact (non-empty, LP infeasible), unknown;
* polytope time per literal;
* filtered cases, and whether any case that rejoins at T (fixed-DPLL bench)
  is filtered (would be a soundness violation of the filter);
* change against the interval-only filter of the earlier runs.
"""

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
OLD_FILTER = {"original": "rg_exact60_comfort_filter.csv", "prescan": "prescan_comfort_filter.csv",
              "prescan_rg1": "prescan_rg1_comfort_filter.csv", "in": "in_comfort_filter.csv"}
KEY = ["group", "scenario_id", "ego_id"]


def true(s):
    return s.astype(str).str.strip().str.lower() == "true"


def main():
    bench = pd.read_csv(RESULTS / "theory" / "bench.csv")
    rows = []
    for cohort in ("original", "prescan", "prescan_rg1", "in"):
        path = RESULTS / "polytope" / "full" / f"{cohort}.csv"
        if not path.exists():
            print(f"{cohort}: missing")
            continue
        d = pd.read_csv(path)
        errors = d[d.error.fillna("") != ""]
        verdicts, times = Counter(), []
        for s in d.get("poly_check", pd.Series(dtype=str)).fillna(""):
            for item in filter(None, str(s).split(";")):
                parts = dict(p.split("=", 1) for p in item.split(":")[1:])
                verdicts[(parts["poly"], parts["lp"])] += 1
                times.append(float(parts["ms"]))
        times = np.asarray(times) if times else np.zeros(1)
        ok = bench[(bench.cohort == cohort) & true(bench.base_ok)][KEY]
        ok_filtered = ok.merge(d[KEY + ["filtered"]], on=KEY)
        ok_filtered = int(true(ok_filtered.filtered).sum())
        old = pd.read_csv(RESULTS / OLD_FILTER[cohort])
        m = d.merge(old[KEY + ["filtered"]], on=KEY, suffixes=("", "_old"))
        rows.append({
            "cohort": cohort, "cases": len(d), "errors": len(errors),
            "filtered_old": int(true(m.filtered_old).sum()), "filtered_new": int(true(m.filtered).sum()),
            "newly_filtered": int((true(m.filtered) & ~true(m.filtered_old)).sum()),
            "no_longer_filtered": int((~true(m.filtered) & true(m.filtered_old)).sum()),
            "literal_checks": int(sum(verdicts.values())),
            "unsound": verdicts[("empty", "0")],
            "inexact": verdicts[("nonempty", "2")],
            "unknown": sum(v for (p, _), v in verdicts.items() if p == "unknown"),
            "empty_and_lp_infeasible": verdicts[("empty", "2")],
            "poly_ms_median": float(np.median(times)), "poly_ms_p90": float(np.quantile(times, 0.9)),
            "poly_ms_max": float(times.max()),
            "rejoin_ok_cases": len(ok), "rejoin_ok_filtered": ok_filtered,
            "filter_ms_median": float(1000 * d.filter_time.median()),
        })
        other = {k: v for k, v in verdicts.items() if k not in {("empty", "0"), ("nonempty", "2"), ("empty", "2"),
                                                               ("nonempty", "0")} and k[0] != "unknown"}
        if other:
            print(cohort, "other verdict/LP combinations:", other)
        if len(errors):
            print(cohort, "errors:", errors[KEY + ["error"]].head().to_string(index=False))
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 250, "display.max_columns", None)
    print(table.round(2).to_string(index=False))
    table.to_csv(RESULTS / "polytope" / "full" / "summary.csv", index=False)


if __name__ == "__main__":
    main()
