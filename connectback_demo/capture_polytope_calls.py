#!/usr/bin/env python3
"""Record the inputs of every level-3 polytope call (offline experiment, 9.20).

Runs the filter alone (``run_rejoin_filter.filter_case``, in this process) on
the RG cases of the layered sample (``results/layers/``) that reach the
polytope (classes L3, U_ok, U_fail) and pickles, per call, the polytope inputs
(initial state, terminal, horizon, step, jerk limits, interval boxes, coupled
rows), its verdict and time.  ``test_polytope_alternatives.py`` then checks
cheaper ways to reach the same verdicts.

Run: cd connectback_demo && python capture_polytope_calls.py [out.pkl]
"""

import os
import pickle
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "examples")]

import batch_test_vp_repairer_all_rules_updated as batch  # noqa: E402

for env, val in ((batch.VP_BRIDGE_MODE_ENV, "1"), (batch.VP_SAT_SOLVER_MODE_ENV, "domain_dpll"),
                 (batch.VP_BRIDGE_FIX_TERMINAL_ACCELERATION_ENV, "0"),
                 (batch.VP_BRIDGE_TERMINAL_POSITION_TOLERANCE_ENV, "0"),
                 (batch.VP_BRIDGE_TERMINAL_VELOCITY_TOLERANCE_ENV, "0"),
                 (batch.VP_HIGHD_APPEND_STEPS_ENV, "40"), (batch.VP_HIGHD_ALLOW_PARTIAL_ENV, "1"),
                 (batch.VP_HIGHD_BACKFILL_PREFIX_ENV, "1"), (batch.VP_HIGHD_TARGET_FINAL_STEP_ENV, "59")):
    os.environ[env] = val

from connectback_demo import run_rejoin_filter  # noqa: E402
from connectback_demo.rejoin_filter import RejoinFilterMixin  # noqa: E402

CALLS = []
_orig = RejoinFilterMixin._polytope_check


def _recording(self, initial, terminal, n, dt, jmin, jmax, a_b, s_b, v_b, coupled):
    t = time.perf_counter()
    ok, vertices, impl = _orig(self, initial, terminal, n, dt, jmin, jmax, a_b, s_b, v_b, coupled)
    CALLS.append({"case": self._capture_case, "initial": tuple(map(float, initial)), "terminal": terminal,
                  "n": n, "dt": dt, "jmin": jmin, "jmax": jmax, "a_b": dict(a_b), "s_b": dict(s_b),
                  "v_b": dict(v_b), "coupled": {k: list(v) for k, v in coupled.items()},
                  "ok": bool(ok), "vertices": vertices, "impl": impl, "ms": 1000 * (time.perf_counter() - t)})
    return ok, vertices, impl


RejoinFilterMixin._polytope_check = _recording


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results" / "polytope_calls.pkl"
    L = HERE / "results" / "layers"
    pop = pd.read_csv(L / "population.csv")
    keys = ["group", "scenario_id", "ego_id", "cohort"]
    rows = []
    for cohort in ("original", "prescan", "prescan_rg1"):
        for part in ("sample", "extra"):
            c = pd.read_csv(L / f"{cohort}_{part}_candidates.csv").assign(cohort=cohort)
            rows.append(c)
    cand = pd.concat(rows).merge(pop[keys + ["cls"]], on=keys)
    cand = cand[cand.cls.isin(["L3", "U_ok", "U_fail"])].drop_duplicates(keys)
    options = {"limits": [-8.0, 3.0, -10.0, 10.0], "unified_anchors": True}
    results = []
    for i, r in enumerate(cand.itertuples(), 1):
        path = getattr(r, "scenario_path", "")
        case = {"scenario_id": r.scenario_id, "scenario_path": "" if pd.isna(path) else str(path),
                "ego_id": int(r.ego_id), "rule": r.rule}
        RejoinFilterMixin._capture_case = (r.group, r.scenario_id, int(r.ego_id), r.cls)
        before = len(CALLS)
        res = run_rejoin_filter.filter_case({"group": r.group, "case": case, "options": options})
        results.append({**case, "group": r.group, "cls": r.cls, "filtered": res.get("filtered"),
                        "level": res.get("level"), "error": res.get("error"), "calls": len(CALLS) - before})
        print(f"[{i}/{len(cand)}] {r.group} {r.scenario_id} {r.ego_id} {r.cls} filtered={res.get('filtered')} "
              f"calls={len(CALLS) - before} err={res.get('error', '')[:80]}", flush=True)
    with out.open("wb") as f:
        pickle.dump({"calls": CALLS, "cases": results}, f)
    print("wrote", out, len(CALLS), "calls")


if __name__ == "__main__":
    main()
