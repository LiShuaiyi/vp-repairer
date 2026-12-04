#!/usr/bin/env python3
"""Where the embedded filter's fixed cost goes (offline experiment, 9.20).

Runs the rejoin repair with the embedded filter (current method) in this
process on RG cases of the layered sample and times, per call, the functions
the filter's context and input check use, split into calls made inside the
filter (``_rejoin_filter_decide``) and calls made by the rest of the repair.
A function the repair also calls (with its own cost) is shared work the filter
could hand over.

Run: cd connectback_demo && python profile_filter_context.py [classes, default U_ok] [max cases]
"""

import collections
import contextlib
import os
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

from connectback_demo import rejoin_filter, run_rejoin_scan  # noqa: E402
from connectback_demo.embedded_filter import EmbeddedFilterMixin  # noqa: E402
from connectback_demo.rejoin_repairer import RejoinVPTrajectoryRepairer  # noqa: E402

STATS = collections.defaultdict(lambda: [0, 0.0])  # (function, where) -> [calls, seconds]
STATE = {"in_filter": False}
FUNCS = ("_get_states_with_initial", "_get_lanelet_clcs_and_dt", "_get_shared_trajectory_clcs",
         "_convert_states_to_clcs", "_get_longitudinal_planning_limits", "_get_bridge_reachability_boxes",
         "_get_velocity_planning_current_conditions", "_build_reference_longitudinal_positions")


def _wrap(name, fn):
    def wrapped(*args, **kwargs):
        t = time.process_time()
        try:
            return fn(*args, **kwargs)
        finally:
            s = STATS[(name, "filter" if STATE["in_filter"] else "repair")]
            s[0] += 1
            s[1] += time.process_time() - t
    return wrapped


class _Probe(EmbeddedFilterMixin, RejoinVPTrajectoryRepairer):
    pass


for name in FUNCS:
    for cls in _Probe.__mro__[1:]:
        if name in cls.__dict__:
            setattr(cls, name, _wrap(name, cls.__dict__[name]))
            break
rejoin_filter.propagate_intervals = _wrap("propagate_intervals", rejoin_filter.propagate_intervals)
_decide = rejoin_filter.RejoinFilterMixin._rejoin_filter_decide


def _decide_wrapped(self, result):
    STATE["in_filter"] = True
    try:
        return _decide(self, result)
    finally:
        STATE["in_filter"] = False


rejoin_filter.RejoinFilterMixin._rejoin_filter_decide = _decide_wrapped


def main():
    classes = sys.argv[1].split(",") if len(sys.argv) > 1 else ["U_ok"]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    L = HERE / "results" / "layers"
    pop = pd.read_csv(L / "population.csv")
    keys = ["group", "scenario_id", "ego_id", "cohort"]
    cand = pd.concat([pd.read_csv(L / f"{c}_{p}_candidates.csv").assign(cohort=c)
                      for c in ("original", "prescan", "prescan_rg1") for p in ("sample", "extra")])
    cand = cand.merge(pop[keys + ["cls"]], on=keys)
    cand = cand[cand.cls.isin(classes)].drop_duplicates(keys).head(limit)
    options = {"attempt_timeout": 300, "max_rejoin_attempts": 1, "max_delay_attempts": 0, "delays": [],
               "delay_for_all": False, "exact_projection": False, "exact_junction": True, "only_at_end": True,
               "with_onesided": False, "unified_anchors": True, "original_tv": False, "objective": "",
               "theory": False, "embedded_filter": not (len(sys.argv) > 3 and sys.argv[3] == "direct"), "no_embedded_skip": False, "embedded_learn": False,
               "counterexample_leads": True, "no_lp_smoothing": True, "filter_max_level": 3,
               "no_constraint_reuse": False, "validate_constraint_reuse": False, "no_l3_polytope": False,
               "save_profiles": False, "nominal_branch": False, "nominal_branch_mode": "",
               "precheck_position_tolerance": None, "limits": [-8.0, 3.0, -10.0, 10.0], "work_root": "/tmp"}
    n = 0
    for r in cand.itertuples():
        path = getattr(r, "scenario_path", "")
        payload = {"group": r.group, "case": {"scenario_id": r.scenario_id,
                                              "scenario_path": "" if pd.isna(path) else str(path),
                                              "ego_id": int(r.ego_id), "rule": r.rule},
                   "screen": {}, "options": options}
        with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn):
            res = run_rejoin_scan.run_case(payload)
        n += 1
        a = [x for x in res["attempts"] if x.get("mode") == "rejoin_at_end"]
        print(f"[{n}] {r.group} {r.scenario_id} {r.ego_id} {r.cls} success={a[0].get('success') if a else None} "
              f"err={res['summary'].get('error', '')[:80]}", flush=True)
    rows = [{"function": f, "where": w, "calls_per_case": c / n, "ms_per_case": 1000 * s / n}
            for (f, w), (c, s) in STATS.items()]
    d = pd.DataFrame(rows).pivot(index="function", columns="where", values=["calls_per_case", "ms_per_case"])
    pd.set_option("display.width", 200)
    print(f"\n{n} cases ({','.join(classes)}), per case:")
    print(d.round(2).to_string())


if __name__ == "__main__":
    main()
