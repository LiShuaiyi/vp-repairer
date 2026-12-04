#!/usr/bin/env python3
"""Why do the undetermined IN cases fail?  Per-candidate diagnosis (9.20).

Undetermined: rejoin at T fails, the embedded filter did not refute the case
and did not fail (main tables, ``summarize_final.counts``).  Each case is
rerun with exactly the current method (``run_rejoin_scan.run_case``, options
of ``tools/run_full_final.sh`` without the one-sided repair) in its own
process, and every SAT model the repair tries is recorded:

* checked by the monitor: the model, the selected literals, the violation
  step and the other vehicle the monitor reports (``calc_tv_updated``), the
  largest position change;
* given up before the monitor: status (LP infeasible / unsupported literal /
  other planning failure) and the error message;
* models the embedded filter skipped (``ef_skips``);
* the truth value of every proposition at the violation step as the CNF
  reads it, for the nominal (with ``ttv_value`` and the PVE domains) and for
  every monitor-rejected candidate, and whether the CNF holds there.

Output: ``results/in_undetermined/diagnosis.jsonl`` (one line per case).
Run: cd connectback_demo && python diagnose_in_undetermined.py
"""

import contextlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "examples")]
PREFIX = "__DIAG__="
OUT = HERE / "results" / "in_undetermined"
OUT_NAME = os.environ.get("IN_DIAG_OUT", "diagnosis.jsonl")
COHORTS = {"in": (HERE / "results" / "in_candidates.csv", "full"),
           "in_tail": (HERE / "results" / "in_tail_violation_candidates.csv", "full"),
           "paper_main": (HERE / "results" / "paper_in" / "candidates_main.csv", "full"),
           "paper_hand_draft": (HERE / "results" / "paper_in" / "candidates_in3_hand_draft.csv", "hand_draft")}
OPTIONS = {"attempt_timeout": 600, "max_rejoin_attempts": 1, "max_delay_attempts": 0, "delays": [],
           "delay_for_all": False, "exact_projection": False, "exact_junction": True, "only_at_end": True,
           "with_onesided": False, "unified_anchors": True, "original_tv": False, "objective": "",
           "theory": False, "embedded_filter": not os.environ.get("IN_DIAG_NOFILTER"), "no_embedded_skip": False, "embedded_learn": False,
           "counterexample_leads": True, "no_lp_smoothing": True, "filter_max_level": 3,
           "no_constraint_reuse": False, "validate_constraint_reuse": False, "no_l3_polytope": False,
           "save_profiles": False, "nominal_branch": False, "nominal_branch_mode": "",
           "precheck_position_tolerance": 0.5, "limits": [-8.0, 3.0, -10.0, 10.0], "work_root": "/tmp"}


def num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return repr(x)
    return "inf" if x == math.inf else "-inf" if x == -math.inf else round(x, 4)


def literal_values(m, other, step):
    """Truth value of every proposition at ``step`` as the CNF reads it (code
    convention of ``check_in_alignment.py``: ``once[a,a]`` shifted by the
    future horizon H), for the other vehicle ``other``; ``None`` if unknown."""
    H = int(m.future_time_step)
    out = {}
    rule = m._rules[0]
    for p in m.proposition_nodes:
        if p is None or getattr(p, "source_rule", rule) != rule:
            continue
        shift = H if (p.name.startswith("once") and p.name[5:6] == p.name[7:8]) else 0
        try:
            seq = list(m._safe_prop_sequence(m.all_props_all_ids_all[0].get(p.name, {}), other, m._vehicle_id))
            k = int(step) + shift
            out[p.alphabet[-1]] = (bool(float(seq[k]) > 0) if 0 <= k < len(seq) and math.isfinite(float(seq[k]))
                                   else None)
        except Exception:  # noqa: BLE001
            out[p.alphabet[-1]] = None
    return out


def cnf_value(formula, values):
    import re

    import sympy as sp

    names = sorted(set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", formula)))
    if any(values.get(n) is None for n in names):
        return None
    sym = {n: sp.Symbol(n) for n in names}
    return bool(sp.sympify(formula, locals=sym).subs({sym[n]: values[n] for n in names}))


def run_one(payload):
    from connectback_demo import run_rejoin_scan
    from connectback_demo.rejoin_repairer import RejoinVPTrajectoryRepairer
    from crrepairer.repairer.vp.utils import VPUtils

    seen, checks = [], []
    orig_repair = RejoinVPTrajectoryRepairer.repair
    orig_calc = VPUtils.calc_tv_updated

    nominal = {}

    def repair(self, *a, **k):
        seen.append(self)
        if os.environ.get("IN_FORCE_MONITOR_GEOMETRY"):  # experiment: monitor conflict geometry from the start
            self._use_monitor_conflict_geometry = True
        if not nominal:  # before any candidate is evaluated (the monitor copies share the proposition tables)
            mon = self.rule_monitor
            try:
                nominal["rule_formula"] = str(mon.sat_formula_sep[mon._rules[0]])
                nominal["nominal_values"] = literal_values(mon, mon.other_id, int(mon.tv_time_step))
                nominal["nominal_cnf_at_tv"] = cnf_value(nominal["rule_formula"], nominal["nominal_values"])
            except Exception as exc:  # noqa: BLE001
                nominal["nominal_values_error"] = repr(exc)[:200]
        return orig_repair(self, *a, **k)

    def calc(self, states, cut_off_time=None):
        import copy

        tv, other = orig_calc(self, states, cut_off_time)
        rec = {"model": [str(x) for x in (getattr(self, "_model", None) or [])],
               "selected": [p.alphabet for p in (getattr(self, "_sel_prop", None) or [])],
               "tv": num(tv), "other_id": other, "cex_leads": list(getattr(self, "_cex_leads", None) or [])}
        try:
            mon = copy.copy(self.rule_monitor)
            world = copy.deepcopy(self.rule_monitor.world)
            mon._world = world
            ego = world.vehicle_by_id(self.ego_vehicle.obstacle_id)
            self.update_ego_vehicle(world.road_network, ego, states, 0, world.dt)
            states_c_holder = list(states)
            mon.evaluate_consecutively(world, mon.start_time_step)
            if math.isfinite(float(tv)):
                step = int(round(float(tv) / float(world.dt)))
                rec["step"] = step
                rec["values"] = literal_values(mon, other, step)
                rec["cnf_at_step"] = cnf_value(str(mon.sat_formula_sep[mon._rules[0]]), rec["values"])
            if os.environ.get("IN_DIAG_STEPS"):  # per step: selected literals' values and constrained steps
                cand_states = states_c_holder
                states = self._get_states_with_initial()
                steps = [int(st.time_step) for st in states]
                per_step = {k: literal_values(mon, other, k) for k in steps}
                try:
                    tsteps = self._temporal_constraint_steps(states)
                except Exception as exc:  # noqa: BLE001
                    tsteps, rec["steps_error"] = {}, repr(exc)[:200]
                rec["selected_steps"] = {}
                for p in (getattr(self, "_sel_prop", None) or []):
                    v = p.alphabet.lstrip("~")
                    want = not p.alphabet.startswith("~")
                    ts = tsteps.get(id(p))
                    rec["selected_steps"][p.alphabet] = {
                        "name": p.name,
                        "values": "".join("?" if per_step[k].get(v) is None else str(int(per_step[k][v])) for k in steps),
                        "violated": [k for k in steps if per_step[k].get(v) is not None and per_step[k][v] != want],
                        "constrained": [k for k in steps if ts is not None and ts.contains(k)],
                        "tc": int(self._tc)}
                    # raw atom per physical step (monitor predicate, no temporal operator, no shift)
                    try:
                        child = next(c for c in p.children if getattr(c, "evaluator", None) is not None)
                        oid = other if other is not None else self.rule_monitor.other_id
                        ids = [self.ego_vehicle.obstacle_id, oid] if "__0_1" in p.name else [oid, self.ego_vehicle.obstacle_id]
                        raw = []
                        for k in steps:
                            try:
                                raw.append(str(int(bool(child.evaluator.evaluate_boolean(world, k, ids)))))
                            except Exception:  # noqa: BLE001
                                raw.append("?")
                        rec["selected_steps"][p.alphabet]["atom_raw"] = "".join(raw)
                    except Exception as exc:  # noqa: BLE001
                        rec["selected_steps"][p.alphabet]["atom_raw_error"] = repr(exc)[:120]
                try:
                    clcs, _ = self._get_shared_trajectory_clcs(states)
                    rec["candidate_s"] = [round(float(clcs.convert_to_curvilinear_coords(float(st.position[0]), float(st.position[1]))[0]), 2)
                                          for st in states_c] if (states_c := list(states_c_holder)) else None
                    rec["conflict_interval"] = {str(k2): v for k2, v in (getattr(self, "_conflict_trajectory_interval_cache", {}) or {}).items()}
                    w0 = self.rule_monitor.world
                    _, ref_path0 = self._get_shared_trajectory_clcs(states)
                    rec["sampled_interval"] = self._sampled_monitor_conflict_interval_on_trajectory(
                        world=w0, ego_vehicle=w0.vehicle_by_id(self.config.repair.ego_id),
                        target_vehicle=w0.vehicle_by_id(self.rule_monitor.other_id), ref_path=ref_path0, trajectory_clcs=clcs)
                except Exception as exc:  # noqa: BLE001
                    rec["s_error"] = repr(exc)[:160]
        except Exception as exc:  # noqa: BLE001
            rec["values_error"] = repr(exc)[:200]
        checks.append(rec)
        return tv, other

    tsteps_log = []
    if os.environ.get("IN_DIAG_TSTEPS"):  # experiment: constrained frames of every literal, per call
        from crrepairer.repairer.vp.constraints import VPConstraintExtraction as _VCE
        orig_ts = _VCE._temporal_constraint_steps

        def ts(self, all_states, propositions=None):
            out = orig_ts(self, all_states, propositions=propositions)
            props = propositions if propositions is not None else (self._constraint_propositions() or [])
            tsteps_log.append({"model": [str(x) for x in (getattr(self, "_model", None) or [])],
                               "frames": {p.alphabet: sorted(k for k in range(int(all_states[0].time_step), int(all_states[-1].time_step) + 1)
                                                             if out.get(id(p)) is not None and out[id(p)].contains(k)) for p in props},
                               "conflict_interval": {str(k): v for k, v in (getattr(self, "_conflict_trajectory_interval_cache", {}) or {}).items()}})
            return out
        _VCE._temporal_constraint_steps = ts

    RejoinVPTrajectoryRepairer.repair = repair
    VPUtils.calc_tv_updated = calc
    with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn):
        res = run_rejoin_scan.run_case(payload)
    att = [a for a in res["attempts"] if a.get("mode") == "rejoin_at_end"]
    row = {"cohort": payload["cohort"], "group": payload["group"], **payload["case"],
           "success": att[0].get("success") if att else None, "error": res["summary"].get("error", ""),
           "ef_filtered": att[0].get("ef_filtered") if att else None,
           "ef_skips": att[0].get("ef_skips") if att else None, "iterations": att[0].get("iterations") if att else None,
           "pre_turning_samples": res["summary"].get("pre_turning_samples"),
           "pre_turning_samples_cpu": res["summary"].get("pre_turning_samples_cpu"),
           "rt_domain_dict": att[0].get("rt_domain_dict") if att else None, "core_time": att[0].get("core_time") if att else None}
    rep = seen[-1] if seen else None
    if rep is not None:
        b = getattr(rep, "_semantic_in_region_builder", None)
        row["builder_samples"] = (len((getattr(b, "_turning_shape_samples_cache", None) or (None,))[0] or [])
                                  if b is not None else None)
        row["precomputed_samples"] = sum(len(v) for v in (getattr(rep, "_turning_samples_precomputed", None) or {}).values())
        mon = rep.rule_monitor
        row["nominal_tv"] = num(mon.tv_time_step)
        row["nominal_other_id"] = mon.other_id
        row["formula"] = str(getattr(getattr(rep, "sat_solver", None), "formula", ""))
        row["propositions"] = {p.alphabet[-1]: p.name for p in mon.proposition_nodes if p is not None}
        row["domains"] = {k: sorted(v) for k, v in (getattr(rep, "domain_dict", {}) or {}).items()}
        row["ttv"] = {p.alphabet[-1]: num(p.ttv_value) for p in mon.proposition_nodes if p is not None}
        row.update(nominal)
        row["candidates"] = [{k: (num(v) if isinstance(v, float) else v) for k, v in d.items()
                              if k in ("status", "selected", "error", "updated_tv", "max_position_delta",
                                       "first_changed_time_step")}
                             for d in rep.candidate_diagnostics]
    row["monitor_checks"] = checks
    if tsteps_log:
        row["temporal_steps"] = tsteps_log[-12:]
    return row


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--case":
        print(PREFIX + json.dumps(run_one(json.loads(sys.argv[2])), default=str), flush=True)
        return
    import csv

    import pandas as pd

    import batch_test_vp_repairer_all_rules_updated as batch
    from build_in_exclusions import KEY, flag
    from summarize_final import load

    for env, val in ((batch.VP_BRIDGE_MODE_ENV, "1"), (batch.VP_SAT_SOLVER_MODE_ENV, "domain_dpll"),
                     (batch.VP_BRIDGE_FIX_TERMINAL_ACCELERATION_ENV, "0"),
                     (batch.VP_BRIDGE_TERMINAL_POSITION_TOLERANCE_ENV, "0"),
                     (batch.VP_BRIDGE_TERMINAL_VELOCITY_TOLERANCE_ENV, "0"),
                     (batch.VP_HIGHD_APPEND_STEPS_ENV, "0"), (batch.VP_HIGHD_ALLOW_PARTIAL_ENV, "1"),
                     (batch.VP_HIGHD_BACKFILL_PREFIX_ENV, "0")):
        os.environ[env] = val
    os.environ.pop(batch.VP_HIGHD_TARGET_FINAL_STEP_ENV, None)
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / OUT_NAME
    done = set()
    if out.exists():
        done = {(r["cohort"], r["group"], r["scenario_id"], int(r["ego_id"]))
                for r in map(json.loads, out.open()) if "candidates" in r}
    jobs = []
    for cohort, (path, variant) in COHORTS.items():
        d = load(cohort)
        und = d[~d.rejoin & ~d.filtered & d.r_ef_error.fillna("").eq("")]
        if os.environ.get("IN_DIAG_SET") == "rejoined":  # experiment: the cases that rejoined before
            und = d[d.rejoin]
        keys = {(r.group, r.scenario_id, int(r.ego_id)) for r in und.itertuples()}
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                k = (r["group"], r["scenario_id"], int(r["ego_id"]))
                only = os.environ.get("IN_DIAG_ONLY")  # experiment: "cohort|scenario|ego" lines
                if only and f"{cohort}|{k[1]}|{k[2]}" not in set(open(only).read().split()):
                    continue
                if k in keys and flag(pd.Series([r["candidate"]])).iloc[0] and (cohort, *k) not in done:
                    keys.discard(k)
                    jobs.append((variant, {"cohort": cohort, "group": r["group"], "options": OPTIONS, "screen": {},
                                           "case": {"scenario_id": r["scenario_id"],
                                                    "scenario_path": r.get("scenario_path", ""),
                                                    "ego_id": int(r["ego_id"]), "rule": r["rule"]}}))
    print(f"{len(jobs)} cases to diagnose", flush=True)
    with out.open("a") as fh:
        for i, (variant, p) in enumerate(jobs, 1):
            with tempfile.TemporaryDirectory(prefix="indiag_") as work:
                env = dict(os.environ, CRREPAIR_BATCH_IN3_RULE_VARIANT=variant,
                           CRREPAIR_BATCH_CASE_OUTPUT_ROOT=str(Path(work) / "out"), MPLCONFIGDIR=str(Path(work) / "mpl"))
                try:
                    r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--case", json.dumps(p)],
                                       cwd=work, env=env, capture_output=True, text=True, timeout=900)
                    lines = [x for x in r.stdout.splitlines() if x.startswith(PREFIX)]
                    row = json.loads(lines[-1][len(PREFIX):]) if lines else {
                        "cohort": p["cohort"], "group": p["group"], **p["case"],
                        "error": "no result: " + " | ".join(r.stderr.strip().splitlines()[-3:])}
                except subprocess.TimeoutExpired:
                    row = {"cohort": p["cohort"], "group": p["group"], **p["case"], "error": "timeout"}
            fh.write(json.dumps(row, default=str) + "\n")
            fh.flush()
            print(f"[{i}/{len(jobs)}] {p['cohort']} {p['group']} {p['case']['scenario_id']} {p['case']['ego_id']} "
                  f"success={row.get('success')} cands={len(row.get('candidates', []))} "
                  f"checks={len(row.get('monitor_checks', []))} err={str(row.get('error', ''))[:80]}", flush=True)


if __name__ == "__main__":
    main()
