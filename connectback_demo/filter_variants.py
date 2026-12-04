"""Two simplifications of the rejoin pre-filter, measured next to the current one.

``filter_variants()`` does the filter's setup once (same as ``rejoin_filter``),
extracts the constraints of every literal once (timing each extraction), and
then decides the case three ways on the same constraints:

* ``cur``: the current filter (interval propagation, gated polytope), replayed
  step by step.  Its verdict and pruned literals must equal ``rejoin_filter``'s
  (checked by ``analyze_filter_variants.py``).
* ``a`` (simplification A): no interval propagation and no gating.  Every
  constrained literal goes straight to the polytope (bounds: the extracted
  rule bounds, ``[0, v_max]``, ``[a_min, a_max]`` and the acceleration lower
  bounds, i.e. the same half-spaces the interval propagation starts from).
  Early exit as soon as the CNF is refuted, as in ``cur``.
* ``b`` (simplification B, a complement; adopted as the filter's level 3 (formerly 2c),
  ``rejoin_filter.enumerate_models``, which this variant calls)
* ``c``: no level 2b.  Level 2 with interval propagation only, then the
  combination check (2c) on the literals level 2 leaves; its checks use
  interval propagation and then the polytope.  Same verdict as cur + B in
  theory (a literal the polytope refutes alone makes every combination that
  contains it infeasible); measured here.: only where ``cur`` does not filter.
  Enumerates the algorithm's possible partial models on the CNF after the
  literal pruning: consistent literal sets that satisfy every clause, built
  clause by clause.  A set's LP constraints are the intersection of its
  literals' constraints (proposition 3); its feasibility is checked with
  interval propagation and then the exact polytope, and an infeasible set
  prunes all its supersets.  If no set is feasible the algorithm cannot find
  an LP-feasible model: refuted.  A feasible set is a witness (the failure, if
  any, is at the monitor).  Budget exceeded -> undetermined (sound).

Timing: verdicts come from parallel runs; times from a serial run on a sample
(one process, ``FILTER_VARIANTS_CLOCK=cpu``).  Each variant's time is its extraction prefix (the literals it would have
extracted before its early exit, measured in the same order) plus its own
decision time; setup is reported separately.  Experiment only, not part of
the method.
"""

import contextlib
import io
import os
import re
import time

import numpy as np

from connectback_demo.rejoin_filter import (RejoinFilterMixin, FilterReady, cnf_satisfiable, enumerate_models,
                                            propagate_intervals)

# FILTER_VARIANTS_CLOCK=cpu: process CPU time (robust to other processes and
# to thermal-guard pauses; used for the serial timing runs).  Default: wall clock.
_now = time.process_time if os.environ.get("FILTER_VARIANTS_CLOCK") == "cpu" else time.time

class FilterVariantsMixin(RejoinFilterMixin):

    def filter_variants(self):
        out = {"error": ""}
        self._filter_capture = True
        start = _now()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                self.repair(check_flag=False)
        except FilterReady:
            pass
        finally:
            self._filter_capture = False
        out["setup_time"] = _now() - start
        with contextlib.redirect_stdout(io.StringIO()):
            return self._variants(out)

    def _variants(self, out):
        t_common = _now()
        all_states = self._get_states_with_initial()
        lanelet_clcs, dt = self._get_lanelet_clcs_and_dt()
        trajectory_clcs, ref_path = self._get_shared_trajectory_clcs(all_states)
        cl_before = self._convert_states_to_clcs(all_states, lanelet_clcs)
        context = (all_states, lanelet_clcs, trajectory_clcs, ref_path, cl_before)
        n = len(all_states) - 1
        amin, amax, jmin, jmax = self._get_longitudinal_planning_limits()
        vmax = float(self.config.vehicle.qp_veh_config.v_lon_max)
        boxes = self._get_bridge_reachability_boxes(all_states, trajectory_clcs, dt)
        s0, v0, a0 = self._get_velocity_planning_current_conditions(all_states, trajectory_clcs)
        s_hat = self._build_reference_longitudinal_positions(all_states, trajectory_clcs)
        v_T = max(0.0, float(all_states[-1].velocity))
        terminal = ((s_hat[-1], s_hat[-1]), (v_T, v_T), None)
        x0 = (s0, v0, a0)
        free_bounds = {k: (-np.inf, np.inf) for k in range(n + 1)}

        def check(s_b, v_b, a_low, coupled):
            return propagate_intervals(x0, terminal, n, dt, amin, amax, jmin, jmax, vmax,
                                       s_b, v_b, a_low, coupled, skip_jerk_steps=(2,))

        def poly_from_box(L, U, coupled):
            a_b = {k: (float(L[k][2]), float(U[k][2])) for k in range(1, n + 1)}
            s_b = {k: (float(L[k][0]), float(U[k][0])) for k in range(1, n + 1)}
            v_b = {k: (float(L[k][1]), float(U[k][1])) for k in range(1, n + 1)}
            return self._polytope_check(x0, terminal, n, dt, jmin, jmax, a_b, s_b, v_b, coupled)

        def poly_raw(s_b, v_b, a_low, coupled):
            a_b = {k: (max(amin, float(a_low.get(k, -np.inf))), amax) for k in range(1, n + 1)}
            v_r = {k: (max(0.0, float(v_b[k][0])), min(vmax, float(v_b[k][1]))) for k in range(1, n + 1)}
            s_r = {k: (float(s_b[k][0]), float(s_b[k][1])) for k in range(1, n + 1)}
            return self._polytope_check(x0, terminal, n, dt, jmin, jmax, a_b, s_r, v_r, coupled)

        ok, *_ = check(free_bounds, free_bounds, {}, {})
        common_time = _now() - t_common
        out["common_time"] = common_time
        if len(boxes.empty_steps) or not ok:
            return self._same(out, "0_dynamics")
        domains = dict(self.sat_solver.domain_dict or {})
        fixed = {v: next(iter(d)) for v, d in domains.items() if len(d) == 1}
        formula = self.sat_solver.formula
        if not getattr(self, "_filter_phase_available", True) or not cnf_satisfiable(formula, fixed):
            return self._same(out, "1_pve_cnf")
        nodes = {p.alphabet[-1]: p for p in self.rule_monitor.proposition_nodes if p is not None}
        variables = sorted(set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", formula)))

        # Extract every literal once, in the filter's order.
        lits = []  # (var, value, literal, status, cons, t_ext)
        for var in variables:
            if var in fixed or var not in nodes:
                continue
            for literal, value in ((var, 1), (f"~{var}", 0)):
                t0 = _now()
                status, constraints = self._literal_constraints(nodes[var], literal, context)
                cons = None
                if status == "constrained":
                    est, coupled_rows, step_lower = constraints
                    s_b = {t + 1: (est[0][t], est[1][t]) for t in range(n)}
                    v_b = {t + 1: (est[2][t], est[3][t]) for t in range(n)}
                    a_low = {int(t) + 1: float(b) for t, b in step_lower.items()}
                    coupled = {}
                    for t, c, ub in coupled_rows:
                        coupled.setdefault(int(t) + 1, []).append((float(c), float(ub)))
                    cons = (s_b, v_b, a_low, coupled)
                lits.append((var, value, literal, status, cons, _now() - t0))
        out["literals"] = len(lits)
        out["extract_all_time"] = sum(x[5] for x in lits)

        def refuted_fn(bad_values, extra=()):
            fx, both = dict(fixed), []
            values = {v: set(s) for v, s in bad_values.items()}
            for var, value in extra:
                values.setdefault(var, set()).add(value)
            for var, vals in values.items():
                if len(vals) == 1:
                    fx[var] = 1 - next(iter(vals))
                elif len(vals) == 2:
                    both.append(var)
            return not cnf_satisfiable(formula, fx, unassigned=both)

        by_var = {}
        for x in lits:
            by_var.setdefault(x[0], []).append(x)

        # ---- current filter (replay) ----
        t0 = _now(); ext = 0.0
        bad, pruned, deferred, done, poly_runs = {}, [], [], False, 0
        for var in variables:
            if var not in by_var:
                continue
            for _, value, literal, status, cons, t_ext in by_var[var]:
                ext += t_ext
                if status == "free":
                    continue
                if status != "constrained":
                    pruned.append(f"{literal}:{status}"); bad.setdefault(var, set()).add(value); continue
                ok, L, U, _ = check(*cons)
                if not ok:
                    pruned.append(f"{literal}:constrained"); bad.setdefault(var, set()).add(value)
                else:
                    deferred.append((var, value, literal, L, U, cons[3]))
            if var in bad and refuted_fn(bad):
                done = True
                break
        # State after level 2 (interval propagation only), for variant C.
        l2_time, l2_done, l2_bad = _now() - t0, done, {v: set(x) for v, x in bad.items()}
        if not done:  # level 2b of the earlier filter (replayed as "cur")
            while deferred and refuted_fn(bad, [(d[0], d[1]) for d in deferred]):
                var, value, literal, L, U, coupled = deferred.pop(0)
                poly_runs += 1
                poly_ok, _, _ = poly_from_box(L, U, coupled)
                if not poly_ok:
                    pruned.append(f"{literal}:polytope"); bad.setdefault(var, set()).add(value)
                    if refuted_fn(bad):
                        break
        cur_filtered = refuted_fn(bad)
        decide = _now() - t0  # replay only; extraction is in ext
        out.update(cur_filtered=cur_filtered, cur_pruned=";".join(pruned), cur_poly_runs=poly_runs,
                   cur_extract_time=ext, cur_decide_time=decide, cur_time=common_time + ext + decide)
        cur_bad = {v: set(s) for v, s in bad.items()}
        cur_ext = ext

        # ---- simplification A: polytope only, no gating ----
        t0 = _now(); ext = 0.0
        bad, pruned, poly_runs, unknown = {}, [], 0, 0
        for var in variables:
            if var not in by_var:
                continue
            for _, value, literal, status, cons, t_ext in by_var[var]:
                ext += t_ext
                if status == "free":
                    continue
                if status != "constrained":
                    pruned.append(f"{literal}:{status}"); bad.setdefault(var, set()).add(value); continue
                poly_runs += 1
                poly_ok, verts, _ = poly_raw(*cons)
                unknown += int(verts is not None and verts < 0)
                if not poly_ok:
                    pruned.append(f"{literal}:polytope"); bad.setdefault(var, set()).add(value)
            if var in bad and refuted_fn(bad):
                break
        a_filtered = refuted_fn(bad)
        decide = _now() - t0  # replay only; extraction is in ext
        out.update(a_filtered=a_filtered, a_pruned=";".join(pruned), a_poly_runs=poly_runs, a_unknown=unknown,
                   a_extract_time=ext, a_decide_time=decide, a_time=common_time + ext + decide)

        # ---- C: no level 2b; level 2 (intervals) then the combination check 2c ----
        if l2_done:
            out.update(c_filtered=True, c_status="level2", c_checks=0, c_enum_time=0.0,
                       c_time=common_time + cur_ext + l2_time)
        else:
            r = self._enumerate_models(formula, fixed, nodes, lits, l2_bad, n, check, poly_from_box)
            out.update(c_filtered=r["b_filtered"], c_status=r["b_status"], c_checks=r["b_checks"],
                       c_enum_time=r["b_time"], c_time=common_time + cur_ext + l2_time + r["b_time"])

        # ---- simplification B: model enumeration (only where cur does not filter) ----
        if cur_filtered:
            out.update(b_filtered=True, b_status="cur_filtered", b_checks=0, b_time=0.0)
            return out
        out.update(self._enumerate_models(formula, fixed, nodes, lits, cur_bad, n, check, poly_from_box))
        return out

    def _same(self, out, level):
        for p in ("cur", "a"):
            out[f"{p}_filtered"] = True
            out[f"{p}_pruned"] = level
            out[f"{p}_time"] = out["common_time"]
        out.update(b_filtered=True, b_status="cur_filtered", b_checks=0, b_time=0.0,
                   c_filtered=True, c_status=level, c_checks=0, c_enum_time=0.0, c_time=out["common_time"])
        return out

    def _enumerate_models(self, formula, fixed, nodes, lits, bad, n, check, poly_from_box):
        t0 = _now()
        info = {}
        for var, value, literal, status, cons, _ in lits:
            sign = bool(value)
            if value in bad.get(var, set()) or status not in ("free", "constrained"):
                info[(var, sign)] = ("bad", None)
            elif status == "free":
                info[(var, sign)] = ("free", None)
            else:
                info[(var, sign)] = ("cons", cons)

        def feasible_fn(merged):
            ok, L, U, _ = check(*merged)
            if ok:
                ok, _, _ = poly_from_box(L, U, merged[3])
            return ok

        r = enumerate_models(formula, fixed, info, n, feasible_fn, clock=_now)
        return {"b_filtered": r["status"] == "refuted", "b_status": r["status"], "b_checks": r["checks"],
                "b_witness": r["witness"], "b_time": _now() - t0}
