"""Theory propagation for rejoin at T (``run_rejoin_scan.py --theory``).

The pre-filter's reasoning moved into the repair's SAT loop:

* Unit lemmas: at phase start every literal the algorithm would turn into
  constraints is propagated alone (same extraction and interval propagation as
  ``rejoin_filter``).  A literal that is infeasible, unsupported or fails
  extraction is excluded through DomainDPLL's admissible polarities (not a unit
  clause, which would force the variable into every partial model).  If the
  CNF is then unsatisfiable
  (variables with both literals unusable left unassigned), the phase ends at
  once: the case is refuted without any LP or monitor call.
* Cores: when the LP of a model is infeasible, the selected literals'
  constraints are propagated together; if the intervals are empty, literals are
  dropped one by one while they stay empty, and the remaining core ``C`` is
  blocked by ``~(C)`` instead of the complete model.  A model rejected by the
  monitor, or an LP failure the intervals cannot reproduce, is blocked as before.

Both lemma kinds rely on the premise of the filter's soundness proposition: a
literal's extracted constraints do not depend on the other literals' values.
"""

import contextlib
import io
import re
import time

import numpy as np

from connectback_demo.rejoin_filter import RejoinFilterMixin, cnf_satisfiable, propagate_intervals


class TheoryPropagationMixin:
    """Adds unit lemmas and infeasible cores to the rejoin-at-T SAT loop."""

    def repair(self, *args, **kwargs):
        self.theory_stats = {"theory_refuted_at_start": False, "theory_unit_lemmas": 0,
                             "theory_cores": 0, "theory_core_sizes": "", "theory_full_blocks": 0,
                             "theory_time": 0.0}
        return super().repair(*args, **kwargs)

    def _begin_vp_repair_phase(self, repair_mode):
        available = super()._begin_vp_repair_phase(repair_mode)
        self._theory_literals = None
        if not available or repair_mode != "bridge" or not self._rejoin_active():
            return available
        start = time.time()
        with contextlib.redirect_stdout(io.StringIO()):
            refuted = self._theory_unit_lemmas()
        self._wrap_blocking()
        self.theory_stats["theory_time"] += time.time() - start
        if refuted:
            self.theory_stats["theory_refuted_at_start"] = True
            return False
        return available

    def _theory_context(self):
        all_states = self._get_states_with_initial()
        lanelet_clcs, dt = self._get_lanelet_clcs_and_dt()
        trajectory_clcs, ref_path = self._get_shared_trajectory_clcs(all_states)
        cl_before = self._convert_states_to_clcs(all_states, lanelet_clcs)
        n = len(all_states) - 1
        amin, amax, jmin, jmax = self._get_longitudinal_planning_limits()
        vmax = float(self.config.vehicle.qp_veh_config.v_lon_max)
        s0, v0, a0 = self._get_velocity_planning_current_conditions(all_states, trajectory_clcs)
        s_hat = self._build_reference_longitudinal_positions(all_states, trajectory_clcs)
        v_T = max(0.0, float(all_states[-1].velocity))
        terminal = ((s_hat[-1], s_hat[-1]), (v_T, v_T), None)

        def check(bounds):
            s_b, v_b, a_low, coupled = bounds
            return propagate_intervals((s0, v0, a0), terminal, n, dt, amin, amax, jmin, jmax, vmax,
                                       s_b, v_b, a_low, coupled, skip_jerk_steps=(2,))[0]

        context = (all_states, lanelet_clcs, trajectory_clcs, ref_path, cl_before)
        return context, n, check

    def _literal_bounds(self, literal):
        """(status, propagation bounds) of a literal, cached per phase."""
        if literal in self._theory_literals:
            return self._theory_literals[literal]
        status, constraints = self._literal_constraints(
            self._theory_nodes[literal.lstrip("~")], literal, self._theory_context_args)
        bounds = None
        if status == "constrained":
            est, coupled_rows, step_lower = constraints
            n = self._theory_n
            s_b = {t + 1: (est[0][t], est[1][t]) for t in range(n)}
            v_b = {t + 1: (est[2][t], est[3][t]) for t in range(n)}
            a_low = {int(t) + 1: float(b) for t, b in step_lower.items()}
            coupled = {}
            for t, c, ub in coupled_rows:
                coupled.setdefault(int(t) + 1, []).append((float(c), float(ub)))
            bounds = (s_b, v_b, a_low, coupled)
            if not self._theory_check(bounds):
                status = "infeasible"
        self._theory_literals[literal] = (status, bounds)
        return status, bounds

    def _theory_unit_lemmas(self):
        """Add ``~literal`` for every unusable literal; True if the CNF is refuted."""
        self._theory_context_args, self._theory_n, self._theory_check = self._theory_context()
        self._theory_literals = {}
        self._theory_nodes = {p.alphabet[-1]: p for p in self.rule_monitor.proposition_nodes if p is not None}
        # SAT solver's domains (once-time expansion drops the parents' domains).
        domains = dict(self.sat_solver.domain_dict or {})
        fixed = {v: next(iter(d)) for v, d in domains.items() if len(d) == 1}
        formula = self.sat_solver.formula
        both = []
        for var in sorted(set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", formula))):
            if var in fixed or var not in self._theory_nodes:
                continue
            bad = [literal for literal in (var, f"~{var}")
                   if self._literal_bounds(literal)[0] not in ("free", "constrained")]
            if len(bad) == 1:
                fixed[var] = 0 if bad[0] == var else 1
                # Restrict the admissible polarity instead of adding the unit
                # clause: a unit clause assigns var in every partial model, so
                # a "free" literal can satisfy a clause the repair needs a
                # constrained literal for, and blocking that partial model then
                # also blocks its constrained extensions.  DomainDPLL applies
                # admissible polarities only when it selects var.
                polarities = self.sat_solver._admissible_polarities
                polarities[var] = set(polarities.get(var, {0, 1})) & {fixed[var]}
                self.theory_stats["theory_unit_lemmas"] += 1
            elif len(bad) == 2:
                both.append(var)
        return not cnf_satisfiable(formula, fixed, unassigned=both)

    def _theory_core(self, selected):
        """Smallest-by-deletion subset of ``selected`` whose constraints are empty."""
        for literal in selected:
            if self._literal_bounds(literal)[0] not in ("free", "constrained"):
                return [literal]
        constrained = [l for l in selected if self._literal_bounds(l)[0] == "constrained"]

        def empty(literals):
            if not literals:
                return False
            s_b, v_b, a_low, coupled = {}, {}, {}, {}
            for literal in literals:
                s, v, a, c = self._literal_bounds(literal)[1]
                for k, (lo, hi) in s.items():
                    old = s_b.get(k, (-np.inf, np.inf))
                    s_b[k] = (max(old[0], lo), min(old[1], hi))
                for k, (lo, hi) in v.items():
                    old = v_b.get(k, (-np.inf, np.inf))
                    v_b[k] = (max(old[0], lo), min(old[1], hi))
                for k, lo in a.items():
                    a_low[k] = max(a_low.get(k, -np.inf), lo)
                for k, rows in c.items():
                    coupled.setdefault(k, []).extend(rows)
            free = (-np.inf, np.inf)
            n = self._theory_n
            s_b = {k: s_b.get(k, free) for k in range(1, n + 1)}
            v_b = {k: v_b.get(k, free) for k in range(1, n + 1)}
            return not self._theory_check((s_b, v_b, a_low, coupled))

        if not empty(constrained):
            return None
        core = list(constrained)
        for literal in list(core):
            trial = [l for l in core if l != literal]
            if empty(trial):
                core = trial
        return core

    def _wrap_blocking(self):
        solver = self.sat_solver
        if getattr(solver, "_theory_wrapped", False):
            return
        original = solver.update_formula

        def update_formula(blocking_literals=None):
            core = None
            if blocking_literals is None and self._theory_literals is not None and self.candidate_diagnostics:
                last = self.candidate_diagnostics[-1]
                if last.get("status") in ("planning_failed", "unsupported_candidate"):
                    start = time.time()
                    selected = [str(p.alphabet) for p in (getattr(self, "_sel_prop", None) or [])
                                if p is not None and not getattr(p, "vp_once_time_auxiliary", False)]
                    with contextlib.redirect_stdout(io.StringIO()):
                        core = self._theory_core(selected) if selected else None
                    self.theory_stats["theory_time"] += time.time() - start
            if core:
                self.theory_stats["theory_cores"] += 1
                sizes = self.theory_stats["theory_core_sizes"]
                self.theory_stats["theory_core_sizes"] = f"{sizes};{len(core)}".lstrip(";")
                return original(blocking_literals=core)
            self.theory_stats["theory_full_blocks"] += 1
            return original(blocking_literals=blocking_literals)

        solver.update_formula = update_formula
        solver._theory_wrapped = True


def theory_repairer(base):
    """``base`` with theory propagation in its rejoin-at-T SAT loop."""

    class TheoryRepairer(TheoryPropagationMixin, RejoinFilterMixin, base):
        pass

    return TheoryRepairer
