"""Sound pre-filter: cases the rejoin-at-T algorithm certainly cannot solve.

The filter reasons about *the algorithm* (its CNF, predicate value estimation
and constraint extraction), not about the original rule.  It never solves an
LP: feasibility of extracted constraints is refuted by interval propagation of
the same discrete dynamics the LP uses, which over-approximates the LP's
feasible set.  An empty interval therefore implies an infeasible LP.

Levels
------
0. Dynamics (guard only): the dynamics-only bridge tube to ``x_nom(T)`` is
   empty.  The nominal itself is a dynamics-only witness when it satisfies the
   model limits (the premise of witness transfer), so this never fires on valid
   cases; it reports an invalid nominal explicitly instead.
1. PVE + CNF: the CNF with the PVE-fixed domains is unsatisfiable (or the
   algorithm's phase initialization finds no usable literal).
2. Literal propagation: every literal that the algorithm turns into
   constraints is propagated alone through the dynamics.  Literals whose
   constraints are empty (or that the extractor rejects) are fixed to the
   opposite value; the CNF is then re-checked.  A model containing an
   infeasible literal is infeasible because the LP only intersects constraints.
3. Model enumeration (combination check, cases 0-2 leave open): partial
   models of the pruned CNF are built clause by clause; a model's constraints
   are the intersection of its literals' constraints, checked with interval
   propagation and then the exact (s, v, a) polytope reachability (jerk as
   input, ``polytope_cpp`` / ``polygon_propagation``).  No feasible model:
   refuted.  This catches literals that are feasible alone but not together,
   and also single literals that only the polytope refutes (a model containing
   such a literal fails its polytope check).

(An earlier version had a level 2b that ran the polytope on single literals
before level 3.  It gave the same verdicts on all 2197 cases and was slower;
see ``analyze_no2b.py``.)

A filtered case is one the algorithm cannot repair with rejoin at T; by witness
transfer it then cannot rejoin earlier either.
"""

import contextlib
import functools
import io
import re
import subprocess
import time

import numpy as np
import sympy as sp

from crrepairer.repairer.vp.constraints import UnsupportedVPCandidateError

# Rules whose repair uses ``_extract_intersection_constraints_manually``.
INTERSECTION_RULES = ("R_IN1", "R_IN3", "R_IN3_hand_draft", "R_IN4", "R_IN5")


class FilterReady(BaseException):
    """Stops ``repair`` right after the phase initialization."""


#: Implementation of the interval propagation: "cpp" (``interval_cpp.py``,
#: bit-identical to the Python version, much faster) or "python".
INTERVAL_IMPL = "cpp"


def propagate_intervals(
    initial, terminal, n, dt, amin, amax, jmin, jmax, vmax,
    s_bounds, v_bounds, a_lower, coupled, skip_jerk_steps=(), max_sweeps=50,
    tol=1.0e-6,
):
    """Interval propagation (see ``propagate_intervals_py``); C++ by default."""
    if INTERVAL_IMPL == "cpp":
        from connectback_demo.interval_cpp import propagate_intervals_cpp

        return propagate_intervals_cpp(initial, terminal, n, dt, amin, amax, jmin, jmax, vmax, s_bounds,
                                       v_bounds, a_lower, coupled, skip_jerk_steps, max_sweeps, tol)
    return propagate_intervals_py(initial, terminal, n, dt, amin, amax, jmin, jmax, vmax, s_bounds,
                                  v_bounds, a_lower, coupled, skip_jerk_steps, max_sweeps, tol)


def propagate_intervals_py(
    initial, terminal, n, dt, amin, amax, jmin, jmax, vmax,
    s_bounds, v_bounds, a_lower, coupled, skip_jerk_steps=(), max_sweeps=50,
    tol=1.0e-6,
):
    """Forward/backward interval propagation of the VP LP dynamics.

    State per all_states index k: ``(s_k, v_k, a_k)`` with ``a_k`` the
    acceleration of the transition k-1 -> k.  Same equations as the LP:
    ``v_k = v_{k-1} + a_k dt``, ``s_k = s_{k-1} + (v_{k-1} + v_k) dt / 2``,
    ``a_k in [amin, amax]`` and ``a_k - a_{k-1} in [jmin dt, jmax dt]`` except at
    ``skip_jerk_steps`` (rows the LP does not contain).  ``coupled[k]`` holds
    ``(c, ub)`` rows ``s_k + c v_k <= ub``.  Returns ``(feasible, L, U, k)``.
    """
    # Plain Python floats: numpy scalar indexing dominated the old runtime.
    # Stopping early (fewer sweeps, coarser tol) only skips tightenings, so
    # the result stays an outer approximation; emptiness is always exact.
    inf = float("inf")
    h = 0.5 * float(dt)
    jlo, jhi = jmin * dt, jmax * dt
    sL, sU = [-inf] * (n + 1), [inf] * (n + 1)
    vL, vU = [-inf] * (n + 1), [inf] * (n + 1)
    aL, aU = [-inf] * (n + 1), [inf] * (n + 1)
    sL[0] = sU[0] = float(initial[0])
    vL[0] = vU[0] = float(initial[1])
    aL[0] = aU[0] = float(initial[2])
    for k in range(1, n + 1):
        sL[k], sU[k] = float(s_bounds[k][0]), float(s_bounds[k][1])
        vL[k], vU[k] = max(0.0, float(v_bounds[k][0])), min(vmax, float(v_bounds[k][1]))
        aL[k], aU[k] = max(amin, float(a_lower.get(k, -inf))), amax
    if terminal is not None:
        for arrays, value in zip(((sL, sU), (vL, vU), (aL, aU)), terminal):
            if value is not None:
                arrays[0][n] = max(arrays[0][n], value[0])
                arrays[1][n] = min(arrays[1][n], value[1])
    skip = set(skip_jerk_steps)
    rows = {k: [(float(c), float(ub)) for c, ub in r if c > 0.0] for k, r in coupled.items()}
    eps = 1.0e-7

    def bad(k):
        return sL[k] > sU[k] + eps or vL[k] > vU[k] + eps or aL[k] > aU[k] + eps

    def result(feasible, k):
        L = np.array([sL, vL, aL]).T
        U = np.array([sU, vU, aU]).T
        return feasible, L, U, k

    for k in range(n + 1):
        if bad(k):
            return result(False, k)
    for _ in range(max_sweeps):
        delta = 0.0
        for k in range(1, n + 1):
            p = k - 1
            if k not in skip:
                lo, hi = aL[p] + jlo, aU[p] + jhi
                if lo > aL[k]: delta = max(delta, lo - aL[k]); aL[k] = lo
                if hi < aU[k]: delta = max(delta, aU[k] - hi); aU[k] = hi
            lo, hi = vL[p] + aL[k] * dt, vU[p] + aU[k] * dt
            if lo > vL[k]: delta = max(delta, lo - vL[k]); vL[k] = lo
            if hi < vU[k]: delta = max(delta, vU[k] - hi); vU[k] = hi
            lo, hi = sL[p] + h * (vL[p] + vL[k]), sU[p] + h * (vU[p] + vU[k])
            if lo > sL[k]: delta = max(delta, lo - sL[k]); sL[k] = lo
            if hi < sU[k]: delta = max(delta, sU[k] - hi); sU[k] = hi
            for c, ub in rows.get(k, ()):
                hi = ub - c * vL[k]
                if hi < sU[k]: delta = max(delta, sU[k] - hi); sU[k] = hi
                hi = (ub - sL[k]) / c
                if hi < vU[k]: delta = max(delta, vU[k] - hi); vU[k] = hi
            if bad(k):
                return result(False, k)
        for k in range(n, 0, -1):
            p = k - 1
            lo, hi = (vL[k] - vU[p]) / dt, (vU[k] - vL[p]) / dt
            if lo > aL[k]: delta = max(delta, lo - aL[k]); aL[k] = lo
            if hi < aU[k]: delta = max(delta, aU[k] - hi); aU[k] = hi
            lo, hi = vL[k] - aU[k] * dt, vU[k] - aL[k] * dt
            if lo > vL[p]: delta = max(delta, lo - vL[p]); vL[p] = lo
            if hi < vU[p]: delta = max(delta, vU[p] - hi); vU[p] = hi
            lo, hi = sL[k] - h * (vU[p] + vU[k]), sU[k] - h * (vL[p] + vL[k])
            if lo > sL[p]: delta = max(delta, lo - sL[p]); sL[p] = lo
            if hi < sU[p]: delta = max(delta, sU[p] - hi); sU[p] = hi
            if k not in skip:
                lo, hi = aL[k] - jhi, aU[k] - jlo
                if lo > aL[p]: delta = max(delta, lo - aL[p]); aL[p] = lo
                if hi < aU[p]: delta = max(delta, aU[p] - hi); aU[p] = hi
            if bad(k) or bad(p):
                return result(False, k if bad(k) else p)
        if delta <= tol:
            break
    return result(True, None)


@functools.lru_cache(maxsize=64)
def parse_cnf(formula):
    """Clauses of the algorithm's CNF string as frozensets of (var, sign).

    The string is a conjunction of disjunctions of (negated) variables with
    optional parentheses.  Returns None if it is not in that form.
    """
    flat = formula.replace("(", " ").replace(")", " ")
    clauses = []
    for part in flat.split("&"):
        clause = set()
        for token in part.split("|"):
            token = token.strip()
            negated = token.startswith("~")
            name = token[1:].strip() if negated else token
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name or ""):
                return None
            if name in ("True", "False"):
                return None
            clause.add((name, not negated))
        if not clause:
            return None
        clauses.append(frozenset(clause))
    return tuple(clauses)


def _dpll(clauses, assignment):
    """Tiny DPLL with unit propagation over (var, sign) clauses."""
    assignment = dict(assignment)
    while True:
        unit = None
        remaining = []
        for clause in clauses:
            if any(assignment.get(v) == s for v, s in clause):
                continue
            open_literals = [(v, s) for v, s in clause if v not in assignment]
            if not open_literals:
                return False
            if len(open_literals) == 1:
                unit = open_literals[0]
            remaining.append(open_literals)
        if not remaining:
            return True
        if unit is None:
            break
        assignment[unit[0]] = unit[1]
    var = remaining[0][0][0]
    for value in (True, False):
        if _dpll(clauses, {**assignment, var: value}):
            return True
    return False


def cnf_satisfiable(formula, fixed, unassigned=()):
    """Satisfiability of the algorithm's CNF string under fixed variables.

    Variables in ``unassigned`` must be satisfied by a partial model that
    leaves them open, i.e. both cofactors must hold: their literals are
    removed from each clause (a clause with both polarities is dropped).
    """
    clauses = parse_cnf(formula)
    if clauses is not None:
        open_vars = set(unassigned)
        reduced = []
        for clause in clauses:
            names = {v for v, _ in clause}
            if any((v, True) in clause and (v, False) in clause for v in names & open_vars):
                continue
            reduced.append(frozenset(l for l in clause if l[0] not in open_vars))
        return _dpll(reduced, {v: bool(x) for v, x in fixed.items() if v not in open_vars})
    return _cnf_satisfiable_sympy(formula, fixed, unassigned)


def _cnf_satisfiable_sympy(formula, fixed, unassigned=()):
    """Fallback for strings that are not in plain CNF form."""
    names = sorted(set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", formula)))
    symbols = {name: sp.Symbol(name) for name in names}
    expression = sp.sympify(formula, locals=symbols)
    for var in unassigned:
        if var in symbols:
            expression = sp.And(expression.subs(symbols[var], True),
                                expression.subs(symbols[var], False))
    substitution = {symbols[v]: bool(value) for v, value in fixed.items() if v in symbols}
    reduced = expression.subs(substitution)
    if reduced in (sp.true, True):
        return True
    if reduced in (sp.false, False):
        return False
    return bool(sp.satisfiable(reduced))


ENUM_MAX_CHECKS = 2000
ENUM_TIME_BUDGET = 20.0


def merge_constraints(cons_list, n):
    """Intersection of several literals' constraints ``(s_b, v_b, a_low, coupled)``.

    Proposition 3: the LP of a model intersects the constraints of its selected
    literals (per-step bounds: max of lower, min of upper; acceleration lower
    bounds: max; coupled rows: union).
    """
    inf = float("inf")
    s_b = {k: [-inf, inf] for k in range(1, n + 1)}
    v_b = {k: [-inf, inf] for k in range(1, n + 1)}
    a_low, coupled = {}, {}
    for s, v, a, c in cons_list:
        for k in range(1, n + 1):
            s_b[k][0] = max(s_b[k][0], s[k][0]); s_b[k][1] = min(s_b[k][1], s[k][1])
            v_b[k][0] = max(v_b[k][0], v[k][0]); v_b[k][1] = min(v_b[k][1], v[k][1])
        for k, x in a.items():
            a_low[k] = max(a_low.get(k, -inf), x)
        for k, rows in c.items():
            coupled.setdefault(k, []).extend(rows)
    return ({k: tuple(x) for k, x in s_b.items()}, {k: tuple(x) for k, x in v_b.items()}, a_low, coupled)


def enumerate_models(formula, fixed, info, n, feasible_fn, clock=time.time,
                     max_checks=ENUM_MAX_CHECKS, time_budget=ENUM_TIME_BUDGET):
    """Level 3: is there a partial model whose LP constraints are feasible?

    ``info[(var, sign)]`` is ``("free", None)`` (no constraints), ``("bad", None)``
    (unusable: unsupported, extraction error, or refuted alone) or
    ``("cons", (s_b, v_b, a_low, coupled))``; literals not listed are free.
    ``feasible_fn(merged_constraints)`` decides feasibility (interval
    propagation, then the exact polytope; "unknown" must count as feasible).

    Partial models are consistent literal sets that make every clause true
    (clauses with both polarities of a variable hold for any model and are
    dropped; PVE-fixed variables are applied first).  They are built clause by
    clause, free literals first; a literal set whose constraints are infeasible
    prunes all its supersets.  Every model the SAT solver can return contains
    one of the sets built here, and its LP constraints are at least as tight,
    so "no feasible set" means no model of the algorithm has a feasible LP.

    Returns ``{"status": "refuted"|"witness"|"aborted"|"not_cnf", "checks", "witness"}``.
    Budget exceeded -> "aborted" (not refuted; sound).
    """
    t0 = clock()
    clauses = parse_cnf(formula)
    if clauses is None:
        return {"status": "not_cnf", "checks": 0, "witness": ""}
    reduced = []
    for clause in clauses:
        if any(v in fixed and bool(fixed[v]) == s for v, s in clause):
            continue
        rest = [(v, s) for v, s in clause if v not in fixed]
        if any((v, not s) in rest for v, s in rest):
            continue  # tautological clause
        if not rest:
            return {"status": "refuted", "checks": 0, "witness": ""}
        reduced.append(rest)
    stats = {"checks": 0, "aborted": False, "witness": ""}
    infeasible_sets, cache = [], {}

    def kind(lit):
        return info.get(lit, ("free", None))

    def feasible(cons_lits):
        key = frozenset(cons_lits)
        if key in cache:
            return cache[key]
        if any(x <= key for x in infeasible_sets):
            return False
        if stats["checks"] >= max_checks or clock() - t0 > time_budget:
            stats["aborted"] = True
            return True
        stats["checks"] += 1
        ok = feasible_fn(merge_constraints([kind(l)[1] for l in cons_lits], n))
        cache[key] = ok
        if not ok:
            infeasible_sets.append(key)
        return ok

    def search(chosen, cons_lits):
        if stats["aborted"]:
            return True
        open_clause = next((c for c in reduced if not any(chosen.get(v) == s for v, s in c)), None)
        if open_clause is None:
            stats["witness"] = ";".join(("" if s else "~") + v for v, s in sorted(chosen.items()))
            return True
        for v, s in sorted(open_clause, key=lambda l: {"free": 0, "cons": 1, "bad": 2}[kind(l)[0]]):
            k = kind((v, s))[0]
            if k == "bad" or (v in chosen and chosen[v] != s):
                continue
            new_cons = cons_lits + ((v, s),) if k == "cons" else cons_lits
            if k == "cons" and not feasible(new_cons):
                continue
            if search({**chosen, v: s}, new_cons):
                return True
        return False

    found = search({}, ())
    status = "aborted" if stats["aborted"] else ("witness" if found else "refuted")
    return {"status": status, "checks": stats["checks"], "witness": stats["witness"] if status == "witness" else "",
            "infeasible_sets": list(infeasible_sets)}


def enumerate_models_lazy(formula, fixed, is_selected, classify, n, feasible_fn, infeasible_sets=(),
                          clock=time.time, max_checks=ENUM_MAX_CHECKS, time_budget=ENUM_TIME_BUDGET):
    """Level 3 with literals classified on demand (same search as ``enumerate_models``).

    ``is_selected((var, sign))`` tells cheaply whether the algorithm extracts
    constraints for a literal (if not, it is free); ``classify(var, value)``
    extracts them and returns ``(kind, constraints, status)`` with kind
    "free", "bad" or "cons".  Free literals are tried first, the others in a
    fixed order; only the literals the search reaches are classified.
    ``infeasible_sets`` are literal sets already known to be infeasible
    (their supersets are pruned).  The verdict is that of ``enumerate_models``
    with every literal classified: the search explores the same choices.
    """
    t0 = clock()
    clauses = parse_cnf(formula)
    if clauses is None:
        return {"status": "not_cnf", "checks": 0, "witness": "", "infeasible_sets": []}
    reduced = []
    for clause in clauses:
        if any(v in fixed and bool(fixed[v]) == s for v, s in clause):
            continue
        rest = [(v, s) for v, s in clause if v not in fixed]
        if any((v, not s) in rest for v, s in rest):
            continue  # tautological clause
        if not rest:
            return {"status": "refuted", "checks": 0, "witness": "", "infeasible_sets": []}
        reduced.append(sorted(rest))
    stats = {"checks": 0, "aborted": False, "witness": ""}
    infeasible, cache = [frozenset(x) for x in infeasible_sets], {}

    def kind(lit):
        if not is_selected(lit):
            return "free", None
        k, cons, _ = classify(lit[0], int(lit[1]))
        return k, cons

    def feasible(cons_lits):
        key = frozenset(cons_lits)
        if key in cache:
            return cache[key]
        if any(x <= key for x in infeasible):
            return False
        if stats["checks"] >= max_checks or clock() - t0 > time_budget:
            stats["aborted"] = True
            return True
        stats["checks"] += 1
        ok = feasible_fn(merge_constraints([kind(l)[1] for l in cons_lits], n))
        cache[key] = ok
        if not ok:
            infeasible.append(key)
        return ok

    def search(chosen, cons_lits):
        if stats["aborted"]:
            return True
        open_clause = next((c for c in reduced if not any(chosen.get(v) == s for v, s in c)), None)
        if open_clause is None:
            stats["witness"] = ";".join(("" if s else "~") + v for v, s in sorted(chosen.items()))
            return True
        for v, s in sorted(open_clause, key=lambda l: 1 if is_selected(l) else 0):
            if v in chosen and chosen[v] != s:
                continue
            k = kind((v, s))[0]
            if k == "bad":
                continue
            new_cons = cons_lits + ((v, s),) if k == "cons" else cons_lits
            if k == "cons" and not feasible(new_cons):
                continue
            if search({**chosen, v: s}, new_cons):
                return True
        return False

    found = search({}, ())
    status = "aborted" if stats["aborted"] else ("witness" if found else "refuted")
    return {"status": status, "checks": stats["checks"], "witness": stats["witness"] if status == "witness" else "",
            "infeasible_sets": list(infeasible)}


class RejoinFilterMixin:
    """Adds ``rejoin_filter`` to :class:`RejoinVPTrajectoryRepairer`."""

    #: Polytope used by level 3: "cpp" (default; ``cpp/polytope_reach.cpp``)
    #: or "python".  If the C++ library cannot be built or loaded, the Python
    #: version is used.
    filter_polytope_impl = "cpp"
    #: Level 3: model enumeration on the pruned CNF (``enumerate_models``),
    #: only for cases levels 0-2 do not filter.
    filter_model_enumeration = True
    #: Highest level run (1, 2 or 3; level 0 always runs).  For the per-level
    #: ablation (``analyze_layers.py``); the method uses 3.
    filter_max_level = 3
    #: Level 3 uses the polytope after the interval propagation of a literal
    #: set.  False: interval propagation only (ablation, 9.14).
    filter_l3_polytope = True
    #: Extract literal constraints on demand: level 3 first, level 2 completed
    #: only for refuted cases (same verdicts and levels, see
    #: ``_rejoin_filter_decide``).  False: eager order (level 2 over every
    #: literal, then level 3).
    filter_lazy_literals = True
    #: After the lazy search has refuted a case, complete level 2 in the eager
    #: order only to report the same level and unusable literals as the eager
    #: order (9.15).  The verdict does not depend on it.  Off by default
    #: (9.20, ~3-5 ms per refuted case): a case refuted by the interval search
    #: is then reported as ``23_interval_search`` (level 2 or 3, not told
    #: apart) and only the unusable literals the search met are listed.
    filter_complete_level2 = False
    #: Vertex cap of the level-3 polytope (C++) per rule set, a parameter of
    #: each rule (9.20): a polytope that grows beyond it gives up as
    #: "unknown", which counts as feasible, so verdicts stay sound.  The
    #: infeasible polytopes are small, the feasible ones grow over the
    #: horizon.  Chosen on the RG polytope calls of the layered sample: RG1
    #: 300 (speed over completeness: of the RG1 verdicts that need the
    #: polytope, up to 478 vertices, a few are given up); RG2, RG3 and RG1+RG3
    #: 100 (no verdict that needs the polytope there).  Rule sets not listed
    #: (IN) have no cap.  ``None``: no cap for any rule.
    filter_polytope_vertex_caps = {("R_G1",): 300, ("R_G1", "R_G3"): 100, ("R_G2",): 100, ("R_G3",): 100}

    def _polytope_vertex_cap(self):
        caps = self.filter_polytope_vertex_caps
        if not caps:
            return None
        return caps.get(tuple(sorted(str(r) for r in self.config.repair.rules)))

    def _polytope_check(self, initial, terminal, n, dt, jmin, jmax, a_b, s_b, v_b, coupled):
        """Returns ``(feasible, vertices, impl)``; "unknown" counts as feasible."""
        if self.filter_polytope_impl == "cpp":
            try:
                from connectback_demo.polytope_cpp import polytope_feasible_cpp

                ok, _, vertices = polytope_feasible_cpp(initial, terminal, n, dt, jmin, jmax, a_b, s_b, v_b,
                                                        coupled, skip_jerk_steps=(2,),
                                                        max_vertices=self._polytope_vertex_cap())
                return ok, vertices, "cpp"
            except (OSError, subprocess.CalledProcessError) as exc:  # no compiler / qhull: fall back
                self._polytope_cpp_error = repr(exc)
                self.filter_polytope_impl = "python"
        from connectback_demo.polygon_propagation import polytope_feasible

        try:
            ok, _, vertices = polytope_feasible(initial, terminal, n, dt, jmin, jmax, a_b, s_b, v_b, coupled,
                                                skip_jerk_steps=(2,), max_vertices=600, time_budget=5.0,
                                                template=True)
        except MemoryError:
            ok, vertices = True, -1
        return ok, vertices, "python"

    def _begin_vp_repair_phase(self, repair_mode):
        available = super()._begin_vp_repair_phase(repair_mode)
        if getattr(self, "_filter_capture", False):
            self._filter_phase_available = available
            raise FilterReady()
        return available

    def _literal_selected(self, prop, literal):
        """Whether the algorithm extracts constraints for ``literal`` (cheap)."""
        original = prop.alphabet
        prop.alphabet = literal
        try:
            self._assign_proposition([prop], [literal])
            return bool(self._sel_prop)
        finally:
            prop.alphabet = original

    def _literal_constraints(self, prop, literal, context):
        """Constraints the algorithm extracts for one literal (LP indices)."""
        original = prop.alphabet
        original_model = getattr(self, "_model", None)
        prop.alphabet = literal
        # The anchor refinement (K_i) is skipped when no SAT model exists and
        # falls back to all anchors.  It does not depend on the other literals'
        # values, so any non-empty model reproduces the algorithm's anchors.
        self._model = [literal]
        try:
            self._assign_proposition([prop], [literal])
            if not self._sel_prop:
                return "free", None
            all_states, lanelet_clcs, trajectory_clcs, ref_path, cl_before = context
            caps = {}
            if any(rule in self.config.repair.rules for rule in INTERSECTION_RULES):
                # Same extraction and trajectory caps as the repair (IN rules).
                (s_min, s_max, v_min, v_max, caps["trajectory_s_min_cap"],
                 caps["trajectory_s_max_cap"]) = self._extract_intersection_constraints_manually(
                    all_states, lanelet_clcs, trajectory_clcs, cl_before, ref_path)
            else:
                s_min, s_max, v_min, v_max = self._extract_interstate_constraints_manually(
                    all_states, lanelet_clcs, trajectory_clcs)
            est = self._convert_lanelet_constraints_to_trajectory_constraints(
                s_min, s_max, v_min, v_max, all_states, ref_path, lanelet_clcs,
                trajectory_clcs, cl_before, apply_curvature_limits=False, **caps)
            return "constrained", (
                [np.asarray(x, dtype=float) for x in est],
                tuple(getattr(self, "_vp_coupled_sv_upper_constraints", ())),
                dict(getattr(self, "_vp_step_acceleration_lower_constraints", {})),
            )
        except UnsupportedVPCandidateError:
            return "unsupported", None
        except Exception as exc:  # the algorithm fails this model too
            return f"error:{type(exc).__name__}", None
        finally:
            prop.alphabet = original
            self._model = original_model

    def rejoin_filter(self):
        """Run levels 0-3 for rejoin at T.  Requires ``set_rejoin(T, 0)``."""
        result = {"filtered": False, "level": "", "literals_checked": 0,
                  "literals_pruned": 0, "pruned": ""}
        self._filter_capture = True
        start = time.time()
        cpu = time.process_time()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                self.repair(check_flag=False)
        except FilterReady:
            pass
        finally:
            self._filter_capture = False
        result["setup_time"] = time.time() - start
        result["setup_cpu"] = time.process_time() - cpu
        cpu = time.process_time()
        result = self._rejoin_filter_decide(result)
        result["filter_cpu"] = time.process_time() - cpu
        return result

    def _rejoin_filter_decide(self, result):
        """Levels 0-3 on the state right after the phase initialization.

        Also leaves ``_filter_bad_values`` (var -> unusable literal values) and
        ``_filter_infeasible_sets`` (level-3 literal sets whose constraints
        are infeasible together) on the repairer, for the embedded use
        (``embedded_filter.py``).
        """
        self._filter_bad_values, self._filter_infeasible_sets = {}, []
        start = time.time()
        # Per-level process CPU time (seconds): cpu_ctx (shared context: CLCS,
        # bridge boxes), cpu_l0..cpu_l3, of which cpu_l2_extract (constraint
        # extraction of the literals) and cpu_l3_poly (polytope).
        clock = {"t": time.process_time()}

        def lap(name):
            now = time.process_time()
            result[name] = result.get(name, 0.0) + now - clock["t"]
            clock["t"] = now

        with contextlib.redirect_stdout(io.StringIO()):
            all_states = self._get_states_with_initial()
            lanelet_clcs, dt = self._get_lanelet_clcs_and_dt()
            trajectory_clcs, ref_path = self._get_shared_trajectory_clcs(all_states)
            cl_before = self._convert_states_to_clcs(all_states, lanelet_clcs)
            context = (all_states, lanelet_clcs, trajectory_clcs, ref_path, cl_before)
            n = len(all_states) - 1
            amin, amax, jmin, jmax = self._get_longitudinal_planning_limits()
            vmax = float(self.config.vehicle.qp_veh_config.v_lon_max)
            boxes = self._get_bridge_reachability_boxes(all_states, trajectory_clcs, dt)
            s0, v0, a0 = self._get_velocity_planning_current_conditions(
                all_states, trajectory_clcs)
            s_hat = self._build_reference_longitudinal_positions(all_states, trajectory_clcs)
            v_T = max(0.0, float(all_states[-1].velocity))
            terminal = ((s_hat[-1], s_hat[-1]), (v_T, v_T), None)
            lap("cpu_ctx")

            def check(s_b, v_b, a_low, coupled):
                return propagate_intervals(
                    (s0, v0, a0), terminal, n, dt, amin, amax, jmin, jmax, vmax,
                    s_b, v_b, a_low, coupled, skip_jerk_steps=(2,))

            # Level 0 (guard): an empty bridge box (no dynamics-only bridge).
            # A dynamics-only interval propagation was also run here; the
            # nominal is a dynamics-only witness whenever it satisfies the model
            # limits, so it never fired on any case of the 7 data sets (9.20)
            # and cost ~1.4 ms per case.  Dropping a refutation check is sound.
            lap("cpu_l0")
            if len(boxes.empty_steps):
                result.update(filtered=True, level="0_dynamics")
                result["filter_time"] = time.time() - start
                return result
            # Level 1: PVE domains + CNF.  The SAT solver's domains, not the
            # repairer's copy: the once-time expansion removes the domains of
            # the expanded parents (SATSolver.add_once_time_selectors), and the
            # repair's search uses what is left.
            domains = dict(self.sat_solver.domain_dict or {})
            result["expanded_parent_domains"] = ";".join(
                f"{v}={sorted(d)}" for v, d in sorted((getattr(self, "domain_dict", {}) or {}).items())
                if v not in domains)
            fixed = {v: next(iter(d)) for v, d in domains.items() if len(d) == 1}
            pve_fixed = dict(fixed)
            formula = self.sat_solver.formula
            if not getattr(self, "_filter_phase_available", True) or not cnf_satisfiable(formula, fixed):
                lap("cpu_l1")
                result.update(filtered=True, level="1_pve_cnf")
                result["filter_time"] = time.time() - start
                return result
            lap("cpu_l1")
            if self.filter_max_level < 2:
                result["filter_time"] = time.time() - start
                return result
            # Levels 2 and 3.  A literal's constraints are extracted on demand
            # (``classify``).  Lazy order (default, ``filter_lazy_literals``):
            # level 3 runs first, extracting only the literals its search
            # reaches, with interval propagation alone (phase A) and then with
            # the polytope (phase B).  This gives the verdicts and levels of
            # the eager order (level 2 over every literal, then level 3):
            # - a literal set that passes level 3 avoids the unusable literals
            #   and satisfies the CNF, so level 2 cannot refute that case;
            # - a refuted case completes level 2 exactly as the eager order
            #   does (same literal order and early exit), which decides its
            #   level and reports the same unusable literals.
            nodes = {p.alphabet[-1]: p for p in self.rule_monitor.proposition_nodes if p is not None}
            variables = sorted(set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", formula)))
            literal_info = {}  # (var, bool) -> (kind "free"/"bad"/"cons", constraints, status)
            selected = {}      # (var, bool) -> the algorithm extracts constraints for it
            deferred = []      # box-feasible constrained literals (validation only)
            lp_status = {}     # validation only

            def is_selected(lit):
                if lit not in selected:
                    var, sign = lit
                    selected[lit] = (var not in fixed and var in nodes
                                     and self._literal_selected(nodes[var], var if sign else f"~{var}"))
                return selected[lit]

            def classify(var, value):
                key = (var, bool(value))
                if key in literal_info:
                    return literal_info[key]
                if var in fixed or var not in nodes:
                    literal_info[key] = ("free", None, "free")
                    return literal_info[key]
                literal = var if value else f"~{var}"
                t_extract = time.process_time()
                status, constraints = self._literal_constraints(nodes[var], literal, context)
                result["cpu_l2_extract"] = result.get("cpu_l2_extract", 0.0) + time.process_time() - t_extract
                if status == "free":
                    info = ("free", None, status)
                elif status != "constrained":
                    info = ("bad", None, status)
                else:
                    est, coupled_rows, step_lower = constraints
                    s_b = {t + 1: (est[0][t], est[1][t]) for t in range(n)}
                    v_b = {t + 1: (est[2][t], est[3][t]) for t in range(n)}
                    a_low = {int(t) + 1: float(b) for t, b in step_lower.items()}
                    coupled = {}
                    for t, c, ub in coupled_rows:
                        coupled.setdefault(int(t) + 1, []).append((float(c), float(ub)))
                    cons = (s_b, v_b, a_low, coupled)
                    ok, L, U, _ = check(*cons)
                    if getattr(self, "filter_validate_lp", False):
                        # Validation only (not part of the method): exact LP
                        # with the same constraints.
                        from connectback_demo.analyze_propagation_gap import own_lp

                        lp_status[literal] = own_lp((s0, v0, a0), n, dt, amin, amax, jmin, jmax, vmax,
                                                    s_b, v_b, a_low, coupled, terminal)["status"]
                    if ok:
                        info = ("cons", cons, status)
                        deferred.append((var, value, literal, L, U, coupled))
                    else:
                        info = ("bad", None, status)
                literal_info[key] = info
                return info

            def level2():
                """Level 2 in the eager order: (refuted, pruned, bad_values, literals checked)."""
                pruned, bad_values, checked = [], {}, 0

                def state():
                    fx, both = dict(fixed), []
                    for var, vals in bad_values.items():
                        if len(vals) == 1:
                            fx[var] = 1 - next(iter(vals))
                        elif len(vals) == 2:
                            both.append(var)
                    return fx, both

                for var in variables:
                    if var in fixed or var not in nodes:
                        continue
                    for literal, value in ((var, 1), (f"~{var}", 0)):
                        kind, _, status = classify(var, value)
                        if status == "free":
                            continue
                        checked += 1
                        if kind == "bad":
                            pruned.append(f"{literal}:{status}")
                            bad_values.setdefault(var, set()).add(value)
                    if var in bad_values:
                        fx, both = state()
                        if not cnf_satisfiable(formula, fx, unassigned=both):
                            break  # already refuted; skip the remaining literals
                fx, both = state()
                return not cnf_satisfiable(formula, fx, unassigned=both), pruned, bad_values, checked

            def known_bad():
                bad = {}
                for (var, sign), (kind, _, _) in literal_info.items():
                    if kind == "bad":
                        bad.setdefault(var, set()).add(int(sign))
                return bad

            poly = {"runs": 0, "unknown": 0, "time": 0.0, "empty": 0, "iv_empty": 0, "checks": 0}

            def make_feasible(use_polytope):
                def feasible_fn(merged):
                    poly["checks"] += 1
                    ok, L, U, _ = check(*merged)
                    if not ok:
                        poly["iv_empty"] += 1
                        return False
                    if not use_polytope:
                        return True
                    a_b = {k: (float(L[k][2]), float(U[k][2])) for k in range(1, n + 1)}
                    s_bx = {k: (float(L[k][0]), float(U[k][0])) for k in range(1, n + 1)}
                    v_bx = {k: (float(L[k][1]), float(U[k][1])) for k in range(1, n + 1)}
                    t1 = time.time()
                    c1 = time.process_time()
                    poly_ok, vertices, impl = self._polytope_check((s0, v0, a0), terminal, n, dt, jmin, jmax,
                                                                   a_b, s_bx, v_bx, merged[3])
                    poly["runs"] += 1
                    poly["unknown"] += int(vertices < 0)
                    poly["empty"] += int(not poly_ok)
                    poly["time"] += time.time() - t1
                    result["cpu_l3_poly"] = result.get("cpu_l3_poly", 0.0) + time.process_time() - c1
                    poly["impl"] = impl
                    return poly_ok
                return feasible_fn

            def search(use_polytope, infeasible=()):
                return enumerate_models_lazy(formula, pve_fixed, is_selected, classify, n,
                                             make_feasible(use_polytope), infeasible_sets=infeasible)

            def record_enum(enum, t0):
                self._filter_infeasible_sets = enum.get("infeasible_sets", [])
                result.update(enum_status=enum["status"], enum_checks=poly["checks"],
                              enum_witness=enum["witness"], enum_time=time.time() - t0,
                              polytope_runs=poly["runs"], polytope_unknown=poly["unknown"],
                              polytope_empty=poly["empty"], interval_empty=poly["iv_empty"],
                              polytope_time=poly["time"], polytope_impl=poly.get("impl", ""))

            def record_known():
                """Unusable literals met so far (without completing level 2)."""
                bad = known_bad()
                self._filter_bad_values = bad
                pruned = [f"{v if s else '~' + v}:{literal_info[(v, bool(s))][2]}"
                          for v in variables for s in (1, 0) if s in bad.get(v, ())]
                result["literals_checked"] = sum(1 for _, _, st in literal_info.values() if st != "free")
                result["literals_pruned"] = len(pruned)
                result["pruned"] = ";".join(pruned)

            def finish_level2(l2):
                refuted2, pruned, bad_values, checked = l2
                self._filter_bad_values = {v: set(s) for v, s in bad_values.items()}
                result["literals_checked"] = checked
                result["literals_pruned"] = len(pruned)
                result["pruned"] = ";".join(pruned)
                return refuted2

            level3_on = self.filter_model_enumeration and self.filter_max_level >= 3
            lazy = (level3_on and getattr(self, "filter_lazy_literals", True)
                    and not getattr(self, "filter_validate_lp", False)
                    and not getattr(self, "filter_polytope_validate_all", False))
            done = False
            if lazy:
                t0 = time.time()
                enum_a = search(False)                      # phase A: interval propagation only
                if enum_a["status"] == "refuted":
                    lap("cpu_l3")
                    if not self.filter_complete_level2:
                        record_enum(enum_a, t0)
                        record_known()
                        result.update(filtered=True, level="23_interval_search")
                    else:
                        refuted2 = finish_level2(level2())  # same level and literals as the eager order
                        lap("cpu_l2")
                        if refuted2:
                            result.update(filtered=True, level="2_literal_propagation")
                        else:
                            record_enum(enum_a, t0)
                            result.update(filtered=True, level="3_model_enumeration")
                    done = True
                elif enum_a["status"] == "witness":
                    enum = enum_a
                    if self.filter_l3_polytope:             # phase B: with the polytope
                        enum = search(True, enum_a.get("infeasible_sets", []))
                    lap("cpu_l3")
                    if enum["status"] == "refuted":
                        if self.filter_complete_level2:
                            finish_level2(level2())
                            lap("cpu_l2")
                        else:
                            record_known()
                        record_enum(enum, t0)
                        result.update(filtered=True, level="3_model_enumeration")
                    else:
                        record_enum(enum, t0)
                        record_known()
                    done = True
                # "aborted"/"not_cnf": fall back to the eager order.
            if not done:
                refuted2 = finish_level2(level2())
                if getattr(self, "filter_polytope_validate_all", False):
                    # Validation only: polytope verdict of every box-feasible
                    # literal (no gating) next to the exact LP status.
                    checks = []
                    for var, value, literal, L, U, coupled in deferred:
                        a_b = {k: (float(L[k][2]), float(U[k][2])) for k in range(1, n + 1)}
                        s_bx = {k: (float(L[k][0]), float(U[k][0])) for k in range(1, n + 1)}
                        v_bx = {k: (float(L[k][1]), float(U[k][1])) for k in range(1, n + 1)}
                        t0 = time.time()
                        ok_all, verts_all, impl_all = self._polytope_check(
                            (s0, v0, a0), terminal, n, dt, jmin, jmax, a_b, s_bx, v_bx, coupled)
                        verdict = "unknown" if verts_all < 0 else ("nonempty" if ok_all else "empty")
                        checks.append(f"{literal}:poly={verdict}:lp={lp_status.get(literal, '')}"
                                      f":ms={1000 * (time.time() - t0):.2f}:impl={impl_all}")
                    result["poly_check"] = ";".join(checks)
                if lp_status:
                    bad_literals = {p.split(":")[0] for p in result["pruned"].split(";") if p}
                    result["lp_check"] = ";".join(
                        f"{lit}:lp={lp}:filter={'empty' if lit in bad_literals else 'nonempty'}"
                        for lit, lp in lp_status.items())
                lap("cpu_l2")
                if refuted2:
                    result.update(filtered=True, level="2_literal_propagation")
                elif level3_on:
                    # Level 3.  Every literal of the non-fixed proposition
                    # variables has been classified by level 2.
                    t0 = time.time()
                    enum = search(self.filter_l3_polytope)
                    record_enum(enum, t0)
                    lap("cpu_l3")
                    if enum["status"] == "refuted":
                        result.update(filtered=True, level="3_model_enumeration")
        result["filter_time"] = time.time() - start
        return result


def preload_native_libraries():
    """Load the C++ libraries of levels 2-3 now instead of in the first call.

    Importing ``interval_cpp`` and loading both shared libraries costs ~2-3 ms
    per process; done lazily, it fell into the first filter call of every
    case.  Every other module of the repair is imported before the repair
    runs (and an online shield loads them once at start-up), so the filter's
    libraries are loaded with this module.  Results are unchanged.
    """
    if INTERVAL_IMPL == "cpp":
        from connectback_demo import interval_cpp

        interval_cpp._load()  # on failure the Python version is used, as before
    try:
        from connectback_demo import polytope_cpp

        polytope_cpp._load()
    except (OSError, subprocess.CalledProcessError):
        pass  # ``_polytope_check`` meets the same error and falls back to Python


preload_native_libraries()
