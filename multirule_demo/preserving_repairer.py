"""VP repairer that repairs a target rule while preserving Sat(xi_0).

Methods (``method`` argument):
  target    : the paper's repairer, target rule only (no preservation).
  gentest   : generate-and-test; a SAT candidate is accepted only if the full
              monitor confirms Sat(xi_0) on the result, otherwise it is blocked.
  cegar     : gentest plus constraints added at violated steps: when a
              preserved rule fails at a step, a constraint sufficient for that
              step is added (R_G2: no abrupt braking; R_G1: safe-distance
              chord row) and the same candidate is re-solved (up to
              ``cegar_rounds``).
  residual_eager : exemption check + reduced constraints added to the LP
              before solving; at undecided steps only one disjunct is kept.
  residual  : proposed; the reduced constraints of decided steps are added
              before solving as linear rows, undecided steps are left to the
              monitor and get a constraint (as in ``cegar``) only where a
              violation appears; final monitor check as safety net.

Reduced constraints exist for R_G2 (deceleration candidates), R_G1 (both
directions) and R_G3 (acceleration; exempt under deceleration).  Rules found
exempt for the current direction get no rows.
"""
import time
from contextlib import contextmanager

import numpy as np
from scipy.sparse import csr_matrix, issparse, vstack as sparse_vstack

import crrepairer.repairer.vp.optimization as vp_optimization
from crrepairer.repairer.vp_repairer import VPTrajectoryRepairer

from multirule_demo.common import rule_traces, first_violation
from multirule_demo.preservation import (
    accel_rows_to_generic,
    acceleration_rows,
    g1_residual,
    g2_residual,
    g3_residual,
    polarity_classification,
    speed_limit_predicates,
    sv_rows_to_generic,
    v_rows_to_generic,
)

MODES = ("deceleration", "acceleration")


@contextmanager
def extra_lp_rows(rows):
    """Append rows ``sum(coef * x[col]) <= rhs`` to every ``linprog`` call of
    the VP LP (both the deceleration LP and the two-stage acceleration LP; in
    both, x starts with [s_0..s_{T-1}, v_0..v_{T-1}])."""
    original = vp_optimization.linprog

    def wrapped(c, A_ub=None, b_ub=None, **kw):
        if rows:
            n_x = len(c)
            data, ri, ci, rhs = [], [], [], []
            for i, (coefs, r) in enumerate(rows):
                for col, val in coefs.items():
                    data.append(val); ri.append(i); ci.append(col)
                rhs.append(r)
            extra = csr_matrix((data, (ri, ci)), shape=(len(rows), n_x))
            if A_ub is None or (not issparse(A_ub) and len(A_ub) == 0):
                A_ub, b_ub = extra, np.asarray(rhs)
            elif issparse(A_ub):
                A_ub = sparse_vstack([A_ub, extra], format="csr")
                b_ub = np.concatenate([np.asarray(b_ub, float), rhs])
            else:
                A_ub = np.vstack([np.asarray(A_ub, float), extra.toarray()])
                b_ub = np.concatenate([np.asarray(b_ub, float), rhs])
        return original(c, A_ub=A_ub, b_ub=b_ub, **kw)

    vp_optimization.linprog = wrapped
    try:
        yield
    finally:
        vp_optimization.linprog = original


class PreservingVPRepairer(VPTrajectoryRepairer):
    def __init__(self, rule_monitor, ego_vehicle, config, *, audit_monitor, guard_rules,
                 method="residual", cegar_rounds=8, a_abrupt=-2.0, margin=0.02, g2_geometry=None,
                 leader_set=False):
        super().__init__(rule_monitor, ego_vehicle, config)
        # per-step xi0 geometry precomputed with the monitor (Xi0Geometry); None = compute on demand
        self._g2_geometry = g2_geometry
        # undecided preceding vehicle: one row for every possible leader instead of
        # leaving the step to the monitor
        self._leader_set = leader_set
        self._audit_mon = audit_monitor
        self._guard_rules = list(guard_rules)
        self._method = method
        self._cegar_rounds = cegar_rounds
        self._a_abrupt = a_abrupt
        self._margin = margin
        self._cuts = {"acc": {}, "sv": {}, "v": {}}
        self._last_kw = None
        self._limit_preds = speed_limit_predicates(audit_monitor) if "R_G3" in self._guard_rules else []
        self.stats = {
            "lp_solves": 0, "lp_infeasible": 0, "audits": 0, "audit_time": 0.0,
            "residual_time": 0.0, "guard_rejections": 0, "cegar_rounds": 0,
            "convex_fallbacks": 0, "convex_fallback_success": 0,
            "residual_stats": [], "polarity": {}, "modes_tried": [],
            "last_objective": None,
        }
        # exemption check per direction; the stats keys keep their historical
        # names ("polarity", "free" = exempt, "endangered" = non-exempt)
        for mode in MODES:
            pol = polarity_classification(self._guard_rules, mode)
            self.stats["polarity"][mode] = {
                "free": [r for r, (free, _) in pol.items() if free],
                "endangered": {r: lits for r, (free, lits) in pol.items() if not free},
            }

    def _endangered(self, mode):
        return self.stats["polarity"][mode]["endangered"]

    # -- LP: inject preservation rows ---------------------------------------
    def _g2_lazy_rows(self, kw, times):
        """R_G2 reduced constraint at the given absolute times only (residual_lazy)."""
        T = len(kw["s_hat"])
        coupled = getattr(self, "_vp_coupled_sv_upper_constraints", ()) or ()
        lead = self.rule_monitor.other_id
        if isinstance(lead, (list, tuple)):
            lead = lead[0] if lead else None
        t0 = time.time()
        res = g2_residual(self._audit_mon.world, self.ego_vehicle.obstacle_id, self.tc, kw,
                          self._a_abrupt, self._margin,
                          forced_safe_steps={int(k) for k, _c, _ub in coupled},
                          forced_safe_lead=lead, only_times=set(times), geometry=self._g2_geometry,
                          leader_set=self._leader_set)
        self.stats["residual_time"] += time.time() - t0
        self.stats.setdefault("lazy_g2_steps", 0)
        self.stats["lazy_g2_steps"] += len(res.steps)
        return res.bounds_by_time(eager_undecided=False), T

    def _abrupt_times(self, kw, sol):
        """Absolute times at which the LP solution brakes abruptly (same finite
        differences as the repaired states, see ``acceleration_rows``)."""
        v = np.asarray(sol["v"], float)
        T, dt = len(v), float(kw["dt"])
        out = []
        for k in range(T):
            if T < 2:
                break
            a = (v[k + 1] - v[k]) / dt if k <= T - 2 else (v[T - 1] - v[T - 2]) / dt
            if a < self._a_abrupt + self._margin:
                out.append(int(self.tc) + k + 1)
        return out

    def _solve_lazy(self, kw, mode, rows, chord_rows, pairs):
        """residual_lazy: solve without R_G2 rows; R_G2 can only fail where the
        solution brakes abruptly, so compute its reduced constraint only at those
        times, add the rows and re-solve until no new abrupt step appears."""
        g2_on = "R_G2" in self._endangered(mode) and mode == "deceleration"
        done, g2_bounds = set(), {}
        while True:
            acc = acceleration_rows(g2_bounds, self.tc, len(kw["s_hat"]), float(kw["dt"]))
            extra = accel_rows_to_generic(acc, len(kw["s_hat"]))
            sol = self._solve_with_rows(kw, rows + extra, chord_rows, pairs)
            if not g2_on:
                return sol
            new = [t for t in self._abrupt_times(kw, sol) if t not in done]
            if not new:
                return sol
            done.update(new)
            bounds, _ = self._g2_lazy_rows(kw, new)
            if not bounds:
                return sol
            g2_bounds.update(bounds)
            self.stats.setdefault("lazy_resolves", 0)
            self.stats["lazy_resolves"] += 1

    def _solve_tangent_lp(self, kw, rows, pairs, margin_s=0.05, max_iter=12, tol=1e-6):
        """Exact safe-distance constraints solved by LPs only (Kelley cutting planes).

        Each pair encodes  s_k - s_hat_k + q(v_k) <= dist_nom - margin  with q convex in
        v (q(v) = v^2 / (2|a_ego|) + t_react v - v_lead^2 / (2|a_lead|)).  A tangent of q
        lies below q, so replacing q by tangents gives a *relaxation* (outer
        approximation), and the rows stay linear:  s_k + q'(v0) v_k <= ub.
          - relaxation infeasible  => the exact problem is infeasible (certificate);
          - LP solution satisfies every exact constraint => it is an exact solution,
            and optimal for the exact problem because the relaxation is weaker;
          - otherwise add the tangent at the violating v_k and solve again.
        Returns (solution or None, certified)."""
        T = len(kw["s_hat"])
        s_hat = np.asarray(kw["s_hat"], float)
        v_hat = np.asarray(kw["v_hat"], float)

        def q(v, v_lead, a_l, a_e, t_r):
            return v * v / (2 * abs(a_e)) + t_r * v - v_lead * v_lead / (2 * abs(a_l))

        points = [[float(v_hat[k])] for (k, *_rest) in pairs]
        self.stats.setdefault("tangent_lp_solves", 0)
        for _ in range(max_iter):
            tangents = []
            for (k, dist_nom, v_lead, a_l, a_e, t_r), pts in zip(pairs, points):
                for v0 in pts:
                    slope = v0 / abs(a_e) + t_r
                    ub = dist_nom - margin_s + s_hat[k] - q(v0, v_lead, a_l, a_e, t_r) + slope * v0
                    tangents.append((k, float(slope), float(ub)))
            self.stats["lp_solves"] += 1
            self.stats["tangent_lp_solves"] += 1
            try:
                with extra_lp_rows(rows + sv_rows_to_generic(tangents, T)):
                    sol = super()._solve_velocity_planning_lp(**kw)
            except Exception:
                return None, True
            s, v = np.asarray(sol["s"], float), np.asarray(sol["v"], float)
            violated = False
            for (k, dist_nom, v_lead, a_l, a_e, t_r), pts in zip(pairs, points):
                if s[k] - s_hat[k] + q(v[k], v_lead, a_l, a_e, t_r) > dist_nom - margin_s + tol:
                    pts.append(float(v[k]))
                    violated = True
            if not violated:
                return sol, False
        return None, False

    def _solve_with_rows(self, kw, rows, chord_rows, pairs):
        self.stats["lp_solves"] += 1
        try:
            with extra_lp_rows(rows + chord_rows):
                sol = super()._solve_velocity_planning_lp(**kw)
        except Exception:
            self.stats["lp_infeasible"] += 1
            if not pairs or self._method == "cegar":
                raise
            self.stats["convex_fallbacks"] += 1
            sol, certified = self._solve_tangent_lp(kw, rows, pairs)
            if sol is None:
                raise RuntimeError("LP failed: reduced constraints infeasible (tangent outer approximation)"
                                   if certified else "LP failed: tangent cuts did not converge")
            self.stats["convex_fallback_success"] += 1
        return sol

    def _residual_rows(self, kw, mode):
        """Return (linear rows, exact safe-distance pairs); the chord rows of the
        pairs are included in the linear rows."""
        T = len(kw["s_hat"])
        rows, pairs = [], []
        eager_all = self._method == "residual_eager"
        chord_rows = []
        world, ego_id = self._audit_mon.world, self.ego_vehicle.obstacle_id
        t0 = time.time()
        st = {"mode": mode}
        if "R_G2" in self._endangered(mode) and mode == "deceleration" \
                and self._method != "residual_lazy":
            coupled = getattr(self, "_vp_coupled_sv_upper_constraints", ()) or ()
            lead = self.rule_monitor.other_id
            if isinstance(lead, (list, tuple)):
                lead = lead[0] if lead else None
            res = g2_residual(world, ego_id, self.tc, kw, self._a_abrupt, self._margin,
                              forced_safe_steps={int(k) for k, _c, _ub in coupled},
                              forced_safe_lead=lead, geometry=self._g2_geometry,
                              leader_set=self._leader_set)
            st["R_G2"] = res.stats()
            rows += accel_rows_to_generic(
                acceleration_rows(res.bounds_by_time(eager_undecided=eager_all), self.tc, T, float(kw["dt"])), T)
        if "R_G1" in self._endangered(mode):
            res = g1_residual(world, ego_id, self.tc, kw, mode)
            st["R_G1"] = res.stats()
            chord_rows += sv_rows_to_generic(res.rows(eager_undecided=eager_all), T)
            pairs += res.pairs(eager_undecided=eager_all)
        if "R_G3" in self._endangered(mode) and self._limit_preds:
            res = g3_residual(world, ego_id, self.tc, kw, mode, self._limit_preds)
            st["R_G3"] = res.stats()
            rows += v_rows_to_generic(res.rows(eager_undecided=eager_all), T)
        self.stats["residual_time"] += time.time() - t0
        self.stats["residual_stats"].append(st)
        return rows, chord_rows, pairs

    def _cut_rows(self, kw):
        T = len(kw["s_hat"])
        acc = acceleration_rows(self._cuts["acc"], self.tc, T, float(kw["dt"]))
        cuts = list(self._cuts["sv"].values())
        v_cuts = [(k, ub) for (_t, k), ub in self._cuts["v"].items() if 0 <= k < T]
        return (accel_rows_to_generic(acc, T) + v_rows_to_generic(v_cuts, T),
                sv_rows_to_generic([row for row, _ in cuts], T), [pair for _, pair in cuts])

    def _solve_velocity_planning_lp(self, **kw):
        mode = kw.get("repair_mode", "deceleration")
        if mode not in self.stats["modes_tried"]:
            self.stats["modes_tried"].append(mode)
        self._last_kw = kw
        rows, chord_rows, pairs = [], [], []
        if self._method in ("residual", "residual_eager", "residual_lazy"):
            r, c, p = self._residual_rows(kw, mode)
            rows, chord_rows, pairs = rows + r, chord_rows + c, pairs + p
        if self._method in ("cegar", "residual", "residual_lazy"):
            r, c, p = self._cut_rows(kw)
            rows, chord_rows, pairs = rows + r, chord_rows + c, pairs + p
        if self._method == "residual_lazy":
            sol = self._solve_lazy(kw, mode, rows, chord_rows, pairs)
            self.stats["last_objective"] = float(np.sum(np.abs(np.asarray(kw["s_hat"]) - sol["s"])))
            return sol
        self.stats["lp_solves"] += 1
        try:
            with extra_lp_rows(rows + chord_rows):
                sol = super()._solve_velocity_planning_lp(**kw)
        except Exception:
            self.stats["lp_infeasible"] += 1
            if not pairs or self._method == "cegar":
                raise
            # the chord linearisation is conservative: retry with tangent cuts of
            # the exact safe-distance constraint, still only LPs (no convex solver)
            self.stats["convex_fallbacks"] += 1
            sol, certified = self._solve_tangent_lp(kw, rows, pairs)
            if sol is None:
                if certified:
                    raise RuntimeError("LP failed: reduced constraints infeasible (tangent outer approximation)")
                raise RuntimeError("LP failed: tangent cuts did not converge")
            self.stats["convex_fallback_success"] += 1
        self.stats["last_objective"] = float(np.sum(np.abs(np.asarray(kw["s_hat"]) - sol["s"])))
        return sol

    # -- audit helpers -------------------------------------------------------
    def _audit(self, states):
        key = tuple((s.time_step, round(float(s.velocity), 9)) for s in states)
        if getattr(self, "_audit_cache_key", None) == key:
            return self._audit_cache
        t0 = time.time()
        tr = rule_traces(self._audit_mon, self, self.ego_vehicle.obstacle_id, states)
        self.stats["audits"] += 1
        self.stats["audit_time"] += time.time() - t0
        self._audit_cache_key, self._audit_cache = key, tr
        return tr

    def _guard_violations(self, traces):
        return {r: first_violation(traces[r][1]) for r in self._guard_rules
                if r in traces and first_violation(traces[r][1]) is not None}

    def _add_cuts(self, traces):
        """Add a constraint sufficient for each violated step; returns True if any was added."""
        start = self._audit_mon.start_time_step
        added = False
        if "R_G2" in self._guard_rules and "R_G2" in traces:
            for i, v in enumerate(traces["R_G2"][1]):
                t = start + i
                if v < 0.0 and t not in self._cuts["acc"]:
                    # force the antecedent brakes_abruptly false
                    self._cuts["acc"][t] = self._a_abrupt + self._margin
                    added = True
        if "R_G1" in self._guard_rules and "R_G1" in traces and self._last_kw is not None:
            bad = {start + i for i, v in enumerate(traces["R_G1"][1]) if v < 0.0}
            if bad:
                mode = self._last_kw.get("repair_mode", "deceleration")
                res = g1_residual(self._audit_mon.world, self.ego_vehicle.obstacle_id, self.tc,
                                  self._last_kw, mode, only_times=bad)
                for s in res.steps:
                    if s.row is not None and (s.time_step, s.lead_id) not in self._cuts["sv"]:
                        # force the consequent: safe distance to every candidate lead
                        self._cuts["sv"][(s.time_step, s.lead_id)] = (s.row, s.pair)
                        added = True
        if "R_G3" in self._guard_rules and "R_G3" in traces and self._last_kw is not None \
                and self._limit_preds:
            bad = {start + i for i, v in enumerate(traces["R_G3"][1]) if v < 0.0}
            if bad:
                mode = self._last_kw.get("repair_mode", "deceleration")
                res = g3_residual(self._audit_mon.world, self.ego_vehicle.obstacle_id, self.tc,
                                  self._last_kw, mode, self._limit_preds, only_times=bad)
                for s in res.steps:
                    if s.v_limit is not None and (s.time_step, s.k) not in self._cuts["v"]:
                        # force the speed limit at the violated step
                        self._cuts["v"][(s.time_step, s.k)] = s.v_limit
                        added = True
        return added

    # -- lazy loop on the same SAT candidate ---------------------------------
    def _repair_with_velocity_planning(self):
        if self._method not in ("cegar", "residual", "residual_lazy"):
            return super()._repair_with_velocity_planning()
        self._cuts = {"acc": {}, "sv": {}, "v": {}}
        traj = None
        for _ in range(self._cegar_rounds):
            traj = super()._repair_with_velocity_planning()
            traces = self._audit(traj.state_list)
            if not self._guard_violations(traces):
                break
            if not self._add_cuts(traces):
                break
            self.stats["cegar_rounds"] += 1
        return traj

    # -- acceptance: target fixed AND Sat(xi_0) preserved --------------------
    def calc_tv_updated(self, updated_states, cut_off_time=None):
        tv, other = super().calc_tv_updated(updated_states, cut_off_time)
        if self._method == "target" or tv != np.inf or not self._guard_rules:
            return tv, other
        viol = self._guard_violations(self._audit(updated_states))
        if viol:
            self.stats["guard_rejections"] += 1
            return float(min(viol.values()) or 1) * self.config.scenario.dt, None
        return tv, other
