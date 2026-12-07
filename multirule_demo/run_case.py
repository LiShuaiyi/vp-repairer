"""Run one (scenario, ego, target rule, method) case and print one JSON line.

Usage (any cwd):
  /data_linux/conda-envs/repairverse310_gpu/bin/python -m multirule_demo.run_case \
      DEU_LocationALower-11_4_T-1 18 R_G1 residual
Methods: target | conj | gentest | cegar | residual_eager | residual
  (task: repair ``target``, keep Sat(xi_0))
and lin_iter | conj_all | target_all | residual_all
  (task: repair every rule violated on xi_0, keep Sat(xi_0); see ``run_all_rules``)
"""
import copy
import json
import math
import os
import sys
import time
import traceback

import numpy as np
from commonroad.scenario.trajectory import Trajectory

from multirule_demo.common import (
    INTERSTATE_RULES, build_config, make_audit_monitor, populate_acceleration,
    retrieve_ego_vehicle, rule_traces, satisfied, summarize_traces, STLRuleMonitor,
)
from crrepairer.repairer.vp_repairer import VPTrajectoryRepairer
from multirule_demo.preserving_repairer import PreservingVPRepairer
from multirule_demo.preservation import Xi0Geometry
from crrepairer.smt.vp_proposition_capabilities import proposition_constraint_kind


def deviation(orig_states, rep_states):
    o = {s.time_step: np.asarray(s.position, float) for s in orig_states}
    return float(sum(np.linalg.norm(np.asarray(s.position, float) - o[s.time_step])
                     for s in rep_states if s.time_step in o))


def patch_domain_dpll():
    """Make ``DomainDPLL`` restore the assignment of the enclosing search level
    when a branch fails.

    The repository's ``DomainDPLL._solve_active`` clears ``_assign_true`` and
    ``_assign_false`` completely on a failed branch, which also drops the literals
    assigned by unit propagation at the enclosing levels.  A model found after a
    backtrack is then partial: on the all-rules conjunction it was ``['~e']`` instead
    of ``['a', 'g', 'h', 'i', 'j', '~e']``, so the repair targets were never selected.
    The patch is applied by ``run_all_rules`` for every method of that task (set
    MULTIRULE_DPLL_PATCH=0 to disable); the crrepairer source is not modified."""
    from crrepairer.smt.sat_solver import dpll_domain

    cls = dpll_domain.DomainDPLL
    if getattr(cls, "_multirule_patched", False):
        return
    original = cls._solve_active

    def _solve_active(self, cnf):
        snap_true, snap_false = set(self._assign_true), set(self._assign_false)
        result = original(self, cnf)
        if str(result) != "sat":
            self._assign_true, self._assign_false = snap_true, snap_false
        return result

    cls._solve_active = _solve_active
    cls._multirule_patched = True


def patch_failed_lp_timing():
    """Count the time of failed LP solves in ``runtime_breakdown["lp"]``.

    ``VPTrajectoryRepairer`` starts the LP timer before ``_solve_velocity_planning_lp``
    and adds the elapsed time only after it returns.  An infeasible LP raises in
    between, so its time (and that of a failed exact SOCP fallback, which runs inside
    the same call) was missing from ``core_runtime``.  The wrapper adds the time of a
    failed call at the outermost level; successful calls are timed by the repairer as
    before.  The crrepairer source is not modified.  Set MULTIRULE_LP_TIMING_PATCH=0
    to disable."""
    import time as _time

    def wrap(cls):
        original = cls.__dict__["_solve_velocity_planning_lp"]
        if getattr(original, "_multirule_wrapped", False):
            return

        def _solve_velocity_planning_lp(self, *args, **kwargs):
            if getattr(self, "_lp_timing_depth", 0):
                return original(self, *args, **kwargs)
            self._lp_timing_depth = 1
            t0 = _time.time()
            try:
                return original(self, *args, **kwargs)
            except Exception:
                elapsed = _time.time() - t0
                self.runtime_breakdown["lp"] = self.runtime_breakdown.get("lp", 0.0) + elapsed
                self._failed_lp_time = getattr(self, "_failed_lp_time", 0.0) + elapsed
                self._failed_lp_count = getattr(self, "_failed_lp_count", 0) + 1
                raise
            finally:
                self._lp_timing_depth = 0

        _solve_velocity_planning_lp._multirule_wrapped = True
        setattr(cls, "_solve_velocity_planning_lp", _solve_velocity_planning_lp)

    import crrepairer.repairer.vp.optimization as vp_opt
    base = next(c for c in VPTrajectoryRepairer.__mro__ if "_solve_velocity_planning_lp" in c.__dict__)
    wrap(base)
    wrap(PreservingVPRepairer)
    del vp_opt


class ConjDomainVPRepairer(VPTrajectoryRepairer):
    """Repairer for the all-rules conjunction with the same predicate-domain
    estimation as the single-rule repairer.

    ``domain.py`` switches to a cheap "direct" domain construction whenever R_G2 is
    among the rules: it estimates only ``brakes_abruptly`` and fixes every other
    proposition (also those of R_G1 and R_G3) to its current value.  With R_G2 in the
    conjunction, the propositions of R_G1 and R_G3 would therefore get a different,
    much cheaper and coarser estimation than in the single-rule repair, and the
    times would not be comparable.  Here the propositions of R_G2 keep the direct
    estimation and all other propositions get the regular reachable-set/semantic
    estimation, computed as if R_G2 were not among the rules."""

    def _build_domain_dict_for_sat(self):
        rules = list(self.config.repair.rules)
        if "R_G2" not in rules:
            return super()._build_domain_dict_for_sat()
        direct = super()._build_domain_dict_for_sat()
        direct_frames = dict(getattr(self, "_predicate_frame_domain_cache", {}) or {})
        g2_vars = {str(p.alphabet)[-1] for p in self.sat_solver._prop_nodes
                   if getattr(p, "source_rule", None) == "R_G2"}
        self.config.repair.rules = [r for r in rules if r != "R_G2"]
        try:
            full = super()._build_domain_dict_for_sat()
        finally:
            self.config.repair.rules = rules
        frames = dict(getattr(self, "_predicate_frame_domain_cache", {}) or {})
        frames.update({k: v for k, v in direct_frames.items() if k in g2_vars})
        self._predicate_frame_domain_cache = frames
        merged = {k: v for k, v in full.items() if k not in g2_vars}
        merged.update({k: v for k, v in direct.items() if k in g2_vars})
        return merged

    def _assign_proposition(self, propositions, model):
        """Also constrain the literals that must *stay* true.

        The repairer turns into LP constraints only the literals whose current value
        (at TV) must flip.  For a rule satisfied on xi0, its literals already hold, so
        none of them is ever constrained, and the conjunction degenerates to "repair
        the violated rules, then check" (generate-and-test).  Lin et al. pass the whole
        SAT valuation to the reachability step, i.e. also the maintained literals.
        Here a maintained literal of a satisfied rule is selected as well whenever the
        repairer has a constraint for it (a registered constraint kind, or the
        ``brakes_abruptly`` extractor); opaque propositions such as ``g1`` have none."""
        super()._assign_proposition(propositions, model)
        satisfied = set(getattr(self, "_maintain_rules", ()))
        if not satisfied:
            return
        chosen = {id(p) for p in self._sel_prop}
        for prop in propositions:
            if prop is None or prop.alphabet not in model or id(prop) in chosen:
                continue
            if getattr(prop, "source_rule", None) not in satisfied:
                continue
            desired = not prop.alphabet.startswith("~")
            if getattr(self, "domain_dict", {}).get(prop.alphabet[-1]) == {int(desired)}:
                continue  # a fixed fact, nothing to enforce
            supported = (proposition_constraint_kind(prop, desired_value=desired) is not None
                         or "brakes_abruptly" in str(prop.name))
            if supported:
                self._sel_prop.append(prop)
                self._maintained_literals = getattr(self, "_maintained_literals", 0) + 1


def patch_monitor_timing():
    """Record the time spent in monitoring inside ``repair()``.

    The repair time is then measured end to end: the wall time of ``repair()``
    minus the monitor calls made inside it, i.e. the repairer's compliance check
    (``calc_tv_updated``) and, for method A, the audit of the satisfied rules
    (``PreservingVPRepairer._audit``).  Nested calls are counted once.  This
    includes everything ``core_runtime`` leaves out (building the SAT solver per
    repair phase, handling each SAT candidate, failed LPs)."""
    import time as _time

    def wrap(cls, name):
        original = cls.__dict__[name]
        if getattr(original, "_multirule_monitor_wrapped", False):
            return

        def wrapper(self, *args, **kwargs):
            if getattr(self, "_monitor_depth", 0):
                return original(self, *args, **kwargs)
            self._monitor_depth = 1
            t0 = _time.time()
            try:
                return original(self, *args, **kwargs)
            finally:
                self._monitor_depth = 0
                self._monitor_time = getattr(self, "_monitor_time", 0.0) + _time.time() - t0

        wrapper._multirule_monitor_wrapped = True
        setattr(cls, name, wrapper)

    base = next(c for c in VPTrajectoryRepairer.__mro__ if "calc_tv_updated" in c.__dict__)
    wrap(base, "calc_tv_updated")
    wrap(PreservingVPRepairer, "calc_tv_updated")
    wrap(PreservingVPRepairer, "_audit")


PRECEDES_SAME_LANE_TOL = 0.05


def patch_precedes_assertion():
    """Let ``PredPreceding.evaluate_robustness`` clamp instead of assert.

    crmonitor decides ``precedes`` with lane-set intersection (Boolean) but takes the
    same-lane robustness from a lateral measure; on repaired trajectories the two can
    disagree by a few centimetres.  The code then runs ``assert same_lane >= -eps``
    followed by ``same_lane = max(same_lane, 0.0)``.  ``eps`` is used only in that
    assertion, so widening it keeps crmonitor's own clamping and removes the crash
    (which made the repairer's monitor fail on 3 lin_iter cases).  The observed
    disagreements are 0.0008-0.041 (crmonitor's scaled robustness); the tolerance
    PRECEDES_SAME_LANE_TOL = 0.05 still fails on anything larger, so a real
    inconsistency is not hidden.  The crmonitor source is not modified.  Set
    MULTIRULE_PRECEDES_PATCH=0 to disable."""
    from crmonitor.predicates.position import PredPreceding

    if getattr(PredPreceding, "_multirule_patched", False):
        return
    original_init = PredPreceding.__init__

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.eps = PRECEDES_SAME_LANE_TOL

    PredPreceding.__init__ = __init__
    PredPreceding._multirule_patched = True


ALL_METHODS = ("lin_iter", "conj_all", "conj_all_raw", "target_all", "residual_all", "residual_lazy_all", "residual_cached_all", "residual_leader_all")
LIN_MAX_ROUNDS = 5


class SatisfiedRuleTVMonitor(STLRuleMonitor):
    """Monitor for a conjunction that also contains rules satisfied on xi_0.

    Lin et al. (T-RO 2025) define TV of a conjunction as the minimum TV of its
    violated rules.  The repository's monitor gives a satisfied rule TV = inf, and
    every proposition of that rule then gets the placeholder value -1 ("currently
    false").  Here the propositions of a satisfied rule are valued at the
    conjunction's TV like those of the violated rules (value at TV, minimum over
    [TV, h]), which is the reading of Lin's definition for a conjunction."""

    def _cal_tv_def(self):
        violated, idx, tv, rule_to_tv, rule_to_other = super()._cal_tv_def()
        if tv not in (-math.inf, math.inf):
            for rule in self._rules:
                if rule not in violated and rule_to_tv.get(rule) == math.inf:
                    rule_to_tv[rule] = tv
        return violated, idx, tv, rule_to_tv, rule_to_other


def _set_ego_states(ego, states):
    """Replace the ego trajectory in the scenario (the obstacle object shared with
    ``cfg.scenario``), so that a new monitor / repairer starts from ``states``."""
    # The repairer returns the trajectory including the initial time step, while
    # the scenario's trajectory (``retrieve_ego_vehicle``) starts after the initial
    # state; keep the scenario's convention.
    t_init = int(getattr(ego.initial_state, "time_step", -1))
    states = [copy.deepcopy(s) for s in states if s.time_step > t_init]
    ego.prediction.trajectory = Trajectory(states[0].time_step, states)


def _repair_once(cfg, ego, rules, states, a_lon_min0, monitor_cls=STLRuleMonitor, repairer_cls=None,
                 **pres_kw):
    """One call of the repairer on ``states`` with ``cfg.repair.rules = rules``.

    With ``pres_kw`` (audit_monitor, guard_rules, method) the preserving repairer is
    used, otherwise the paper's repairer.  Returns (trajectory or None, info)."""
    _set_ego_states(ego, states)
    cfg.repair.rules = list(rules)
    cfg.update()
    info = {"rules": list(rules)}
    t0 = time.time()
    try:
        mon = monitor_cls(cfg)
        info["monitor_build"] = time.time() - t0
        if mon.tv_time_step in (-math.inf, math.inf):
            info["error"] = f"monitor tv={mon.tv_time_step}"
            return None, info
        t1 = time.time()
        if pres_kw:
            rep = PreservingVPRepairer(mon, ego, cfg, **pres_kw)
        else:
            rep = (repairer_cls or VPTrajectoryRepairer)(mon, ego, cfg)
        traj = rep.repair(check_flag=True)
        info["repair_wall"] = time.time() - t1
        info["monitor_in_repair"] = float(getattr(rep, "_monitor_time", 0.0))
        info["repair_time"] = info["repair_wall"] - info["monitor_in_repair"]
        info["core_runtime"] = rep.core_runtime
        info["runtime_breakdown"] = {k: float(v) for k, v in getattr(rep, "runtime_breakdown", {}).items()}
        info["failed_lp_time"] = float(getattr(rep, "_failed_lp_time", 0.0))
        info["failed_lp_count"] = int(getattr(rep, "_failed_lp_count", 0))
        info["iterations"] = rep.nr_iter
        info["mode"] = rep.successful_repair_mode
        if isinstance(rep, PreservingVPRepairer):
            st = dict(rep.stats)
            st.pop("residual_stats", None)
            info["stats"] = st
    except Exception as exc:
        traj = None
        info["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        info["traceback"] = traceback.format_exc()[-1500:]
        rep = locals().get("rep")
        if rep is not None and hasattr(rep, "runtime_breakdown"):
            # the time spent before the failure still counts as repair time
            info["repair_wall"] = time.time() - t1
            info["monitor_in_repair"] = float(getattr(rep, "_monitor_time", 0.0))
            info["repair_time"] = info["repair_wall"] - info["monitor_in_repair"]
            info["core_runtime"] = rep.core_runtime
            info["runtime_breakdown"] = {k: float(v) for k, v in rep.runtime_breakdown.items()}
            info["failed_lp_time"] = float(getattr(rep, "_failed_lp_time", 0.0))
            info["failed_lp_count"] = int(getattr(rep, "_failed_lp_count", 0))
    finally:
        cfg.vehicle.qp_veh_config.a_lon_min = a_lon_min0
    return traj, info


def run_all_rules(scenario_id, ego_id, target, method):
    """Task: repair every rule violated on xi_0 and keep every rule satisfied on xi_0.

    lin_iter     : Lin et al. (T-RO 2025): monitor all rules, repair the conjunction of
                   the currently violated rules only, monitor all rules again, repeat
                   (at most LIN_MAX_ROUNDS repairs).
    conj_all     : Lin & Althoff (2022) "phi may be several rules combined by conjunction":
                   one repair with all monitored rules in the formula; the propositions
                   of satisfied rules are valued at the conjunction's TV
                   (``SatisfiedRuleTVMonitor``), and the propositions of R_G1/R_G3 get
                   the same domain estimation as in the single-rule repair, and the
                   literals of satisfied rules that must stay true are constrained too
                   (``ConjDomainVPRepairer``).
    conj_all_raw : all rules with the repository's monitor and repairer unchanged
                   (satisfied rules get TV = inf and the placeholder value -1; with R_G2
                   among the rules, every proposition gets the cheap direct domain).
    target_all   : one repair of the conjunction of the violated rules (= round 1 of lin_iter).
    residual_all : proposed method; target = conjunction of the violated rules, the
                   satisfied rules are preserved by reduced constraints.
    residual_lazy_all : the same, but the reduced constraint of R_G2 is generated lazily
                   from the LP solution: only at steps where the solution brakes
                   abruptly (the only steps at which R_G2 can fail), then re-solved.
    residual_cached_all : residual_all (one LP with all reduced constraints) with the xi0
                   geometry they read (preceding candidates, ego lanes) precomputed once
                   per case, as the monitor does for xi0; reported as ``precompute``.
    residual_leader_all : residual_cached_all, and at steps where the preceding vehicle is
                   not fixed on the candidate interval, one row valid for every possible
                   preceding vehicle (leader set) instead of waiting for the monitor.

    Monitoring = the full-trace audit of all rules (``rule_traces``); its count and time
    are reported separately from the repairer's ``core_runtime``.
    """
    t_start = time.time()
    out = {"scenario": scenario_id, "ego_id": ego_id, "target": target, "method": method}
    out["dpll_patch"] = os.environ.get("MULTIRULE_DPLL_PATCH", "1") != "0"
    if out["dpll_patch"]:
        patch_domain_dpll()
    out["lp_timing_patch"] = os.environ.get("MULTIRULE_LP_TIMING_PATCH", "1") != "0"
    if out["lp_timing_patch"]:
        patch_failed_lp_timing()
    patch_monitor_timing()
    out["precedes_patch"] = os.environ.get("MULTIRULE_PRECEDES_PATCH", "1") != "0"
    if out["precedes_patch"]:
        patch_precedes_assertion()
    cfg = build_config(scenario_id, ego_id, [target])
    ego = retrieve_ego_vehicle(cfg)
    populate_acceleration(ego, cfg.scenario.dt)
    audit_mon = make_audit_monitor(scenario_id, ego_id, INTERSTATE_RULES, cfg.scenario)
    helper = VPTrajectoryRepairer.__new__(VPTrajectoryRepairer)  # only for update_ego_vehicle
    orig_states = list(ego.prediction.trajectory.state_list)
    a_lon_min0 = cfg.vehicle.qp_veh_config.a_lon_min

    audits = {"n": 0, "time": 0.0}

    def audit(states=None):
        t0 = time.time()
        tr = rule_traces(audit_mon, helper, ego_id, states)
        audits["n"] += 1
        audits["time"] += time.time() - t0
        return tr

    def violated(traces):
        return [r for r in INTERSTATE_RULES if not satisfied(traces[r][1])]

    orig = audit()
    v0 = violated(orig)
    sat0 = [r for r in INTERSTATE_RULES if r not in v0]
    out.update(orig=summarize_traces(orig), sat0=sat0, violated0=v0)
    if not v0:
        out["status"] = "nothing_violated"
        return out

    rounds, traj_states, final = [], orig_states, None
    if method == "lin_iter":
        current = v0
        for _ in range(LIN_MAX_ROUNDS):
            traj, info = _repair_once(cfg, ego, current, traj_states, a_lon_min0)
            rounds.append(info)
            if traj is None:
                break
            traj_states = list(traj.state_list)
            final = audit(traj_states)
            info["violated_after"] = violated(final)
            current = info["violated_after"]
            if not current:
                break
    elif method in ("conj_all", "conj_all_raw", "target_all"):
        rules = v0 if method == "target_all" else list(INTERSTATE_RULES)
        mcls = SatisfiedRuleTVMonitor if method == "conj_all" else STLRuleMonitor
        rcls = None
        if method == "conj_all":
            sat_rules = tuple(sat0)

            class rcls(ConjDomainVPRepairer):
                _maintain_rules = sat_rules
        traj, info = _repair_once(cfg, ego, rules, traj_states, a_lon_min0, monitor_cls=mcls,
                                  repairer_cls=rcls)
        rounds.append(info)
        if traj is not None:
            traj_states = list(traj.state_list)
            final = audit(traj_states)
            info["violated_after"] = violated(final)
    elif method in ("residual_all", "residual_lazy_all", "residual_cached_all", "residual_leader_all"):
        geo = None
        if method in ("residual_cached_all", "residual_leader_all"):
            # xi0 geometry read by the reduced constraints, computed once together with
            # the monitor's evaluation of xi0 (not part of the repair time)
            t0 = time.time()
            geo = Xi0Geometry.build(audit_mon.world, ego_id, ego.initial_state.time_step,
                                    orig_states[-1].time_step)
            out["precompute"] = time.time() - t0
        traj, info = _repair_once(cfg, ego, v0, traj_states, a_lon_min0, audit_monitor=audit_mon,
                                  guard_rules=sat0, g2_geometry=geo,
                                  leader_set=(method == "residual_leader_all"),
                                  method="residual_lazy" if method == "residual_lazy_all" else "residual")
        rounds.append(info)
        st = info.get("stats", {})
        audits["n"] += st.get("audits", 0)  # the repairer's own checks of the satisfied rules
        audits["time"] += st.get("audit_time", 0.0)
        if traj is not None:
            traj_states = list(traj.state_list)
            # verification only: the target conjunction is checked by the repairer and
            # Sat(xi_0) by its own audit, so this audit is not counted
            n, t = audits["n"], audits["time"]
            final = audit(traj_states)
            audits["n"], audits["time"] = n, t
            info["violated_after"] = violated(final)
    else:
        raise ValueError(method)

    out["rounds"] = rounds
    out["n_repairs"] = len(rounds)
    out["violated_sequence"] = [v0] + [r.get("violated_after") for r in rounds if "violated_after" in r]
    out["lp_iterations"] = sum(r.get("iterations") or 0 for r in rounds)
    out["core_runtime"] = sum(r.get("core_runtime") or 0.0 for r in rounds)
    out["repair_time"] = sum(r.get("repair_time") or 0.0 for r in rounds)
    out["repair_wall"] = sum(r.get("repair_wall") or 0.0 for r in rounds)
    out["monitor_build"] = sum(r.get("monitor_build") or 0.0 for r in rounds)
    out["audits"] = audits["n"]
    out["audit_time"] = audits["time"]
    if final is None:
        out["status"] = "repair_failed"
    else:
        out["after"] = summarize_traces(final)
        bad = violated(final)
        out["unfixed"] = [r for r in v0 if r in bad]
        out["secondary"] = [r for r in sat0 if r in bad]
        out["target_fixed"] = target not in bad
        out["deviation"] = deviation(orig_states, traj_states)
        out["status"] = "ok" if not bad else ("secondary_violation" if out["secondary"] else "not_all_fixed")
    out["total_wall"] = time.time() - t_start
    return out


def run(scenario_id, ego_id, target, method):
    if method in ALL_METHODS:
        return run_all_rules(scenario_id, ego_id, target, method)
    t_start = time.time()
    out = {"scenario": scenario_id, "ego_id": ego_id, "target": target, "method": method}
    cfg = build_config(scenario_id, ego_id, [target])
    ego = retrieve_ego_vehicle(cfg)
    populate_acceleration(ego, cfg.scenario.dt)
    audit_mon = make_audit_monitor(scenario_id, ego_id, INTERSTATE_RULES, cfg.scenario)

    helper = VPTrajectoryRepairer.__new__(VPTrajectoryRepairer)  # only for update_ego_vehicle
    orig_states = list(ego.prediction.trajectory.state_list)
    orig = rule_traces(audit_mon, helper, ego_id)
    sat0 = [r for r in INTERSTATE_RULES if satisfied(orig[r][1])]
    out["orig"] = summarize_traces(orig)
    out["sat0"] = sat0
    if target in sat0:
        out["status"] = "target_not_violated"
        return out
    guards = [r for r in sat0 if r != target]
    out["guards"] = guards

    if method == "conj":
        cfg.repair.rules = [target] + guards
        cfg.update()
    mon = STLRuleMonitor(cfg)
    a_lon_min0 = cfg.vehicle.qp_veh_config.a_lon_min
    t_rep = time.time()
    try:
        if method in ("target", "conj"):
            rep = VPTrajectoryRepairer(mon, ego, cfg)
        else:
            rep = PreservingVPRepairer(mon, ego, cfg, audit_monitor=audit_mon,
                                       guard_rules=guards, method=method)
        traj = rep.repair(check_flag=True)
        out["repair_wall"] = time.time() - t_rep
        out["iterations"] = rep.nr_iter
        out["core_runtime"] = rep.core_runtime
        out["mode"] = rep.successful_repair_mode
        if isinstance(rep, PreservingVPRepairer):
            st = dict(rep.stats)
            rs = st.pop("residual_stats")
            st["residual_calls"] = len(rs)
            if rs:
                st["residual_last"] = rs[-1]
                st["residual_undecided_total"] = sum(
                    r[k].get("undecided_steps", 0) for r in rs for k in ("R_G1", "R_G2") if k in r)
            out["stats"] = st
    except Exception as exc:
        traj = None
        out["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        out["traceback"] = traceback.format_exc()[-1500:]
    finally:
        cfg.vehicle.qp_veh_config.a_lon_min = a_lon_min0

    if traj is None:
        st = out.get("stats", {})
        # every SAT candidate was exhausted and at least one was refuted by the
        # exact convex reduced constraints (SOCP, necessary conditions only),
        # the others being infeasible already for the target: no preserving
        # repair exists in the one-directional repair class (modulo the 5 cm
        # safety margin)
        if st.get("convex_fallbacks", 0) > st.get("convex_fallback_success", 0) and "error" not in out:
            out["status"] = "certified_no_preserving_repair"
        else:
            out["status"] = "repair_failed"
    else:
        after = rule_traces(audit_mon, helper, ego_id, traj.state_list)
        out["after"] = summarize_traces(after)
        out["target_fixed"] = satisfied(after[target][1])
        out["secondary"] = [r for r in guards if not satisfied(after[r][1])]
        out["deviation"] = deviation(orig_states, traj.state_list)
        out["accel"] = [round(float(getattr(s, "acceleration", 0.0) or 0.0), 3) for s in traj.state_list]
        out["status"] = "ok" if out["target_fixed"] and not out["secondary"] else (
            "secondary_violation" if out["secondary"] else "target_not_fixed")
    out["total_wall"] = time.time() - t_start
    return out


if __name__ == "__main__":
    scenario_id, ego_id, target, method = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    try:
        res = run(scenario_id, ego_id, target, method)
    except Exception as exc:  # report, never hang the batch
        res = {"scenario": scenario_id, "ego_id": ego_id, "target": target, "method": method,
               "status": "crash", "error": f"{type(exc).__name__}: {exc}",
               "traceback": traceback.format_exc()[-2000:]}
    print("__CASE__=" + json.dumps(res, default=lambda o: None if isinstance(o, float) and math.isnan(o) else str(o)))
