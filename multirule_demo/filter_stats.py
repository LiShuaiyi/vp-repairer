"""How many PVE calls does a cheap pre-filter save?  (idea A, steps 2-3)

For every deceleration SAT candidate of the target repair, each literal instance
(rule, time, other vehicle, literal) of the preserved rules R_G2 / R_G3 is
labelled by the first layer that decides it:

  L1_time     the instance only reads states the repair does not change
  L2_monotone the predicate is monotone in (s, v) (offline signature) and the
              repair set lies on the side that keeps its xi_0 value: a true
              literal that can only improve stays true, a false literal that
              can only get worse stays false
  L3_eta      implied by the target candidate's assignment (same predicate,
              negation); the candidate's coupled safe-distance rows force
              keeps_safe_distance_prec(ego, other_id) at their steps
  linear      undecided but linear in the LP variables: left to the LP, no PVE
  skipped     not needed: the enclosing conjunction is already false
              (lazy, short-circuit evaluation)
  PVE         evaluated by PVE on the candidate interval -> T / F / U

The baseline 'unified PVE' calls PVE on every literal instance whose value the
repair can change (all instances outside L1), each on its own.  Both the filter
and the baseline read the xi_0 geometry (same-lane distances, lane sets) and
the xi_0 literal values from a per-scenario cache filled once before the first
candidate, since the monitor computes them on xi_0 anyway (timed separately as
'precompute_xi0').

Timing: 'core_runtime_excl_probe' is the repairer's core_runtime (no monitor
validation) minus the time of this probe, which runs inside the 'lp' stage.

Soundness check: on the repaired trajectory of the candidate that produced it,
every T/F decided by L1-L3 or by PVE is compared with the monitor's value.

Usage:
  python -m multirule_demo.filter_stats DEU_LocationALower-11_4_T-1 18
  python multirule_demo/filter_stats.py --batch --workers 24 --out multirule_demo/results/filter_stats.jsonl
"""
import argparse
import copy
import csv
import json
import os
import subprocess
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PY = "/data_linux/conda-envs/repairverse310_gpu/bin/python"

T_, F_, U_ = "T", "F", "U"

# --- offline predicate signatures ------------------------------------------
# deps: ego quantities the robustness reads; mono: sign of d(rob)/d(dep)
# (0 = not monotone); linear: the predicate is a linear inequality in the LP
# variables once the scenario data are fixed.
SIGNATURES = {
    "brakes_abruptly": dict(deps=("a",), mono={"a": -1}, linear=True),
    "rel_brakes_abruptly": dict(deps=("a",), mono={"a": -1}, linear=True),
    "precedes": dict(deps=("s",), mono={"s": 0}, linear=False),
    "keeps_safe_distance_prec": dict(deps=("s", "v"), mono={"s": -1, "v": -1}, linear=False),
    "keeps_lane_speed_limit": dict(deps=("s", "v"), mono={"s": 0, "v": -1}, linear=False),
    "keeps_type_speed_limit": dict(deps=("v",), mono={"v": -1}, linear=True),
    "keeps_fov_speed_limit": dict(deps=("v",), mono={"v": -1}, linear=True),
    "keeps_brake_speed_limit": dict(deps=("v",), mono={"v": -1}, linear=True),
}
# direction of (s, v) inside the repair set relative to xi_0; the repair set
# does not bound the acceleration
REPAIR_DIRECTION = {"deceleration": {"s": -1, "v": -1}, "acceleration": {"s": 1, "v": 1}}


def literal_trend(pred, positive, mode):
    """+1: the literal can only become 'more true' in the repair set, -1: only
    'more false', 0: unknown."""
    sig = SIGNATURES[pred]
    direction = REPAIR_DIRECTION[mode]
    signs = set()
    for d in sig["deps"]:
        m = sig["mono"].get(d, 0)
        if m == 0 or d not in direction:
            return 0
        signs.add(m * direction[d])
    if len(signs) != 1:
        return 0
    trend = signs.pop()
    return trend if positive else -trend


def collect_predicates(audit_mon):
    from crmonitor.predicates.base import BasePredicateEvaluator
    found, seen = {}, set()
    stack = [(ev, 0) for ev in audit_mon._rule_eval]
    while stack:
        obj, depth = stack.pop()
        if id(obj) in seen or depth > 10:
            continue
        seen.add(id(obj))
        if isinstance(obj, BasePredicateEvaluator):
            name = getattr(obj.predicate_name, "value", obj.predicate_name)
            found.setdefault(str(name), obj)
        if isinstance(obj, dict):
            children = obj.values()
        elif isinstance(obj, (list, tuple, set)):
            children = obj
        else:
            children = getattr(obj, "__dict__", {}).values()
        stack.extend((c, depth + 1) for c in children
                     if not isinstance(c, (str, bytes, int, float, np.ndarray)))
    return found


# --- rules in NNF (crmonitor/traffic_rules_rtamt.yaml) ------------------------
#   R_G2(t) = !brakes_abruptly | E a1: precedes(a1) & (!safe(a1) | !rel_brakes_abruptly(a1))
#   R_G3(t) = lane & type & fov & brake speed limit
G3_PREDS = ("keeps_lane_speed_limit", "keeps_type_speed_limit", "keeps_fov_speed_limit",
            "keeps_brake_speed_limit")


def or3(vals):
    if T_ in vals:
        return T_
    return U_ if U_ in vals else F_


def and3(vals):
    if F_ in vals:
        return F_
    return U_ if U_ in vals else T_


class Analyzer:
    """Literal labelling for one case; one ``analyze`` call per SAT candidate."""

    def __init__(self, audit_mon, ego_id, guards, tc, end_time):
        from crmonitor.predicates.position import PredPreceding
        self.PredPreceding = PredPreceding
        self.mon = audit_mon
        self.world = audit_mon.world
        self.ego_id = ego_id
        self.ego = self.world.vehicle_by_id(ego_id)
        self.guards = [g for g in guards if g in ("R_G2", "R_G3")]
        self.preds = collect_predicates(audit_mon)
        self.tc = int(tc)
        self.times = list(range(int(audit_mon.start_time_step), int(end_time) + 1))
        self._xi0 = {}
        self._geo_same, self._geo_lanes = {}, {}
        self.tm = Counter()   # wall-clock seconds by part

    # values of literal instances on a world
    def value(self, world, pred, t, a1, positive):
        ids = [self.ego_id] if a1 is None else [self.ego_id, a1]
        b = bool(self.preds[pred].evaluate_boolean(world, t, ids))
        return T_ if b == positive else F_

    def xi0(self, pred, t, a1, positive):
        key = (pred, t, a1, positive)
        if key not in self._xi0:
            t0 = time.perf_counter()
            self._xi0[key] = self.value(self.world, pred, t, a1, positive)
            self.tm["xi0"] += time.perf_counter() - t0
        return self._xi0[key]

    def instances(self):
        """(rule, t, group, pred, a1, positive); group = other vehicle for R_G2."""
        out = []
        for t in self.times:
            if not self.ego.is_valid(t):
                continue
            if "R_G2" in self.guards:
                out.append(("R_G2", t, None, "brakes_abruptly", None, False))
                for a1 in self.world.vehicle_ids_for_time_step(t):
                    if a1 == self.ego_id:
                        continue
                    out.append(("R_G2", t, a1, "precedes", a1, True))
                    out.append(("R_G2", t, a1, "keeps_safe_distance_prec", a1, False))
                    out.append(("R_G2", t, a1, "rel_brakes_abruptly", a1, False))
            if "R_G3" in self.guards:
                for p in G3_PREDS:
                    out.append(("R_G3", t, None, p, None, True))
        return out

    def changes(self, pred, t, T):
        """Layer 1: can the repair change the states this instance reads?"""
        lo, hi = self.tc + 1, self.tc + T          # repaired states
        if "a" in SIGNATURES[pred]["deps"]:
            lo -= 1                                # a_t reads v_{t+1}
        return lo <= t <= hi

    # --- PVE on the candidate interval (sound outer approximation) -----------
    def setup_candidate(self, kw, mode):
        from multirule_demo.preservation import candidate_box, _ego_lanes
        self.mode = mode
        self.T = len(kw["s_hat"])
        self.s_hat = np.asarray(kw["s_hat"], float)
        self.box = candidate_box(kw, mode)
        self.s_nom = np.concatenate([[float(kw["initial_s"])], self.s_hat])
        self.nominal_lanes = [_ego_lanes(self.ego, self.tc + j) for j in range(self.T + 1)]
        self._leader_cache = {}

    def _k(self, t):
        return t - self.tc - 1

    def _shift(self, k):
        s_lo, s_up, v_lo, v_up = self.box
        return float(s_lo[k] - self.s_hat[k]), float(s_up[k] - self.s_hat[k]), float(v_lo[k]), float(v_up[k])

    def _lanes_stable(self, k):
        s_lo, s_up, _, _ = self.box
        lo = int(np.searchsorted(self.s_nom, s_lo[k], side="right")) - 1
        hi = int(np.searchsorted(self.s_nom, s_up[k], side="right")) - 1
        seen = {self.nominal_lanes[j] for j in range(max(lo, 0), min(hi, self.T) + 1)}
        return len(seen) == 1 and self.nominal_lanes[k + 1] in seen

    # --- xi_0 geometry, computed once per scenario --------------------------
    # The monitor already evaluates precedes for every vehicle on xi_0, so the
    # same-lane distances and lane sets are available before the repair.  Both
    # the filter and the unified-PVE baseline read them from this cache.
    def _same_lane(self, t):
        if t not in self._geo_same:
            self._geo_same[t] = [(d, veh.id) for d, veh, _l, same
                                 in self.PredPreceding._get_candidates(self.world, t, self.ego) if same]
        return self._geo_same[t]

    def _veh_lanes(self, t):
        if t not in self._geo_lanes:
            self._geo_lanes[t] = {
                vid: {id(l) for l in self.world.vehicle_by_id(vid).lanes_at_state(t)}
                for vid in self.world.vehicle_ids_for_time_step(t) if vid != self.ego_id}
        return self._geo_lanes[t]

    def precompute_xi0(self):
        """Values and geometry on xi_0 that the monitor computes anyway (step 0):
        cached once per scenario, timed separately, not charged to any candidate."""
        t0 = time.perf_counter()
        for t in self.times:
            if self.ego.is_valid(t):
                self._same_lane(t)
                self._veh_lanes(t)
        for rule, t, _g, pred, a1, pos in self.instances():
            self.xi0(pred, t, a1, pos)
        self.tm["precompute_xi0"] += time.perf_counter() - t0
        self.tm["xi0"] = 0.0

    def leader_set(self, t):
        """PVE of the function 'leader of the ego at t' on the candidate interval:
        (vehicles that can be the leader, exact).  precedes(ego, a1) holds for at
        most one a1 (offline knowledge), so one evaluation decides precedes for
        every vehicle at this step."""
        if t in self._leader_cache:
            return self._leader_cache[t]
        k = self._k(t)
        d_lo, d_hi, _v_lo, _v_up = self._shift(k)
        if self._lanes_stable(k):
            same = self._same_lane(t)
            ahead_at_front = [vid for d, vid in same if d - d_hi >= 0.0]
            cand = set(ahead_at_front[:1]) | {vid for d, vid in same if d_lo <= d < d_hi}
            # with the ego at the front end of the interval nobody may be ahead:
            # then 'no leader' is also possible and no vehicle is definitely the leader
            res = (cand, bool(ahead_at_front))
        else:
            # lanes the ego can occupy over the candidate s-range; a vehicle on
            # none of them cannot be the leader
            s_lo, s_up, _, _ = self.box
            lo = int(np.searchsorted(self.s_nom, s_lo[k], side="right")) - 1
            hi = int(np.searchsorted(self.s_nom, s_up[k], side="right")) - 1
            if lo < 0:
                res = (set(self.world.vehicle_ids_for_time_step(t)), False)
            else:
                reach = set()
                for j in range(lo, min(hi, self.T) + 1):
                    reach |= set(self.nominal_lanes[j] or ())
                cand = set()
                for vid in self.world.vehicle_ids_for_time_step(t):
                    if vid == self.ego_id:
                        continue
                    lanes = self._veh_lanes(t).get(vid, set())
                    if lanes & reach:
                        cand.add(vid)
                res = (cand, False)
        self._leader_cache[t] = res
        return res

    def pve(self, pred, t, a1, positive):
        t0 = time.perf_counter()
        try:
            return self._pve(pred, t, a1, positive)
        finally:
            self.tm["pve"] += time.perf_counter() - t0

    def _pve(self, pred, t, a1, positive):
        k = self._k(t)
        if not 0 <= k < self.T:
            return U_
        d_lo, d_hi, v_lo, v_up = self._shift(k)
        if pred == "precedes":
            cand, exact = self.leader_set(t)
            if a1 not in cand:
                val = F_
            else:
                val = T_ if (exact and len(cand) == 1) else U_
        elif pred == "keeps_safe_distance_prec":
            from crmonitor.predicates.position import PredSafeDistPrec
            lead = self.world.vehicle_by_id(a1)
            if lead.get_lane(t) is None:
                val = T_
            else:
                gap0 = lead.rear_s(t) - self.ego.front_s(t)
                vl = lead.states_cr[t].velocity
                dsafe = lambda v: PredSafeDistPrec.calculate_safe_distance(
                    v, vl, lead.vehicle_param.get("a_min"), self.ego.vehicle_param.get("a_min"),
                    self.ego.vehicle_param.get("t_react"))
                rob_min = gap0 - d_hi - dsafe(v_up)
                rob_max = gap0 - d_lo - dsafe(v_lo)
                val = T_ if rob_min > 0 else (F_ if rob_max < 0 else U_)
        elif pred == "keeps_lane_speed_limit":
            s_lo, s_up, _, _ = self.box
            lo = int(np.searchsorted(self.s_nom, s_lo[k], side="right")) - 1
            hi = int(np.searchsorted(self.s_nom, s_up[k], side="left"))
            if lo < 0 or hi > self.T:
                return U_
            p = self.preds[pred]
            lims = [p.get_speed_limit(self.world, self.tc + j, [self.ego_id]) for j in range(lo, hi + 1)]
            lims = [np.inf if l is None else float(l) for l in lims]
            eps = getattr(p, "eps", 0.0)
            val = T_ if min(lims) + eps - v_up >= 0 else (F_ if max(lims) + eps - v_lo < 0 else U_)
        else:
            return U_     # linear predicates: the interval does not bound a; v-bounds are LP rows
        if not positive and val != U_:
            val = F_ if val == T_ else T_
        return val

    # --- one candidate ------------------------------------------------------
    def analyze(self, kw, mode, eta_safe_times, eta_lead):
        """Return (labels per instance, counters)."""
        t_start = time.perf_counter()
        tm0 = Counter(self.tm)
        self.setup_candidate(kw, mode)
        labels = {}
        cnt = Counter()
        unified = 0
        insts = self.instances()
        by_step = {}
        for inst in insts:
            by_step.setdefault((inst[0], inst[1]), []).append(inst)

        def decide(inst):
            rule, t, _g, pred, a1, pos = inst
            if not self.changes(pred, t, self.T):
                return "L1_time", self.xi0(pred, t, a1, pos)
            trend = literal_trend(pred, pos, mode)
            if trend != 0:
                v0 = self.xi0(pred, t, a1, pos)
                if (trend > 0 and v0 == T_) or (trend < 0 and v0 == F_):
                    return "L2_monotone", v0
            if pred == "keeps_safe_distance_prec" and a1 == eta_lead and t in eta_safe_times:
                return "L3_eta", T_ if pos else F_
            if SIGNATURES[pred]["linear"]:
                return "linear", U_
            return None, None

        for (rule, t), lits in by_step.items():
            for inst in lits:
                if self.changes(inst[3], t, self.T):
                    unified += 1
            if rule == "R_G3":
                vals = []
                for inst in lits:
                    lab, val = decide(inst)
                    if lab is None:
                        lab, val = "PVE", self.pve(inst[3], t, inst[4], inst[5])
                        cnt[("PVE_result", val)] += 1
                        cnt[("pve_call", inst[3])] += 1
                    labels[inst] = (lab, val)
                    vals.append(val)
                cnt[("step", rule, self.step_class(lits, labels))] += 1
                continue
            # R_G2, lazy: precedes first, then the justification
            top = []
            for inst in lits:
                if inst[3] == "brakes_abruptly":
                    lab, val = decide(inst)
                    labels[inst] = (lab, val)
                    top.append(val)
            groups = {}
            for inst in lits:
                if inst[3] != "brakes_abruptly":
                    groups.setdefault(inst[2], {})[inst[3]] = inst
            for a1, g in groups.items():
                pi = g["precedes"]
                lab, val = decide(pi)
                if lab is None:
                    if t not in self._leader_cache:
                        cnt[("pve_call", "leader_set")] += 1
                    lab, val = "PVE", self.pve("precedes", t, a1, True)
                    cnt[("PVE_result", val)] += 1
                labels[pi] = (lab, val)
                if val == F_:
                    for p in ("keeps_safe_distance_prec", "rel_brakes_abruptly"):
                        labels[g[p]] = ("skipped", None)
                    top.append(F_)
                    continue
                just = []
                for p in ("keeps_safe_distance_prec", "rel_brakes_abruptly"):
                    li = g[p]
                    l2, v2 = decide(li)
                    if l2 is None:
                        l2, v2 = "PVE", self.pve(p, t, a1, False)
                        cnt[("PVE_result", v2)] += 1
                        cnt[("pve_call", p)] += 1
                    labels[li] = (l2, v2)
                    just.append(v2)
                top.append(and3([val, or3(just)]))
            cnt[("step", rule, "T" if or3(top) == T_ else self.step_class(lits, labels))] += 1

        for inst, (lab, _v) in labels.items():
            cnt[("label", inst[0], inst[3], lab)] += 1
        cnt[("unified_pve",)] = unified
        cnt[("instances",)] = len(insts)
        self.tm["filtered_total"] += time.perf_counter() - t_start
        self.tm["filtered_pve"] += self.tm["pve"] - tm0["pve"]
        self.tm["filtered_xi0"] += self.tm["xi0"] - tm0["xi0"]
        # baseline: every instance the repair can change, evaluated on its own
        # (no leader cache shared between vehicles)
        t_u = time.perf_counter()
        for inst in insts:
            if self.changes(inst[3], inst[1], self.T):
                self._leader_cache = {}
                self.pve(inst[3], inst[1], inst[4], inst[5])
        self.tm["unified_total"] += time.perf_counter() - t_u
        return labels, cnt

    @staticmethod
    def step_class(lits, labels):
        """T: no constraint; linear: only linear literals left open (LP rows);
        undecided: a non-linear literal is still U."""
        vals = [labels[i] for i in lits]
        if any(lab == "PVE" and v == U_ for lab, v in vals):
            return "undecided"
        if all(v == T_ for _lab, v in vals if v is not None):
            return "T"
        return "linear"

    def check(self, labels, states, helper):
        """Compare decided values with the repaired trajectory; returns mismatches."""
        world = copy.deepcopy(self.world)
        ego_w = world.vehicle_by_id(self.ego_id)
        helper.update_ego_vehicle(world.road_network, ego_w, states, 0, world.dt)
        bad, checked = [], 0
        for (rule, t, _g, pred, a1, pos), (lab, val) in labels.items():
            if val not in (T_, F_):
                continue
            try:
                actual = self.value(world, pred, t, a1, pos)
            except Exception:
                continue
            checked += 1
            if actual != val:
                # every literal occurs positively in the NNF: deciding F where the
                # trajectory has T only strengthens the constraint (conservative);
                # deciding T where it has F can drop a needed constraint (unsound)
                kind = "conservative" if val == F_ else "unsound"
                bad.append([rule, t, pred, a1, pos, lab, val, actual, kind])
        return checked, bad


def time_real_pve(rep, an, labels, out):
    """Cost of the repairer's own PVE (SemanticINPredicateRegionBuilder.estimate_frame)
    on the R_G2 instances it supports, one call per instance the repair can change."""
    try:
        t0 = time.perf_counter()
        had = getattr(rep, "_semantic_in_region_builder", None) is not None
        builder, _ = rep._ensure_semantic_in_region_builder()
        out["real_builder_setup"] = 0.0 if had else time.perf_counter() - t0
        n, n_by, tot = 0, Counter(), 0.0
        for (rule, t, _g, pred, a1, pos), _lv in labels.items():
            if rule != "R_G2" or not an.changes(pred, t, an.T):
                continue
            if not builder.supports_evaluator(an.preds[pred]):
                continue
            ids = (an.ego_id,) if a1 is None else (an.ego_id, a1)
            t1 = time.perf_counter()
            builder.estimate_frame(an.preds[pred], pred, int(t), ids)
            tot += time.perf_counter() - t1
            n += 1
            n_by[pred] += 1
        out["real_pve_calls"] = n
        out["real_pve_calls_by"] = dict(n_by)
        out["real_pve_time"] = tot
        if not had:
            rep._semantic_in_region_builder = None
            rep._semantic_in_region_context = None
    except Exception as exc:
        out["real_pve_error"] = f"{type(exc).__name__}: {exc}"[:300]


def run(scenario_id, ego_id, target="R_G1"):
    from multirule_demo.common import (INTERSTATE_RULES, build_config, make_audit_monitor,
                                       populate_acceleration, retrieve_ego_vehicle, rule_traces,
                                       satisfied, STLRuleMonitor)
    from multirule_demo.preserving_repairer import PreservingVPRepairer
    from crrepairer.repairer.vp_repairer import VPTrajectoryRepairer

    out = {"scenario": scenario_id, "ego_id": ego_id, "target": target}
    cfg = build_config(scenario_id, ego_id, [target])
    ego = retrieve_ego_vehicle(cfg)
    populate_acceleration(ego, cfg.scenario.dt)
    audit = make_audit_monitor(scenario_id, ego_id, INTERSTATE_RULES, cfg.scenario)
    helper = VPTrajectoryRepairer.__new__(VPTrajectoryRepairer)
    orig = rule_traces(audit, helper, ego_id)
    sat0 = [r for r in INTERSTATE_RULES if satisfied(orig[r][1])]
    guards = [r for r in sat0 if r != target]
    out["guards"] = guards
    if target in sat0:
        out["status"] = "target_not_violated"
        return out
    mon = STLRuleMonitor(cfg)
    end_time = max(s.time_step for s in ego.prediction.trajectory.state_list)
    records = []

    class Probe(PreservingVPRepairer):
        def _solve_velocity_planning_lp(self, **kw):
            mode = kw.get("repair_mode", "deceleration")
            if mode == "deceleration":
                coupled = getattr(self, "_vp_coupled_sv_upper_constraints", ()) or ()
                lead = self.rule_monitor.other_id
                if isinstance(lead, (list, tuple)):
                    lead = lead[0] if lead else None
                key = (tuple(map(str, self._model or ())),
                       tuple((int(k), round(float(c), 6), round(float(u), 4)) for k, c, u in coupled),
                       np.asarray(kw["smax"], float).round(4).tobytes(),
                       np.asarray(kw["vmax"], float).round(4).tobytes())
                if not records or records[-1]["key"] != key:
                    t_probe = time.perf_counter()
                    if not hasattr(self, "_analyzer"):
                        self._analyzer = Analyzer(audit, ego_id, guards, self.tc, end_time)
                        self._analyzer.precompute_xi0()
                    eta_times = {int(self.tc) + int(k) + 1 for k, _c, _u in coupled}
                    labels, cnt = self._analyzer.analyze(kw, mode, eta_times, lead)
                    records.append({"key": key, "labels": labels, "cnt": cnt})
                    if len(records) == 1:
                        time_real_pve(self, self._analyzer, labels, out)
                    # the probe runs inside the repairer's 'lp' stage: remember
                    # its time so that it can be subtracted from core_runtime
                    self._probe_time = getattr(self, "_probe_time", 0.0) + time.perf_counter() - t_probe
            return super()._solve_velocity_planning_lp(**kw)

    rep = Probe(mon, ego, cfg, audit_monitor=audit, guard_rules=guards, method="residual")
    t_rep = time.perf_counter()
    traj = rep.repair(check_flag=True)
    out["repair_wall_incl_probe"] = time.perf_counter() - t_rep
    probe = getattr(rep, "_probe_time", 0.0)
    out["probe_time"] = probe
    out["runtime_breakdown"] = {k: float(v) for k, v in rep.runtime_breakdown.items()}
    out["core_runtime_excl_probe"] = float(rep.core_runtime) - probe   # without monitor validation
    out["residual_time"] = float(rep.stats.get("residual_time", 0.0))
    if hasattr(rep, "_analyzer"):
        out["timing"] = dict(rep._analyzer.tm)
    out["status"] = "ok" if traj is not None else "repair_failed"
    out["candidates"] = len(records)
    total = Counter()
    for r in records:
        total.update(r["cnt"])
    out["counts"] = {"|".join(map(str, k)): v for k, v in total.items()}
    if records:
        out["first"] = {"|".join(map(str, k)): v for k, v in records[0]["cnt"].items()}
    if traj is not None and records:
        checked, bad = rep._analyzer.check(records[-1]["labels"], traj.state_list, helper)
        out["check_checked"] = checked
        out["check_mismatch"] = bad[:50]
        out["check_mismatch_n"] = len(bad)
        out["check_unsound_n"] = sum(b[-1] == "unsound" for b in bad)
        out["check_mismatch_by"] = dict(Counter(f"{b[5]}:{b[-1]}" for b in bad))
    return out


def load_cases():
    cases = []
    for name, cohort in (("highd_stress_cases.csv", "stress"), ("highd_control_cases.csv", "control")):
        with open(HERE / "data" / name) as f:
            for r in csv.DictReader(f):
                if r["target"] == "R_G1" and r.get("mode", "deceleration") == "deceleration":
                    cases.append((r["scenario_id"], int(r["ego_id"]), cohort))
    return cases


def run_one(case, timeout):
    scen, ego, cohort = case
    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONPATH=str(REPO),
               MPLCONFIGDIR=os.environ.get("MPLCONFIGDIR", "/tmp/mpl"))
    try:
        p = subprocess.run([PY, "-m", "multirule_demo.filter_stats", scen, str(ego)],
                           cwd=REPO, env=env, capture_output=True, text=True, timeout=timeout)
        line = next((l for l in p.stdout.splitlines() if l.startswith("__CASE__=")), None)
        res = json.loads(line[len("__CASE__="):]) if line else {
            "scenario": scen, "ego_id": ego, "status": "no_output", "stderr": p.stderr[-1500:]}
    except subprocess.TimeoutExpired:
        res = {"scenario": scen, "ego_id": ego, "status": "timeout"}
    res["cohort"] = cohort
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario", nargs="?")
    ap.add_argument("ego", nargs="?", type=int)
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--out", default=str(HERE / "results" / "filter_stats.jsonl"))
    args = ap.parse_args()
    if not args.batch:
        try:
            res = run(args.scenario, args.ego)
        except Exception as exc:
            res = {"scenario": args.scenario, "ego_id": args.ego, "status": "crash",
                   "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-2000:]}
        print("__CASE__=" + json.dumps(res, default=str))
        return
    cases = load_cases()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f, ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(run_one, c, args.timeout): c for c in cases}
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            f.write(json.dumps(res) + "\n")
            f.flush()
            print(f"[{i}/{len(cases)}] {res['scenario']}/{res['ego_id']}: {res.get('status')} "
                  f"mismatch={res.get('check_mismatch_n')}", flush=True)


if __name__ == "__main__":
    main()
