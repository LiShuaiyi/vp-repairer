"""Preservation of previously satisfied interstate rules (idea A, steps 1-3).

Step 1, exemption check (rule level).
   Deceleration-mode VP repair enforces s_k <= s_k^init and v_k <= v_k^init, so
   every repaired state lies in [s_dec, s^0] x [v_dec, v^0].  NNF formulas are
   monotone in the truth values of their proposition instances (a proposition
   or its negation at one time step).  A satisfied rule whose instances can
   only go from false to true on that interval therefore stays satisfied: it
   is exempt.  The demo uses a hand-written table (the scenario-independent
   corollary); the general check evaluates each instance with the PVE.

Steps 2-3, reduced constraints (step level) for the non-exempt rules.
   Every proposition instance of the rule's bounded unrolling is decided
   true / false / undecided over the candidate interval (the candidate's s/v
   bounds intersected with the maximum braking or acceleration simulation and
   the direction bound) and substituted.  Same-direction bounds on one
   variable are merged.  For R_G2 the reduced constraint at each step is a
   single linear lower bound on the acceleration, so the LP stays an LP.
   R_G3 is exempt under deceleration; under acceleration its reduced
   constraint is one upper bound v_k <= limit per step.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from crmonitor.predicates.position import PredPreceding

# --- 1. exemption check (hand-written table) --------------------------------

# Literal occurrences of the NNF of each rule (crmonitor/traffic_rules_rtamt.yaml).
#   "+p": p occurs positively, "-p": p occurs negated.
RULE_LITERALS = {
    # A a1: (in_front & in_same_lane & !once(cut_in & prev !cut_in)) -> safe
    "R_G1": ["-in_front_of", "-in_same_lane", "+cut_in", "-cut_in", "+keeps_safe_distance_prec"],
    # brakes_abruptly -> E a1: precedes & (!safe | !rel_brakes_abruptly)
    "R_G2": ["-brakes_abruptly", "+precedes", "-keeps_safe_distance_prec", "-rel_brakes_abruptly"],
    "R_G3": ["+keeps_lane_speed_limit", "+keeps_type_speed_limit", "+keeps_fov_speed_limit",
             "+keeps_brake_speed_limit"],
}

# Literal occurrences that stay true when true under deceleration repair
# (s' <= s0, v' <= v0, other traffic participants fixed):
#   +keeps_safe_distance_prec : gap grows, safe distance shrinks with v -> stays true
#   +keeps_*_speed_limit       : v' <= v0 <= limit (lane limit assumed constant
#                                along the reachable s-interval)
#   +in_front_of               : the other vehicle stays ahead
# Everything else (acceleration predicates, lane membership along s, precedes,
# negated distance) can flip in either direction.
DECEL_PRESERVED = {
    "+keeps_safe_distance_prec",
    "+keeps_lane_speed_limit", "+keeps_type_speed_limit", "+keeps_fov_speed_limit",
    "+keeps_brake_speed_limit",
    "+in_front_of",
}

# Acceleration repair (s' >= s0, v' >= v0), the reverse direction: only the
# negated distance-type literals stay true when true; safe distance and speed
# limits are no longer exempt.
ACCEL_PRESERVED = {
    "-keeps_safe_distance_prec",
    "-in_front_of",
}


def polarity_classification(rules, mode="deceleration"):
    """Return {rule: (is_exempt, non_exempt_literals)}."""
    preserved = DECEL_PRESERVED if mode == "deceleration" else ACCEL_PRESERVED
    out = {}
    for r in rules:
        lits = RULE_LITERALS.get(r)
        if lits is None:
            out[r] = (False, ["<unknown rule>"])
            continue
        non_exempt = [l for l in lits if l not in preserved]
        out[r] = (not non_exempt, non_exempt)
    return out


# --- 2. reduced constraint for R_G2 -----------------------------------------

TRUE, FALSE, UNKNOWN = "T", "F", "U"


@dataclass
class StepResidual:
    time_step: int
    lead_id: Optional[int]
    precedes: str            # three-valued value of precedes(ego, lead)
    not_safe: str            # three-valued value of !keeps_safe_distance_prec(ego, lead)
    lower_bound: Optional[float]   # acceleration lower bound, None = no row needed
    exact: bool              # reduced constraint equivalent to R_G2 on the candidate interval
    # undecided on the candidate interval: eager mode keeps only the disjunct
    # ``lower_bound``, lazy mode leaves it to the monitor and adds a constraint
    # only on violation
    lazy: bool = False
    reason: str = ""          # why the step is undecided ("overtaken" / "lanes")


@dataclass
class G2Residual:
    steps: List[StepResidual] = field(default_factory=list)

    def bounds_by_time(self, eager_undecided=True) -> Dict[int, float]:
        return {s.time_step: s.lower_bound for s in self.steps
                if s.lower_bound is not None and (eager_undecided or not s.lazy)}

    def stats(self):
        n = len(self.steps)
        return {
            "steps": n,
            "discharged": sum(s.lower_bound is None for s in self.steps),
            "exact_linear_bounds": sum(s.lower_bound is not None and s.exact for s in self.steps),
            "exact_steps": sum(s.exact for s in self.steps),
            "undecided_steps": sum(s.lazy for s in self.steps),
            "strengthened_steps": sum(not s.exact for s in self.steps),
        }


def deceleration_envelope(initial_s, initial_v, initial_a, amin, jmin, dt, T):
    """Jerk-limited maximum braking simulation (paper Sec. III-B).

    Index k corresponds to LP index k, i.e. absolute time tc + k + 1.
    """
    s_lo, v_lo = np.zeros(T), np.zeros(T)
    s, v, a = float(initial_s), float(initial_v), float(initial_a or 0.0)
    for k in range(T):
        a = max(amin, a + jmin * dt)
        v_new = max(0.0, v + a * dt)
        s += 0.5 * (v + v_new) * dt
        v = v_new
        s_lo[k], v_lo[k] = s, v
    return s_lo, v_lo


def _safe_distance(v_follow, v_lead, a_min_lead, a_min_follow, t_react):
    return (v_lead ** 2) / (-2 * abs(a_min_lead)) - (v_follow ** 2) / (-2 * abs(a_min_follow)) + v_follow * t_react


class Xi0Geometry:
    """Per-time-step geometry of the original trajectory xi0 that the R_G2 reduced
    constraint reads: the same-lane vehicles with their signed distance to the ego
    (``PredPreceding._get_candidates``), the ego lanes, and the lead's state.

    It depends only on xi0 and the other vehicles, not on the repair candidate, and
    it is what the monitor computes when it evaluates xi0.  It is built once per
    case before the repair (``build``), so the reduced constraint of every candidate
    only does arithmetic on the candidate interval."""

    def __init__(self):
        self.same_lane = {}   # t -> [(d, veh)]
        self.lanes = {}       # t -> frozenset of lanelet ids, or None
        self.valid = {}       # t -> bool
        self.all_cands = {}   # t -> [(d, veh, frozenset of lane ids of veh)]

    @classmethod
    def build(cls, world, ego_id, t_from, t_to):
        geo = cls()
        ego = world.vehicle_by_id(ego_id)
        for t in range(int(t_from), int(t_to) + 1):
            ok = ego.is_valid(t)
            geo.valid[t] = ok
            if not ok:
                geo.lanes[t] = None
                continue
            geo.lanes[t] = frozenset(id(l) for l in ego.lanes_at_state(t))
            cands = PredPreceding._get_candidates(world, t, ego)
            geo.same_lane[t] = [(d, veh) for d, veh, _lane, same in cands if same]
            geo.all_cands[t] = _all_candidates(cands, t)
        return geo


def _all_candidates(cands, t):
    return [(d, veh, frozenset(id(l) for l in veh.lanes_at_state(t))) for d, veh, _lane, _same in cands]


def _leader_set_bound(all_cands, lane_sets, r_min, r_max, v_lo, v_up, t, a_abrupt, margin,
                      a_min_ego, t_react, forced_safe_lead=None, forced=False):
    """Acceleration lower bound that makes R_G2 hold at step t for every vehicle that
    can be the preceding vehicle on the candidate interval (or for no preceding
    vehicle).  ``lane_sets``: the ego lane sets reachable on the candidate s-range;
    the ego is r in [r_min, r_max] behind its xi0 position.  Returns (bound or None
    if no row is needed, set of possible leader ids, whether 'no leader' is possible)."""
    bounds, leaders, none_possible = [], set(), False
    for lanes in lane_sets:
        same = sorted((d, veh) for d, veh, vl in all_cands if lanes & vl)
        same = [(d, veh) for d, veh in same if d + r_max >= 0.0]   # can be ahead for some r
        if not any(d + r_min >= 0.0 for d, _ in same):
            none_possible = True   # at r = r_min nothing is ahead
        # the leader at retreat r is the vehicle with the smallest d >= -r
        for i, (d_l, lead) in enumerate(same):
            r_a = max(r_min, -d_l)
            # a vehicle further behind (smaller d) takes over once r >= -d_prev
            r_b = r_max
            if i > 0:
                r_b = min(r_b, -same[i - 1][0])
            if r_a > r_b:
                continue
            leaders.add(lead.id)
            v_lead = float(lead.states_cr[t].velocity)
            a_lead = getattr(lead.states_cr[t], "acceleration", None)
            a_lead = 0.0 if a_lead is None else float(a_lead)
            a_min_lead = lead.vehicle_param.get("a_min")
            rob_max = d_l + r_b - _safe_distance(v_lo, v_lead, a_min_lead, a_min_ego, t_react)
            justified = rob_max < 0.0 and not (forced and lead.id == forced_safe_lead)
            if not justified:
                bounds.append(a_abrupt + min(0.0, a_lead) + margin)
    if none_possible:
        bounds.append(a_abrupt + margin)
    return (max(bounds) if bounds else None), leaders, none_possible


def g2_residual(world, ego_id, tc, lp_kwargs, a_abrupt, margin=0.02,
                forced_safe_steps=(), forced_safe_lead=None, only_times=None,
                geometry=None, leader_set=False) -> G2Residual:
    """Reduced constraint of R_G2 for a deceleration candidate.

    R_G2 at step t (crmonitor semantics):
        a_t >= a_ab  or  E a1: precedes(ego,a1) and (!safe(ego,a1) or a_t >= a_a1 + a_ab)

    The candidate interval at LP index k is
        s in [max(smin_k, s_dec_k), min(smax_k, s_hat_k)],
        v in [max(vmin_k, v_dec_k), min(vmax_k, v_hat_k)].
    precedes and !safe are decided true / false / undecided over this
    interval; acceleration propositions stay symbolic (they become LP rows).
    The target candidate's own coupled rows s_k + c v_k <= ub (a sound inner
    approximation of keeps_safe_distance_prec w.r.t. ``forced_safe_lead``) are
    also used to decide: on ``forced_safe_steps`` !safe is definitely false.
    An undecided justification is dropped (only the acceleration disjuncts are
    kept), which can only make the constraint stronger, so the bound is sound
    in every case and equivalent to R_G2 whenever nothing was dropped.
    """
    T = len(lp_kwargs["s_hat"])
    dt = float(lp_kwargs["dt"])
    s_hat = np.asarray(lp_kwargs["s_hat"], float)
    v_hat = np.asarray(lp_kwargs["v_hat"], float)
    smin = np.asarray(lp_kwargs["smin"], float)
    smax = np.asarray(lp_kwargs["smax"], float)
    vmin = np.asarray(lp_kwargs["vmin"], float)
    vmax = np.asarray(lp_kwargs["vmax"], float)
    s_dec, v_dec = deceleration_envelope(
        lp_kwargs["initial_s"], lp_kwargs["initial_v"], lp_kwargs.get("initial_a"),
        float(lp_kwargs["amin"]), float(lp_kwargs["jmin"]), dt, T,
    )
    s_lo = np.maximum(np.where(np.isfinite(smin), smin, -np.inf), s_dec)
    s_up = np.minimum(smax, s_hat)
    v_lo = np.maximum(np.where(np.isfinite(vmin), vmin, 0.0), v_dec)
    v_up = np.minimum(vmax, v_hat)

    ego = world.vehicle_by_id(ego_id)
    a_min_ego = ego.vehicle_param.get("a_min")
    t_react = ego.vehicle_param.get("t_react")

    # Along the fixed path the ego's lane membership is a function of s.  The
    # nominal trajectory visits position s_nom(t') at time t', so the lanes the
    # ego can occupy at step k are those of every t' whose nominal position lies
    # in (or just below) the candidate s-interval.
    s_nom = np.concatenate([[float(lp_kwargs["initial_s"])], s_hat])     # times tc, tc+1, ...
    lane_cache = {}

    def nominal_lane(j):
        if geometry is not None and (int(tc) + j) in geometry.lanes:
            return geometry.lanes[int(tc) + j]
        if j not in lane_cache:
            lane_cache[j] = (frozenset(id(l) for l in ego.lanes_at_state(int(tc) + j))
                             if ego.is_valid(int(tc) + j) else None)
        return lane_cache[j]

    class _Lanes:
        def __getitem__(self, j):
            return nominal_lane(j)
    nominal_lanes = _Lanes()

    def lanes_stable(k):
        lo = int(np.searchsorted(s_nom, s_lo[k], side="right")) - 1
        hi = int(np.searchsorted(s_nom, s_up[k], side="right")) - 1
        seen = {nominal_lanes[j] for j in range(max(lo, 0), min(hi, T) + 1)}
        return len(seen) == 1 and nominal_lanes[k + 1] in seen

    res = G2Residual()
    for k in range(T):
        t = int(tc) + k + 1
        if only_times is not None and t not in only_times:
            continue
        if geometry is not None and t in geometry.valid:
            if not geometry.valid[t]:
                continue
            same_lane = geometry.same_lane[t]
        else:
            if not ego.is_valid(t):
                continue
            cands = PredPreceding._get_candidates(world, t, ego)
            same_lane = [(d, veh) for d, veh, _lane, same in cands if same]
        retreat_max = max(0.0, float(s_hat[k] - s_lo[k]))   # how far behind the original ego can be
        retreat_min = max(0.0, float(s_hat[k] - s_up[k]))
        ahead = [(d, veh) for d, veh in same_lane if d >= 0.0]
        # vehicles the ego could fall behind (they would become 'preceding')
        overtaken = [(d, veh) for d, veh in same_lane if -retreat_max <= d < 0.0]

        if overtaken or not lanes_stable(k):
            # identity of the preceding vehicle not fixed on the candidate interval
            reason = "overtaken" if overtaken else "lanes"
            if leader_set:
                # one row valid for every possible preceding vehicle (and for none)
                lo = int(np.searchsorted(s_nom, s_lo[k], side="right")) - 1
                hi = int(np.searchsorted(s_nom, s_up[k], side="right")) - 1
                lane_sets = {nominal_lanes[j] for j in range(max(lo, 0), min(hi, T) + 1)}
                lane_sets.add(nominal_lanes[k + 1])
                lane_sets.discard(None)
                if geometry is not None and t in geometry.all_cands:
                    all_c = geometry.all_cands[t]
                else:
                    all_c = _all_candidates(PredPreceding._get_candidates(world, t, ego), t)
                lb, _leaders, _none = _leader_set_bound(
                    all_c, lane_sets, retreat_min, retreat_max, float(v_lo[k]), float(v_up[k]), t,
                    a_abrupt, margin, a_min_ego, t_react, forced_safe_lead,
                    forced=(k in forced_safe_steps))
                res.steps.append(StepResidual(t, None, UNKNOWN, UNKNOWN, lb, exact=False,
                                              lazy=False, reason=reason + "+leader_set"))
                continue
            res.steps.append(StepResidual(t, None, UNKNOWN, UNKNOWN, a_abrupt + margin,
                                          exact=False, lazy=True, reason=reason))
            continue
        if not ahead:
            # precedes is definitely false for every a1: R_G2 forbids abrupt braking
            res.steps.append(StepResidual(t, None, FALSE, UNKNOWN, a_abrupt + margin, exact=True))
            continue

        dist_nom, lead = ahead[0]
        v_lead = float(lead.states_cr[t].velocity)
        a_lead = getattr(lead.states_cr[t], "acceleration", None)
        a_lead = 0.0 if a_lead is None else float(a_lead)
        a_min_lead = lead.vehicle_param.get("a_min")
        # safe-distance robustness is decreasing in (s, v): extremes at the interval corners
        rob_min = dist_nom + retreat_min - _safe_distance(v_up[k], v_lead, a_min_lead, a_min_ego, t_react)
        rob_max = dist_nom + retreat_max - _safe_distance(v_lo[k], v_lead, a_min_lead, a_min_ego, t_react)
        if rob_min > 0 or (k in forced_safe_steps and lead.id == forced_safe_lead):
            not_safe = FALSE
        elif rob_max < 0:
            not_safe = TRUE
        else:
            not_safe = UNKNOWN

        if not_safe == TRUE:
            # justification holds on the whole interval: R_G2 holds, no row
            res.steps.append(StepResidual(t, lead.id, TRUE, TRUE, None, exact=True))
            continue
        # a_t >= a_ab  or  a_t >= a_lead + a_ab   ==  a_t >= a_ab + min(0, a_lead)
        lb = a_abrupt + min(0.0, a_lead) + margin
        res.steps.append(StepResidual(t, lead.id, TRUE, not_safe, lb, exact=(not_safe == FALSE),
                                      lazy=(not_safe == UNKNOWN)))
    return res


def acceleration_rows(bounds_by_time, tc, T, dt):
    """Map {absolute time: a_lb} to LP rows on the velocity block.

    The repaired state at time tc+k+1 gets acceleration (v_{k+1}-v_k)/dt for
    k <= T-2 and the backward difference at k = T-1 (optimization.py).
    Returns a list of (k_from, k_to, lb*dt) meaning v_{k_to} - v_{k_from} >= lb*dt.
    """
    rows = {}
    for t, lb in bounds_by_time.items():
        k = int(t) - int(tc) - 1
        if not 0 <= k <= T - 1 or T < 2:
            continue
        pair = (k, k + 1) if k <= T - 2 else (T - 2, T - 1)
        rows[pair] = max(rows.get(pair, -np.inf), float(lb) * dt)
    return [(a, b, rhs) for (a, b), rhs in sorted(rows.items())]


# --- 3. candidate interval for either repair direction ----------------------

def acceleration_envelope(initial_s, initial_v, initial_a, amax, jmax, vmax_abs, dt, T):
    """Jerk-limited maximum acceleration simulation (reverse of the braking one)."""
    s_hi, v_hi = np.zeros(T), np.zeros(T)
    s, v, a = float(initial_s), float(initial_v), float(initial_a or 0.0)
    for k in range(T):
        a = min(amax, a + jmax * dt)
        v_new = min(vmax_abs, v + a * dt)
        s += 0.5 * (v + v_new) * dt
        v = v_new
        s_hi[k], v_hi[k] = s, v
    return s_hi, v_hi


def candidate_box(lp_kwargs, mode):
    """Per-LP-index candidate interval [s_lo, s_up] x [v_lo, v_up] that contains every
    trajectory the candidate LP can return (sound outer approximation)."""
    T = len(lp_kwargs["s_hat"])
    dt = float(lp_kwargs["dt"])
    s_hat = np.asarray(lp_kwargs["s_hat"], float)
    v_hat = np.asarray(lp_kwargs["v_hat"], float)
    smin = np.asarray(lp_kwargs["smin"], float)
    smax = np.asarray(lp_kwargs["smax"], float)
    vmin = np.asarray(lp_kwargs["vmin"], float)
    vmax = np.asarray(lp_kwargs["vmax"], float)
    init = (lp_kwargs["initial_s"], lp_kwargs["initial_v"], lp_kwargs.get("initial_a"))
    if mode == "deceleration":
        s_dec, v_dec = deceleration_envelope(*init, float(lp_kwargs["amin"]), float(lp_kwargs["jmin"]), dt, T)
        s_lo = np.maximum(np.where(np.isfinite(smin), smin, -np.inf), s_dec)
        s_up = np.minimum(smax, s_hat)
        v_lo = np.maximum(np.where(np.isfinite(vmin), vmin, 0.0), v_dec)
        v_up = np.minimum(vmax, v_hat)
    else:
        vcap = float(np.nanmax(np.where(np.isfinite(vmax), vmax, np.nan))) if np.isfinite(vmax).any() else 1e3
        s_acc, v_acc = acceleration_envelope(*init, float(lp_kwargs["amax"]), float(lp_kwargs["jmax"]), vcap, dt, T)
        s_lo = np.maximum(smin, s_hat)
        s_up = np.minimum(np.where(np.isfinite(smax), smax, np.inf), s_acc)
        v_lo = np.maximum(vmin, v_hat)
        v_up = np.minimum(np.where(np.isfinite(vmax), vmax, np.inf), v_acc)
    return s_lo, s_up, v_lo, v_up


# --- 4. reduced constraint for R_G1 -----------------------------------------

@dataclass
class G1Step:
    time_step: int
    k: int
    lead_id: Optional[int]
    antecedent: str
    safe: str
    row: Optional[tuple]       # (k, m, ub): s_k + m v_k <= ub, None = no row needed
    lazy: bool = False
    # exact convex form s_k - s_hat_k + d_safe(v_k) <= dist_nom - margin:
    # (k, dist_nom, v_lead, a_min_lead, a_min_ego, t_react)
    pair: Optional[tuple] = None


@dataclass
class G1Residual:
    steps: List[G1Step] = field(default_factory=list)

    def rows(self, eager_undecided=False):
        return [s.row for s in self.steps if s.row is not None and (eager_undecided or not s.lazy)]

    def pairs(self, eager_undecided=False):
        return [s.pair for s in self.steps if s.row is not None and (eager_undecided or not s.lazy)]

    def stats(self):
        return {
            "pairs": len(self.steps),
            "discharged": sum(s.row is None and not s.lazy for s in self.steps),
            "linear_rows": sum(s.row is not None and not s.lazy for s in self.steps),
            "undecided_steps": sum(s.lazy for s in self.steps),
        }


def safe_distance_chord(dist_nom, s_hat_k, v_lo, v_hi, v_lead, a_min_lead, a_min_ego, t_react, k, margin_s):
    """Sound linear inner approximation of keeps_safe_distance_prec on [v_lo, v_hi].

    Repaired gap = dist_nom - (s_k - s_hat_k); d_safe(v) is convex in v, so its
    chord over [v_lo, v_hi] lies above it:  s_k + m v_k <= ub  implies safe.
    """
    d = lambda v: _safe_distance(v, v_lead, a_min_lead, a_min_ego, t_react)
    if v_hi - v_lo > 1e-6:
        m = (d(v_hi) - d(v_lo)) / (v_hi - v_lo)
    else:
        m = v_lo / abs(a_min_ego) + t_react
    ub = dist_nom + s_hat_k - d(v_lo) + m * v_lo - margin_s
    return (k, float(m), float(ub))


def _ego_lanes(ego, t):
    return frozenset(id(l) for l in ego.lanes_at_state(t)) if ego.is_valid(t) else None


def g1_residual(world, ego_id, tc, lp_kwargs, mode, margin_s=0.05, only_times=None) -> G1Residual:
    """Reduced constraint of R_G1.

    R_G1 at t, for every a1:
        (in_front(ego,a1) & in_same_lane(ego,a1) & !excused_by_cut_in(a1)) -> safe(ego,a1)
    On a step whose ego lane set is stable over the candidate interval, lane
    membership and the cut-in excuse take their values on xi_0; in_front is
    decided over the interval's gap range.  A definitely true antecedent leaves
    the reduced constraint 'safe', which needs no row if the interval
    guarantees it and is otherwise linearised by the chord.  Unstable lane
    membership, an undecided in_front, or a pair that is unsafe on xi_0 but
    excused are left to the lazy step (monitor, constraint added on violation).
    """
    T = len(lp_kwargs["s_hat"])
    s_hat = np.asarray(lp_kwargs["s_hat"], float)
    s_lo, s_up, v_lo, v_up = candidate_box(lp_kwargs, mode)
    ego = world.vehicle_by_id(ego_id)
    a_min_ego = ego.vehicle_param.get("a_min")
    t_react = ego.vehicle_param.get("t_react")
    ego_len = float(getattr(ego.shape, "length", 5.0)) if hasattr(ego, "shape") else 5.0

    s_nom = np.concatenate([[float(lp_kwargs["initial_s"])], s_hat])
    nominal_lanes = [_ego_lanes(ego, int(tc) + j) for j in range(T + 1)]

    def lanes_stable(k):
        lo = int(np.searchsorted(s_nom, s_lo[k], side="right")) - 1
        hi = int(np.searchsorted(s_nom, s_up[k], side="right")) - 1
        seen = {nominal_lanes[j] for j in range(max(lo, 0), min(hi, T) + 1)}
        return len(seen) == 1 and nominal_lanes[k + 1] in seen

    res = G1Residual()
    for k in range(T):
        t = int(tc) + k + 1
        if only_times is not None and t not in only_times:
            continue
        if not ego.is_valid(t):
            continue
        back = max(0.0, float(s_hat[k] - s_lo[k]))     # ego can be this much behind nominal
        ahead = max(0.0, float(s_up[k] - s_hat[k]))    # ... or this much ahead
        stable = lanes_stable(k)
        for dist_nom, veh, _lane, same in PredPreceding._get_candidates(world, t, ego):
            if not same:
                continue
            gap_lo, gap_hi = dist_nom - ahead, dist_nom + back
            if gap_hi <= -(ego_len + 10.0) or gap_lo > 200.0:
                continue                      # far behind / far ahead: irrelevant
            if not stable:
                res.steps.append(G1Step(t, k, veh.id, UNKNOWN, UNKNOWN, None, lazy=True))
                continue
            if gap_hi <= 0.0:
                continue                      # in_front definitely false: no row
            v_lead = float(veh.states_cr[t].velocity)
            a_min_lead = veh.vehicle_param.get("a_min")
            row = safe_distance_chord(dist_nom, s_hat[k], v_lo[k], v_up[k], v_lead, a_min_lead,
                                      a_min_ego, t_react, k, margin_s)
            pair = (k, float(dist_nom), v_lead, a_min_lead, a_min_ego, t_react)
            if gap_lo <= 0.0:
                res.steps.append(G1Step(t, k, veh.id, UNKNOWN, UNKNOWN, row, lazy=True, pair=pair))
                continue
            rob_nom = dist_nom - _safe_distance(float(ego.states_cr[t].velocity), v_lead, a_min_lead,
                                                a_min_ego, t_react)
            if rob_nom < 0.0:
                # nominal antecedent must be false (G1 holds on xi_0): excused by a cut-in
                res.steps.append(G1Step(t, k, veh.id, UNKNOWN, FALSE, row, lazy=True, pair=pair))
                continue
            worst = gap_lo - _safe_distance(v_up[k], v_lead, a_min_lead, a_min_ego, t_react)
            if worst > 0.0:
                res.steps.append(G1Step(t, k, veh.id, TRUE, TRUE, None))
            else:
                res.steps.append(G1Step(t, k, veh.id, TRUE, UNKNOWN, row, pair=pair))
    return res


# --- 5. reduced constraint for R_G3 -----------------------------------------

@dataclass
class G3Step:
    time_step: int
    k: int
    v_limit: Optional[float]   # v_k <= v_limit, None = no limit applies
    lazy: bool = False         # lane limit undecided on the candidate interval


@dataclass
class G3Residual:
    steps: List[G3Step] = field(default_factory=list)

    def rows(self, eager_undecided=False):
        """(k, ub) meaning v_k <= ub."""
        return [(s.k, s.v_limit) for s in self.steps
                if s.v_limit is not None and (eager_undecided or not s.lazy)]

    def stats(self):
        return {
            "steps": len(self.steps),
            "linear_rows": sum(s.v_limit is not None and not s.lazy for s in self.steps),
            "undecided_steps": sum(s.lazy for s in self.steps),
        }


def speed_limit_predicates(audit_mon):
    """The speed-limit predicate evaluators the monitor uses for R_G3."""
    from crmonitor.predicates.velocity import PredGenericSpeedLimit
    if "R_G3" not in audit_mon._rules:
        return []
    found, seen = {}, set()
    stack = [(audit_mon._rule_eval[audit_mon._rules.index("R_G3")], 0)]
    while stack:
        obj, depth = stack.pop()
        if id(obj) in seen or depth > 8:
            continue
        seen.add(id(obj))
        if isinstance(obj, PredGenericSpeedLimit):
            found.setdefault(type(obj).__name__, obj)
            continue
        if isinstance(obj, dict):
            children = obj.values()
        elif isinstance(obj, (list, tuple, set)):
            children = obj
        else:
            children = getattr(obj, "__dict__", {}).values()
        stack.extend((c, depth + 1) for c in children
                     if not isinstance(c, (str, bytes, int, float, np.ndarray)))
    return list(found.values())


def g3_residual(world, ego_id, tc, lp_kwargs, mode, limit_predicates, margin_v=0.02,
                only_times=None) -> G3Residual:
    """Reduced constraint of R_G3.

    R_G3 at t: keeps_{lane,type,fov,brake}_speed_limit, each 'v_t <= limit + eps'.
    The type, fov and brake limits do not depend on the ego state.  The lane
    limit depends on the lanelets at the ego position; on the fixed path these
    are the lanelets of the nominal samples covering the candidate s range, so
    the minimum of their limits is the limit for every s in the range (exact
    when it is constant, sufficient otherwise).  A range that leaves the nominal
    samples is undecided.  The reduced constraint is one row v_k <= limit.
    ``limit_predicates`` are the monitor's speed-limit predicate evaluators.
    """
    T = len(lp_kwargs["s_hat"])
    s_hat = np.asarray(lp_kwargs["s_hat"], float)
    s_lo, s_up, _v_lo, _v_up = candidate_box(lp_kwargs, mode)
    ego = world.vehicle_by_id(ego_id)
    s_nom = np.concatenate([[float(lp_kwargs["initial_s"])], s_hat])
    times = [int(tc) + j for j in range(T + 1)]
    lane_pred = [p for p in limit_predicates if type(p).__name__ == "PredLaneSpeedLimit"]
    other_pred = [p for p in limit_predicates if p not in lane_pred]

    def limit(pred, t):
        try:
            v = pred.get_speed_limit(world, t, [ego_id])
        except (KeyError, IndexError):
            return None
        return None if v is None else float(v)

    res = G3Residual()
    for k in range(T):
        t = int(tc) + k + 1
        if only_times is not None and t not in only_times:
            continue
        if not ego.is_valid(t):
            continue
        limits = [l for l in (limit(p, t) for p in other_pred) if l is not None]
        lazy = False
        if lane_pred:
            lo = int(np.searchsorted(s_nom, s_lo[k], side="right")) - 1
            hi = int(np.searchsorted(s_nom, s_up[k], side="left"))
            if lo < 0 or hi > T:
                lazy = True       # range leaves the nominal samples: lane limit undecided
            lo, hi = max(lo, 0), min(hi, T)
            for j in range(lo, hi + 1):
                if ego.is_valid(times[j]):
                    l = limit(lane_pred[0], times[j])
                    if l is not None:
                        limits.append(l)
        ub = min(limits) - margin_v if limits else None
        res.steps.append(G3Step(t, k, ub, lazy=lazy))
    return res


# --- 6. generic LP rows -----------------------------------------------------

def sv_rows_to_generic(sv_rows, T):
    """(k, m, ub) meaning s_k + m v_k <= ub  ->  ({col: coef}, rhs)."""
    return [({k: 1.0, T + k: m}, ub) for k, m, ub in sv_rows]


def v_rows_to_generic(v_rows, T):
    """(k, ub) meaning v_k <= ub  ->  ({col: coef}, rhs)."""
    return [({T + k: 1.0}, ub) for k, ub in v_rows]


def accel_rows_to_generic(acc_rows, T):
    """(a, b, r) meaning v_b - v_a >= r  ->  ({col: coef}, rhs) with <=."""
    return [({T + b: -1.0, T + a: 1.0}, -r) for a, b, r in acc_rows]
