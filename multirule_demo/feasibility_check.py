"""Exact (convex) feasibility check of 'repair target AND preserve R_G1' for a
failed acceleration candidate, with and without the one-sided direction bound.

The chord rows used in the LP are a sound but conservative linearisation of the
convex safe-distance constraint.  Here every definitely active G1 pair is
enforced exactly as  s_k + d_safe(v_k) <= dist_nom + s_hat_k  (convex in v), so

  * infeasible with the direction bound  -> no one-sided (acceleration) repair of
    this candidate preserves R_G1: an impossibility certificate for the class;
  * feasible without the direction bound -> a direction-free repair exists
    (research idea D).

Usage:
  python -m multirule_demo.feasibility_check DEU_LocationALower-34_54_T-1 11 R_G2
"""
import json
import sys

import cvxpy as cp
import numpy as np

from multirule_demo.common import (
    INTERSTATE_RULES, build_config, make_audit_monitor, populate_acceleration,
    retrieve_ego_vehicle, rule_traces, satisfied, STLRuleMonitor,
)
from multirule_demo.preservation import g1_residual
from multirule_demo.preserving_repairer import PreservingVPRepairer


def exact_problem(kw, pairs, a_lb, directional, a_ab_steps=None):
    T = len(kw["s_hat"])
    dt = float(kw["dt"])
    s_hat = np.asarray(kw["s_hat"], float)
    v_hat = np.asarray(kw["v_hat"], float)
    s = cp.Variable(T)
    v = cp.Variable(T)
    s0, v0, a0 = float(kw["initial_s"]), float(kw["initial_v"]), float(kw.get("initial_a") or 0.0)
    amax, jmin, jmax = float(kw["amax"]), float(kw["jmin"]), float(kw["jmax"])
    cons = [v >= 0, s[0] == s0 + 0.5 * (v0 + v[0]) * dt]
    cons += [s[1:] == s[:-1] + 0.5 * (v[:-1] + v[1:]) * dt]
    acc = cp.hstack([(v[0] - v0) / dt, (v[1:] - v[:-1]) / dt])
    cons += [acc <= amax, acc >= a_lb]
    jerk = cp.hstack([(acc[0] - a0) / dt, (acc[1:] - acc[:-1]) / dt])
    cons += [jerk <= jmax, jerk >= jmin]
    vmax = np.asarray(kw["vmax"], float)
    cons += [v[k] <= vmax[k] for k in range(T) if np.isfinite(vmax[k])]
    if directional:
        cons += [s >= s_hat, v >= v_hat]
    for k, dist_nom, v_lead, a_lead_min, a_ego_min, t_react in pairs:
        d = cp.square(v[k]) / (2 * abs(a_ego_min)) + t_react * v[k] - v_lead ** 2 / (2 * abs(a_lead_min))
        cons.append(s[k] - s_hat[k] + d <= dist_nom - 0.05)
    prob = cp.Problem(cp.Minimize(cp.sum(cp.abs(s - s_hat))), cons)
    prob.solve(solver=cp.CLARABEL if "CLARABEL" in cp.installed_solvers() else None)
    return prob.status, (None if s.value is None else (s.value, v.value))


def main(scenario_id, ego_id, target):
    cfg = build_config(scenario_id, ego_id, [target])
    ego = retrieve_ego_vehicle(cfg)
    populate_acceleration(ego, cfg.scenario.dt)
    audit = make_audit_monitor(scenario_id, ego_id, INTERSTATE_RULES, cfg.scenario)
    orig = rule_traces(audit, None, ego_id)
    guards = [r for r in INTERSTATE_RULES if r != target and satisfied(orig[r][1])]
    mon = STLRuleMonitor(cfg)
    a_lon_min0 = cfg.vehicle.qp_veh_config.a_lon_min
    rep = PreservingVPRepairer(mon, ego, cfg, audit_monitor=audit, guard_rules=guards, method="residual")
    traj = rep.repair()
    kw = rep._last_kw
    out = {"scenario": scenario_id, "ego_id": ego_id, "target": target, "guards": guards,
           "lp_repair_success": traj is not None, "last_mode": kw.get("repair_mode"),
           "a_lon_min_used": float(kw["amin"]), "a_lon_min_default": float(a_lon_min0)}
    cfg.vehicle.qp_veh_config.a_lon_min = a_lon_min0

    world = audit.world
    egov = world.vehicle_by_id(ego_id)
    res = g1_residual(world, ego_id, rep.tc, kw, kw.get("repair_mode"))
    pairs = []
    for st in res.steps:
        if st.antecedent == "T" and st.row is not None:
            veh = world.vehicle_by_id(st.lead_id)
            dist = next(d for d, v, _l, _s in __import__("crmonitor.predicates.position", fromlist=["x"])
                        .PredPreceding._get_candidates(world, st.time_step, egov) if v.id == st.lead_id)
            pairs.append((st.k, float(dist), float(veh.states_cr[st.time_step].velocity),
                          veh.vehicle_param.get("a_min"), egov.vehicle_param.get("a_min"),
                          egov.vehicle_param.get("t_react")))
    out["exact_g1_pairs"] = len(pairs)
    out["undecided_g1_steps"] = res.stats()["undecided_steps"]
    # R_G2 target realised as 'no abrupt braking' (a >= a_ab + 0.01), as in the VP extraction
    a_lb = float(kw["amin"])
    for directional in (True, False):
        status, sol = exact_problem(kw, pairs, a_lb, directional)
        key = "one_sided" if directional else "direction_free"
        out[key] = {"status": status}
        if sol is not None:
            out[key]["deviation_sum_abs_s"] = float(np.sum(np.abs(sol[0] - np.asarray(kw["s_hat"]))))
            out[key]["min_s_minus_s_hat"] = float(np.min(sol[0] - np.asarray(kw["s_hat"])))
            # validate the relaxed solution with the full monitor on all rules
            try:
                all_states = [ego.initial_state] + list(ego.prediction.trajectory.state_list)
                clcs, _ = rep._get_shared_trajectory_clcs(all_states)
                traj_x = rep._build_repaired_trajectory(all_states, clcs, sol[0], sol[1], float(kw["dt"]))
                after = rule_traces(audit, rep, ego_id, traj_x.state_list)
                out[key]["monitor_min"] = {r: round(min(v), 4) for r, (_m, v) in after.items()}
                out[key]["all_ok"] = satisfied(after[target][1]) and all(satisfied(after[g][1]) for g in guards)
            except Exception as exc:
                out[key]["monitor_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    print("__FEAS__=" + json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
