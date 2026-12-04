#!/usr/bin/env python3
"""Scratch runner: one VP repair for one (scenario, ego, target rule), then
re-monitor ORIGINAL and REPAIRED ego trajectories under a set of other rules
(secondary-violation check).  Does not modify the repo.

Usage (cwd = repo root so `crrepairer` resolves to the demo repo):
  /data_linux/conda-envs/repairverse310_gpu/bin/python <this> \
      --scenario-path /data_linux/Lab/highD-cr-scenarios/highD-repair/DEU_LocationALower-34_37_T-1.xml \
      --ego-id 9 --rule R_G1 --monitor-rules R_G1,R_G2,R_G3
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

REPO = Path("/data_linux/Lab/commonroad-repairer-vp-demo-multirule")
sys.path.insert(0, str(REPO))
sys.path.insert(1, str(REPO / "examples"))

import numpy as np

from crrepairer.repairer.vp_repairer import VPTrajectoryRepairer
from crrepairer.smt.monitor_wrapper import STLRuleMonitor
import crrepairer.smt.monitor_wrapper as monitor_wrapper
from crrepairer.utils.configuration import RepairerConfiguration
from crrepairer.utils.repair import retrieve_ego_vehicle

INTERSECTION_RULES = {"R_IN1", "R_IN3", "R_IN3_hand_draft", "R_IN4", "R_IN5"}
RULE_DEFAULTS = {
    # rule: (planner, scenario_type, intersection_type, N_r, populate_acc)
    "R_G1": (1, None, None, None, False),
    "R_G2": (1, None, None, None, True),
    "R_G3": (1, None, None, None, False),
    "R_IN1": (2, "intersection", None, 20, False),
    "R_IN3": (2, "intersection", "dataset", 50, False),
    "R_IN3_hand_draft": (2, "intersection", "dataset", 50, False),
    "R_IN4": (1, "intersection", "dataset", 20, False),
    "R_IN5": (2, "intersection", "dataset", 149, False),
}


def build_config(scenario_path, ego_id, rules, ref_rule, out_root, n_r=None,
                 sat_mode="domain_dpll"):
    planner, stype, itype, default_nr, _ = RULE_DEFAULTS[ref_rule]
    config = RepairerConfiguration()
    config.general.path_output = str(out_root) + "/"
    config.general.path_logs = str(Path(out_root) / "logs") + "/"
    config.general.path_figures = str(Path(out_root) / "figures") + "/"
    p = Path(scenario_path)
    config.general.path_scenarios = str(p.parent) + "/"
    config.general.set_path_scenario(p.name)
    config.update()
    config.repair.rules = list(rules)
    config.repair.ego_id = int(ego_id)
    config.repair.planner = planner
    config.repair.constraint_mode = 1
    config.repair.allow_planner_fallback = True
    config.repair.sat_solver_mode = sat_mode
    config.repair.extend_acceleration_reference_path = True
    config.repair.use_mpr = False
    config.repair.use_mpr_derivative = False
    config.debug.show_plots = False
    # multiproc=True (default) evaluates each rule in a child Process; a child
    # exception leaves the parent blocked forever on Queue.get().
    config.repair.multiproc = False
    if stype:
        config.repair.scenario_type = stype
    if itype:
        config.repair.intersection_type = itype
    nr = n_r if n_r is not None else default_nr
    if nr is not None:
        config.repair.N_r = int(nr)
    config.update()
    return config


def populate_acceleration(ego_vehicle, dt):
    states = ego_vehicle.prediction.trajectory.state_list
    for state, next_state in zip(states, states[1:]):
        state.acceleration = (next_state.velocity - state.velocity) / dt


def make_monitor(config):
    try:
        from batch_test_vp_repairer_in3_in5_generated import (
            patch_rtamt_bound_alignment_for_batch,
        )
        orig = patch_rtamt_bound_alignment_for_batch(config)
    except Exception:
        orig = None
    try:
        return STLRuleMonitor(config)
    finally:
        if orig is not None:
            monitor_wrapper.get_traffic_rule_config = orig


def robustness_traces(monitor, ego_id, states=None, helper=None):
    """Full per-rule robustness trace (no early break) for original
    (states=None) or a replacement ego state list."""
    world = copy.deepcopy(monitor.world)
    if states is not None:
        ego = world.vehicle_by_id(ego_id)
        helper.update_ego_vehicle(world.road_network, ego, states, 0, world.dt)
    out = {}
    for rule, ev in zip(monitor._rules, monitor._rule_eval):
        ev.reset(world.vehicle_by_id(ego_id), world, monitor.start_time_step)
        monitor.switch_to_robustness(ev)
        trace = []
        while ev.current_time < ev.ego_vehicle.end_time:
            trace.append(float(ev.update()))
        out[rule] = trace
    return out


def first_neg(trace):
    for i, v in enumerate(trace):
        if v < 0:
            return i
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario-path", required=True)
    ap.add_argument("--ego-id", type=int, required=True)
    ap.add_argument("--rule", required=True,
                    help="target rule; comma-separated list = conjunction repair")
    ap.add_argument("--monitor-rules", default="")
    ap.add_argument("--n-r", type=int, default=None)
    ap.add_argument("--sat-mode", default="domain_dpll")
    ap.add_argument("--out", default="/tmp/claude-1000/-data-linux-Lab-commonroad-repairer-vp-demo-multirule/11e3f0c2-01d0-4f5f-b797-f6bfc615debd/scratchpad/out")
    ap.add_argument("--save-traj", default="")
    ap.add_argument("--multi-intersection-type", default="")
    args = ap.parse_args()

    t0 = time.time()
    target_rules = args.rule.split(",")
    rule = target_rules[0]
    config = build_config(args.scenario_path, args.ego_id, target_rules, rule,
                          args.out, args.n_r, args.sat_mode)
    ego = retrieve_ego_vehicle(config)
    if any(RULE_DEFAULTS[r][4] for r in target_rules):
        populate_acceleration(ego, config.scenario.dt)
    t_cfg = time.time()
    monitor = make_monitor(config)
    t_mon = time.time()
    result = {"scenario": Path(args.scenario_path).stem, "ego_id": args.ego_id,
              "rule": rule, "tv": monitor.tv_time_step,
              "violated_rules": monitor._violated_rules}
    repaired = None
    repairer = None
    if monitor.tv_time_step not in (-math.inf, math.inf):
        repairer = VPTrajectoryRepairer(monitor, ego, config)
        repaired = repairer.repair(check_flag=True)
        t_rep = time.time()
        result.update(
            success=repaired is not None,
            iterations=repairer.nr_iter,
            mode=repairer.successful_repair_mode,
            core_runtime=repairer.core_runtime,
            runtime_breakdown=repairer.runtime_breakdown,
            repair_wall=t_rep - t_mon,
        )
        if repaired is not None:
            upd, _ = repairer.calc_tv_updated(repaired.state_list, repairer.tc)
            result["updated_tv"] = upd
    else:
        t_rep = time.time()
        result["success"] = None
    result["config_wall"] = t_cfg - t0
    result["monitor_wall"] = t_mon - t_cfg

    # ---- secondary check under other rules: ONE monitor PER RULE ----
    # (a single multi-rule STLRuleMonitor runs out of single-letter SAT
    # symbols; the generated name 'as' is a Python keyword and sympy fails)
    mrules = [r for r in args.monitor_rules.split(",") if r]
    if mrules and repaired is not None:
        t_m2 = time.time()
        sec = {}
        for r in mrules:
            cfg2 = build_config(args.scenario_path, args.ego_id, [r], rule,
                                args.out, args.n_r, args.sat_mode)
            if args.multi_intersection_type:
                cfg2.repair.intersection_type = args.multi_intersection_type
                cfg2.update()
            ego2 = retrieve_ego_vehicle(cfg2)
            populate_acceleration(ego2, cfg2.scenario.dt)
            t_r = time.time()
            try:
                mon2 = make_monitor(cfg2)
                o = robustness_traces(mon2, args.ego_id)[r]
                n = robustness_traces(mon2, args.ego_id, repaired.state_list,
                                      helper=repairer)[r]
                sec[r] = {
                    "orig_first_violation": first_neg(o),
                    "rep_first_violation": first_neg(n),
                    "orig_min": min(o) if o else None,
                    "rep_min": min(n) if n else None,
                    "len": [len(o), len(n)],
                    "wall": time.time() - t_r,
                }
            except Exception as exc:
                import traceback; traceback.print_exc()
                sec[r] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}",
                          "wall": time.time() - t_r}
        result["multi_monitor_wall"] = time.time() - t_m2
        result["per_rule"] = sec
        result["secondary_violations"] = [
            r for r in mrules if r not in target_rules and "error" not in sec[r]
            and sec[r]["orig_first_violation"] is None
            and sec[r]["rep_first_violation"] is not None
        ]
    if args.save_traj and repaired is not None:
        rows = [dict(t=s.time_step, x=float(s.position[0]), y=float(s.position[1]),
                     v=float(s.velocity), a=float(getattr(s, "acceleration", 0.0)),
                     th=float(getattr(s, "orientation", 0.0)))
                for s in repaired.state_list]
        Path(args.save_traj).write_text(json.dumps(rows))
    result["total_wall"] = time.time() - t0
    print("__RESULT__=" + json.dumps(result, default=str))


if __name__ == "__main__":
    main()
