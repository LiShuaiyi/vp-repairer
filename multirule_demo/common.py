"""Shared helpers: configuration, monitors and full-trace rule audits."""
import copy
import math
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# crrepairer is also installed editable from another checkout; make sure this
# repository's copy wins.
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
os.chdir(REPO)

from crrepairer.smt.monitor_wrapper import STLRuleMonitor  # noqa: E402
from crrepairer.utils.configuration import RepairerConfiguration  # noqa: E402
from crrepairer.utils.repair import retrieve_ego_vehicle  # noqa: E402

HIGHD_ROOT = "/data_linux/Lab/highD-cr-scenarios/highD-repair/"
INTERSTATE_RULES = ("R_G1", "R_G2", "R_G3")


def build_config(scenario_id, ego_id, rules, sat_mode="domain_dpll", out_root=None):
    config = RepairerConfiguration()
    if out_root is not None:
        config.general.path_output = str(out_root) + "/"
        config.general.path_logs = str(Path(out_root) / "logs") + "/"
        config.general.path_figures = str(Path(out_root) / "figures") + "/"
    config.general.path_scenarios = HIGHD_ROOT
    config.general.set_path_scenario(scenario_id)
    config.update()
    config.repair.rules = list(rules)
    config.repair.ego_id = int(ego_id)
    config.repair.planner = 1
    config.repair.constraint_mode = 1
    config.repair.sat_solver_mode = sat_mode
    config.repair.use_mpr = False
    config.repair.use_mpr_derivative = False
    config.debug.show_plots = False
    # With several rules the default multiprocess evaluation reorders rules and
    # can dead-lock on a child exception.
    config.repair.multiproc = False
    config.update()
    return config


def populate_acceleration(ego_vehicle, dt):
    """R_G2 reads ``state.acceleration``; recorded highD states lack it."""
    states = ego_vehicle.prediction.trajectory.state_list
    for state, next_state in zip(states, states[1:]):
        state.acceleration = (next_state.velocity - state.velocity) / dt
    if len(states) >= 2:
        states[-1].acceleration = states[-2].acceleration


def make_audit_monitor(scenario_id, ego_id, rules, scenario):
    """Monitor over ``rules`` that shares the (already cropped) scenario."""
    cfg = build_config(scenario_id, ego_id, rules)
    cfg.scenario = scenario
    return STLRuleMonitor(cfg)


def rule_traces(audit_mon, helper, ego_id, states=None):
    """Full per-rule traces (no early stop) for the nominal trajectory
    (``states=None``) or a replacement ego state list.

    Robustness mode is used when possible; some predicates assert on repaired
    trajectories in robustness mode, so we fall back to Boolean mode (+1/-1).
    Returns {rule: (mode, [values])}.
    """
    out = {}
    for rule, ev in zip(audit_mon._rules, audit_mon._rule_eval):
        for mode in ("rob", "bool"):
            world = copy.deepcopy(audit_mon.world)
            ego_w = world.vehicle_by_id(ego_id)
            if states is not None:
                helper.update_ego_vehicle(world.road_network, ego_w, states, 0, world.dt)
            try:
                ev.reset(ego_w, world, audit_mon.start_time_step)
                if mode == "rob":
                    audit_mon.switch_to_robustness(ev)
                else:
                    audit_mon.switch_to_boolean(ev)
                vals = []
                while ev.current_time < ev.ego_vehicle.end_time:
                    vals.append(float(ev.update()))
                out[rule] = (mode, vals)
                break
            except AssertionError:
                continue
    return out


def satisfied(trace):
    return bool(trace) and min(trace) >= 0.0


def first_violation(trace):
    return next((i for i, v in enumerate(trace) if v < 0.0), None)


def summarize_traces(traces):
    return {
        r: {"mode": m, "min": (round(min(v), 5) if v else None), "first_violation": first_violation(v)}
        for r, (m, v) in traces.items()
    }


__all__ = [
    "REPO", "HIGHD_ROOT", "INTERSTATE_RULES", "build_config", "populate_acceleration",
    "make_audit_monitor", "rule_traces", "satisfied", "first_violation",
    "summarize_traces", "retrieve_ego_vehicle", "STLRuleMonitor", "math",
]
