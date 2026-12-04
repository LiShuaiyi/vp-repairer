"""Lightweight per-rule robustness trace evaluator that bypasses
STLRuleMonitor's SAT abstraction (which fails on some IN scenarios)."""
import copy, sys, time
sys.path.insert(0, "/data_linux/Lab/commonroad-repairer-vp-demo-multirule")
sys.path.insert(1, "/tmp/claude-1000/-data-linux-Lab-commonroad-repairer-vp-demo-multirule/11e3f0c2-01d0-4f5f-b797-f6bfc615debd/scratchpad")
import run_one_vp as R
from crmonitor.evaluation.proposition_evaluation import PropositionRuleEvaluator
from crmonitor.evaluation.evaluation import get_evaluation_config, create_ego_vehicle_param
from crmonitor.common.world import get_world_config
import crrepairer.smt.monitor_wrapper as mw
from crrepairer.smt.monitor_wrapper import STLRuleMonitor
from crrepairer.utils.configuration import ScenarioType
from crrepairer.utils.repair import retrieve_ego_vehicle
from commonroad_mpr.utils.configuration_builder import ConfigurationBuilder as Cfg


def build_world(config):
    wc = get_world_config()
    from batch_test_vp_repairer_in3_in5_generated import patch_rtamt_bound_alignment_for_batch
    sys.path.insert(0, "/data_linux/Lab/commonroad-repairer-vp-demo-multirule/examples")
    orig = patch_rtamt_bound_alignment_for_batch(config)  # aligns 0.52s -> 0.6s for dt=0.2
    try:
        trc = mw.get_traffic_rule_config()
    finally:
        if orig is not None:
            mw.get_traffic_rule_config = orig
    wc["scenario"] = trc["traffic_rules_param"]["mpr_scenario"] = config.repair.scenario_type
    Cfg["common"]["scenario"] = config.repair.scenario_type
    if config.repair.scenario_type == ScenarioType.INTERSECTION:
        wc["intersection_road_network_param"]["map_type"] = config.repair.intersection_type
    trc["traffic_rules_param"]["use_mpr"] = False
    world = STLRuleMonitor._create_world_for_config(config, wc)
    world.vehicle_by_id(config.repair.ego_id).vehicle_param = create_ego_vehicle_param(
        get_evaluation_config().get("ego_vehicle_param"), world.dt)
    return world, trc


def traces(config, rules, states=None, helper=None):
    world, trc = build_world(config)
    ego_id = config.repair.ego_id
    if states is not None:
        helper.update_ego_vehicle(world.road_network, world.vehicle_by_id(ego_id), states, 0, world.dt)
    out = {}
    for rule in rules:
        try:
            ev = PropositionRuleEvaluator.create_from_config(world, ego_id, rule, traffic_rules_config=trc)
            tr = []
            ego = world.vehicle_by_id(ego_id)
            for _ in range(ego.start_time, ego.end_time + 1):
                tr.append(float(ev.update()))
            out[rule] = tr
        except Exception as exc:
            out[rule] = f"{type(exc).__name__}: {str(exc)[:120]}"
    return out


if __name__ == "__main__":
    p, ego, ref = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    rules = sys.argv[4].split(",")
    cfg = R.build_config(p, ego, rules, ref, "/tmp/claude-1000/-data-linux-Lab-commonroad-repairer-vp-demo-multirule/11e3f0c2-01d0-4f5f-b797-f6bfc615debd/scratchpad/out")
    e = retrieve_ego_vehicle(cfg); R.populate_acceleration(e, cfg.scenario.dt)
    t = time.time()
    res = traces(cfg, rules)
    print("WALL", time.time() - t)
    for r, v in res.items():
        print(r, v if isinstance(v, str) else ("first_neg", R.first_neg(v), "min", round(min(v), 4), "len", len(v)))
