"""Is the monitor's tv the time at which the nominal violates the rule?

Three convention-free views on the nominal trajectory:
1. ``calc_tv_updated`` on the nominal itself (the exact check used for every
   repair candidate, pastification included);
2. the steps k at which the propositions, read with the code's own
   ``ttv_value`` convention (``seq[k + future_index]`` for the violating
   vehicle), make the rule's CNF false;
3. whether the CNF is satisfied by the ``ttv_value`` signs at tv.
"""
import contextlib, json, math, os, re, sys
import numpy as np
import sympy as sp
R = "/data_linux/Lab/commonroad-repairer-vp-demo-connectback"
sys.path[:0] = [R, R + "/examples"]
import batch_test_vp_repairer_all_rules_updated as batch
for name, val in [("VP_BRIDGE_MODE_ENV", "1"), ("VP_SAT_SOLVER_MODE_ENV", "domain_dpll"),
                  ("VP_BRIDGE_FIX_TERMINAL_ACCELERATION_ENV", "0"), ("VP_BRIDGE_TERMINAL_POSITION_TOLERANCE_ENV", "0"),
                  ("VP_BRIDGE_TERMINAL_VELOCITY_TOLERANCE_ENV", "0"), ("VP_HIGHD_APPEND_STEPS_ENV", "40"),
                  ("VP_HIGHD_ALLOW_PARTIAL_ENV", "1"), ("VP_HIGHD_BACKFILL_PREFIX_ENV", "1"), ("VP_HIGHD_TARGET_FINAL_STEP_ENV", "59")]:
    os.environ[getattr(batch, name)] = val
from connectback_demo.bench_theory import build
case = json.loads(sys.argv[1])
with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn):
    rep = build(case["group"], case, [-8.0, 3.0, -10.0, 10.0], False)
    m = rep.rule_monitor
    nominal = list(rep.ego_vehicle.prediction.trajectory.state_list)
    tv_check, other_check = rep.calc_tv_updated(nominal, rep.tc)
dt = float(rep.config.scenario.dt)
out = {"scenario_id": case["scenario_id"], "group": case["group"], "monitor_tv": m.tv_time_step,
       "future_time_step": int(m.future_time_step), "start": int(m._start_time_step),
       "nominal_check_tv_step": (tv_check / dt) if math.isfinite(tv_check) else str(tv_check),
       "nominal_check_other": other_check, "rules": {}}
for i, rule in enumerate(m._rules):
    tv = m.rule_to_tv[rule]
    other = m.rule_to_other_id[rule]
    formula = str(m.sat_formula_sep[rule])
    names = sorted(set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", formula)))
    symbols = {n: sp.Symbol(n) for n in names}
    expr = sp.sympify(formula, locals=symbols)
    props = [p for p in m.proposition_nodes if p is not None and p.source_rule == rule]
    seqs = {}
    for p in props:
        by_vehicle = m.all_props_all_ids_all[i].get(p.name, {})
        seq = m._safe_prop_sequence(by_vehicle, other, m._vehicle_id)
        fi = m._future_time_step if (p.name.startswith("once") and p.name[5:6] == p.name[7:8]) else 0
        seqs[p.alphabet[-1]] = (list(seq), fi)
    n = len(np.asarray(m.rob_rule[i]))
    false_steps = []
    for k in range(n):
        assign = {}
        for var, (seq, fi) in seqs.items():
            if 0 <= k + fi < len(seq) and math.isfinite(float(seq[k + fi])):
                assign[symbols[var]] = bool(float(seq[k + fi]) > 0)
        if len(assign) < len(seqs):
            continue
        if not bool(expr.subs(assign)):
            false_steps.append(k)
    ttv = {symbols[p.alphabet[-1]]: bool(p.ttv_value > 0) for p in props if p.alphabet[-1] in symbols}
    rr = np.asarray(m.rob_rule[i], dtype=float)
    out["rules"][rule] = {
        "tv": None if tv in (math.inf, -math.inf) else int(tv), "other": other,
        "rob_rule_first_negative": int(np.argmax(rr < 0)) if np.any(rr < 0) else None,
        "cnf_false_steps_for_other": false_steps[:12],
        "cnf_satisfied_by_ttv": bool(expr.subs(ttv)) if len(ttv) == len(names) else "partial",
    }
print("__TV__" + json.dumps(out, default=str))
