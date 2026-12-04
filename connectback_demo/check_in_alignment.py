#!/usr/bin/env python3
"""IN: does the propositional abstraction see the nominal violation?

For every IN candidate, the first step at which the rule's CNF is false for the
violating vehicle, with the proposition sequences read

* with the code's convention (``once[H,H]`` propositions shifted by the future
  horizon ``H``, the others not, as in ``ttv_value``): ``veh<id>_code_convention``;
* without any shift: ``veh<id>_no_shift``;

and the exact first violation of the nominal (``calc_tv_updated``, the check
used for every repair candidate): ``check_step``.  ``None`` means the CNF is
never false, i.e. the abstraction does not see the violation.

Saved copy of the script that produced ``results/undetermined/in_alignment.jsonl``
(2026-11-12; output rows follow the order of the candidates, without group and
ego id).  Run: python connectback_demo/check_in_alignment.py [--workers 3]
"""

import argparse
import contextlib
import csv
import json
import math
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEMO = Path(__file__).resolve().parent
R = str(DEMO.parent)
PREFIX = "__IN__"


def run_case(case):
    import sympy as sp

    sys.path[:0] = [R, R + "/examples"]
    import batch_test_vp_repairer_all_rules_updated as batch

    for name, val in [("VP_BRIDGE_MODE_ENV", "1"), ("VP_SAT_SOLVER_MODE_ENV", "domain_dpll"),
                      ("VP_BRIDGE_FIX_TERMINAL_ACCELERATION_ENV", "0"),
                      ("VP_BRIDGE_TERMINAL_POSITION_TOLERANCE_ENV", "0"),
                      ("VP_BRIDGE_TERMINAL_VELOCITY_TOLERANCE_ENV", "0")]:
        os.environ[getattr(batch, name)] = val
    from connectback_demo.bench_theory import build

    with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn):
        rep = build(case["group"], case, [-8.0, 3.0, -10.0, 10.0], False)
        m = rep.rule_monitor
        tv_check, other_check = rep.calc_tv_updated(list(rep.ego_vehicle.prediction.trajectory.state_list), rep.tc)
    H = int(m.future_time_step)
    out = {"scenario_id": case["scenario_id"], "H": H, "tv": m.tv_time_step, "other": m.other_id,
           "check_step": round(tv_check / 0.2) if math.isfinite(tv_check) else str(tv_check),
           "check_other": other_check}
    i = 0
    rule = m._rules[0]
    formula = str(m.sat_formula_sep[rule])
    names = sorted(set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", formula)))
    sym = {n: sp.Symbol(n) for n in names}
    expr = sp.sympify(formula, locals=sym)
    props = [p for p in m.proposition_nodes if p is not None and p.source_rule == rule]

    def sequence(p, other):
        return list(m._safe_prop_sequence(m.all_props_all_ids_all[i].get(p.name, {}), other, m._vehicle_id))

    def first_false(other, shift_fn):
        seqs = {p.alphabet[-1]: sequence(p, other) for p in props}
        n = max(len(s) for s in seqs.values())
        for k in range(n):
            assign = {}
            for p in props:
                seq = seqs[p.alphabet[-1]]
                kk = k + shift_fn(p)
                if not (0 <= kk < len(seq)) or not math.isfinite(float(seq[kk])):
                    break
                assign[sym[p.alphabet[-1]]] = float(seq[kk]) > 0
            else:
                if not bool(expr.subs(assign)):
                    return k
        return None

    def code_shift(p):
        return H if (p.name.startswith("once") and p.name[5:6] == p.name[7:8]) else 0

    out["lens"] = sorted({len(sequence(p, m.other_id)) for p in props})
    out["rob_rule_len"] = len(m.rob_rule[0])
    for veh in sorted({m.other_id, other_check} - {None}, key=str):
        out[f"veh{veh}_code_convention"] = first_false(veh, code_shift)
        out[f"veh{veh}_no_shift"] = first_false(veh, lambda p: 0)
    return out


def run_isolated(row):
    payload = dict(scenario_id=row["scenario_id"], ego_id=int(row["ego_id"]), group=row["group"],
                   rule=row["rule"], scenario_path=row.get("scenario_path", ""))
    done = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--case", json.dumps(payload)],
                          capture_output=True, text=True, cwd="/tmp", env=dict(os.environ, OMP_NUM_THREADS="1"))
    for line in done.stdout.splitlines():
        if line.startswith(PREFIX):
            return json.loads(line[len(PREFIX):])
    return {"scenario_id": row["scenario_id"], "error": done.stderr[-200:]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case")
    parser.add_argument("--candidates", type=Path, default=DEMO / "results" / "in_candidates.csv")
    parser.add_argument("--output", type=Path, default=DEMO / "results" / "undetermined" / "in_alignment.jsonl")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.case:
        print(PREFIX + json.dumps(run_case(json.loads(args.case)), default=str))
        return
    with args.candidates.open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["candidate"].strip().lower() == "true"]
    with ThreadPoolExecutor(args.workers) as ex:
        results = list(ex.map(run_isolated, rows))
    with args.output.open("w") as handle:
        for row in results:
            handle.write(json.dumps(row, default=str) + "\n")


if __name__ == "__main__":
    main()
