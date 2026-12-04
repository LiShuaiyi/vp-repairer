#!/usr/bin/env python3
"""IN: which reading of the pastified proposition sequences reproduces the monitor (9.20).

The monitor evaluates the pastified rule; ``rob_rule[k]`` is its verdict at
output index k.  The SAT formula is over the pastified propositions.  For
every output index k and every other vehicle, the CNF is evaluated with the
proposition sequences read

* ``same``: every proposition at index k (all at the same output index),
* ``code``: ``once[a,a]`` propositions at k + H, the others at k (the
  convention of ``monitor_wrapper.update_prop_nodes`` / ``ttv_value``),

and compared with ``rob_rule[k] < 0`` (violated iff the CNF is false for some
other vehicle).  A vehicle without values at a step (absent, or within the
pastified history) is left out there; steps without any vehicle are skipped.

Run: cd connectback_demo && python check_in_cnf_alignment.py <cases.txt> <out.jsonl>
(cases: "candidates_csv variant scenario_id ego_id" per line)
"""

import contextlib
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), os.path.join(os.path.dirname(HERE), "examples")]


def run(cands, sid, ego_id):
    import csv

    import sympy as sp

    import batch_test_vp_repairer_all_rules_updated as batch

    for n, v in [("VP_BRIDGE_MODE_ENV", "1"), ("VP_SAT_SOLVER_MODE_ENV", "domain_dpll"),
                 ("VP_BRIDGE_FIX_TERMINAL_ACCELERATION_ENV", "0"), ("VP_BRIDGE_TERMINAL_POSITION_TOLERANCE_ENV", "0"),
                 ("VP_BRIDGE_TERMINAL_VELOCITY_TOLERANCE_ENV", "0")]:
        os.environ[getattr(batch, n)] = v
    from connectback_demo.bench_theory import build

    row = next(r for r in csv.DictReader(open(cands)) if r["scenario_id"] == sid and int(r["ego_id"]) == int(ego_id))
    case = {"scenario_id": sid, "scenario_path": row.get("scenario_path", ""), "ego_id": int(ego_id), "rule": row["rule"]}
    with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn):
        rep = build(row["group"], case, [-8.0, 3.0, -10.0, 10.0], False)
    m = rep.rule_monitor
    rule = m._rules[0]
    H = int(m.future_time_step)
    formula = str(m.sat_formula_sep[rule])
    names = sorted(set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", formula)))
    sym = {n: sp.Symbol(n) for n in names}
    expr = sp.sympify(formula, locals=sym)
    props = {p.alphabet[-1]: p for p in m.proposition_nodes if p is not None and p.source_rule == rule}
    rob = [float(x) for x in m.rob_rule[0]]
    tables = m.all_props_all_ids_all[0]
    others = set()
    for p in props.values():
        others.update(k for k in (tables.get(p.name, {}) or {}).keys())
    others.discard(m._vehicle_id)
    others = sorted(others, key=str) or [m.other_id]

    def seq(p, other):
        return list(m._safe_prop_sequence(tables.get(p.name, {}), other, m._vehicle_id))

    seqs = {o: {v: seq(p, o) for v, p in props.items()} for o in others}

    def shift(p, mode):
        return H if (mode == "code" and p.name.startswith("once") and p.name[5:6] == p.name[7:8]) else 0

    out = {"scenario_id": sid, "ego_id": int(ego_id), "group": row["group"], "H": H, "n": len(rob),
           "tv": m.tv_time_step, "others": [str(o) for o in others]}
    for mode in ("same", "code"):
        agree = disagree = skipped = 0
        first_disagree = []
        for k in range(len(rob)):
            if not math.isfinite(rob[k]):
                skipped += 1
                continue
            known_any = False
            violated = False
            for o in others:
                assign = {}
                complete = True
                for v, p in props.items():
                    s = seqs[o][v]
                    kk = k + shift(p, mode)
                    if v not in sym:
                        continue
                    if not (0 <= kk < len(s)) or not math.isfinite(float(s[kk])):
                        complete = False  # this vehicle has no value here (absent / history)
                        break
                    assign[sym[v]] = float(s[kk]) > 0
                if not complete:
                    continue
                known_any = True
                if not bool(expr.subs(assign)):
                    violated = True
            if not known_any:
                skipped += 1
                continue
            if violated == (rob[k] < 0):
                agree += 1
            else:
                disagree += 1
                if len(first_disagree) < 5:
                    first_disagree.append((k, rob[k], violated))
        out[mode] = {"agree": agree, "disagree": disagree, "skipped": skipped, "examples": first_disagree}
    return out


def main():
    if sys.argv[1] == "--case":
        print("__A__" + json.dumps(run(*sys.argv[2:5]), default=str))
        return
    import subprocess

    lines = [l.split() for l in open(sys.argv[1]) if l.strip()]
    with open(sys.argv[2], "a") as fh:
        for i, (cands, variant, sid, ego) in enumerate(lines, 1):
            env = dict(os.environ, CRREPAIR_BATCH_IN3_RULE_VARIANT=variant, OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
            r = subprocess.run([sys.executable, os.path.abspath(__file__), "--case", cands, sid, ego],
                               capture_output=True, text=True, cwd="/tmp", env=env, timeout=600)
            res = [l for l in r.stdout.splitlines() if l.startswith("__A__")]
            row = json.loads(res[-1][5:]) if res else {"scenario_id": sid, "ego_id": ego, "error": r.stderr[-300:]}
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(f"[{i}/{len(lines)}] {sid} {ego} same={row.get('same', {}).get('disagree')} code={row.get('code', {}).get('disagree')}",
                  flush=True)


if __name__ == "__main__":
    main()
