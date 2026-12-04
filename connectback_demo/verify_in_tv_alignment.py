#!/usr/bin/env python3
"""Check the IN part of ``tv_patch.py`` on the nominal trajectories (9.20).

Per case: the monitor's tv and other vehicle without and with the patch, the
first output index with ``rob_rule < 0`` (the frame of ``calc_tv_updated``),
and whether every proposition's ``ttv_value`` equals its sequence value at tv.

Run: cd connectback_demo && python verify_in_tv_alignment.py <cases.txt> <out.jsonl>
(cases: "candidates_csv variant scenario_id ego_id" per line)
"""

import contextlib
import csv
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), os.path.join(os.path.dirname(HERE), "examples")]


def monitor_view(cands, sid, ego_id, patched):
    import batch_test_vp_repairer_all_rules_updated as batch

    for n, v in [("VP_BRIDGE_MODE_ENV", "1"), ("VP_SAT_SOLVER_MODE_ENV", "domain_dpll"),
                 ("VP_BRIDGE_FIX_TERMINAL_ACCELERATION_ENV", "0"), ("VP_BRIDGE_TERMINAL_POSITION_TOLERANCE_ENV", "0"),
                 ("VP_BRIDGE_TERMINAL_VELOCITY_TOLERANCE_ENV", "0")]:
        os.environ[getattr(batch, n)] = v
    from connectback_demo import tv_patch
    from connectback_demo.bench_theory import build

    if patched:
        tv_patch.install()
    row = next(r for r in csv.DictReader(open(cands)) if r["scenario_id"] == sid and int(r["ego_id"]) == int(ego_id))
    case = {"scenario_id": sid, "scenario_path": row.get("scenario_path", ""), "ego_id": int(ego_id), "rule": row["rule"]}
    with open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn):
        rep = build(row["group"], case, [-8.0, 3.0, -10.0, 10.0], False)
    m = rep.rule_monitor
    rob = [float(x) for x in m.rob_rule[0]]
    neg = next((k for k, x in enumerate(rob) if x < 0), None)
    tv = m.tv_time_step
    ttv_ok = None
    if isinstance(tv, int) or (isinstance(tv, float) and math.isfinite(tv)):
        k = int(tv) - int(m.start_time_step)
        tables = m.all_props_all_ids_all[0]
        ttv_ok = []
        for p in m.proposition_nodes:
            if p is None:
                continue
            seq = list(m._safe_prop_sequence(tables.get(p.name, {}), m.other_id, m._vehicle_id))
            value = seq[k] if 0 <= k < len(seq) else -1
            ttv_ok.append(abs(float(p.ttv_value) - float(value)) < 1e-12 or
                          (math.isinf(float(value)) and float(p.ttv_value) == float(value)))
        ttv_ok = all(ttv_ok)
    return {"tv": tv, "other": m.other_id, "first_negative_rob": neg, "ttv_at_tv": ttv_ok, "group": row["group"]}


def main():
    if sys.argv[1] == "--case":
        cands, sid, ego, patched = sys.argv[2:6]
        print("__T__" + json.dumps(monitor_view(cands, sid, ego, patched == "1"), default=str))
        return
    lines = [l.split() for l in open(sys.argv[1]) if l.strip()]
    with open(sys.argv[2], "a") as fh:
        for i, (cands, variant, sid, ego) in enumerate(lines, 1):
            env = dict(os.environ, CRREPAIR_BATCH_IN3_RULE_VARIANT=variant, OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
            res = {"scenario_id": sid, "ego_id": int(ego)}
            for patched in ("0", "1"):
                r = subprocess.run([sys.executable, os.path.abspath(__file__), "--case", cands, sid, ego, patched],
                                   capture_output=True, text=True, cwd="/tmp", env=env, timeout=600)
                out = [l for l in r.stdout.splitlines() if l.startswith("__T__")]
                res["patched" if patched == "1" else "original"] = json.loads(out[-1][5:]) if out else {"error": r.stderr[-300:]}
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            print(f"[{i}/{len(lines)}] {sid} {ego} orig tv={res['original'].get('tv')} patched tv={res['patched'].get('tv')} "
                  f"rob<0 at {res['patched'].get('first_negative_rob')}", flush=True)


if __name__ == "__main__":
    main()
