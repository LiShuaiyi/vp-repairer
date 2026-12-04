#!/usr/bin/env python3
"""Compare the monitor's (tv, other vehicle) before and after ``tv_patch``.

Per case and violated rule: old and patched ``(tv, other_id)``; whether the
rule's CNF is false at that (step, vehicle) when the propositions are read
with the code's own convention (``seq[k + future_index]``); and the first
violation step / vehicle of the nominal itself under ``calc_tv_updated``
(the check every repair candidate gets).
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
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
for path in (REPO_ROOT, REPO_ROOT / "examples"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

RESULT_PREFIX = "__TVP_RESULT__="


def cnf_false_at(m, rule_index, rule, step, other):
    """Is the rule's CNF false at ``step`` for ``other`` (code convention)?"""
    import sympy as sp

    formula = str(m.sat_formula_sep[rule])
    names = sorted(set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", formula)))
    symbols = {n: sp.Symbol(n) for n in names}
    expr = sp.sympify(formula, locals=symbols)
    assign = {}
    for p in m.proposition_nodes:
        if p is None or p.source_rule != rule or p.alphabet[-1] not in symbols:
            continue
        seq = m._safe_prop_sequence(m.all_props_all_ids_all[rule_index].get(p.name, {}), other, m._vehicle_id)
        fi = m._future_time_step if (p.name.startswith("once") and p.name[5:6] == p.name[7:8]) else 0
        k = int(step) + fi
        if not (0 <= k < len(seq)) or not math.isfinite(float(seq[k])):
            return None
        assign[symbols[p.alphabet[-1]]] = bool(float(seq[k]) > 0)
    if len(assign) < len(names):
        return None
    return not bool(expr.subs(assign))


def run_case(payload):
    from connectback_demo.bench_theory import build
    from connectback_demo import tv_patch

    case = payload["case"]
    row = {"cohort": payload["cohort"], "group": payload["group"], "scenario_id": case["scenario_id"],
           "ego_id": case["ego_id"], "rules": {}}
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        rep = build(payload["group"], case, payload["limits"], False)
        m = rep.rule_monitor
        nominal = list(rep.ego_vehicle.prediction.trajectory.state_list)
        tv_check, other_check = rep.calc_tv_updated(nominal, rep.tc)
        old = (dict(m.rule_to_tv), dict(m.rule_to_other_id))
        tv_patch.install()
        try:
            _, _, _, new_tv, new_other = m._cal_tv_def()
        finally:
            tv_patch.uninstall()
    dt = float(rep.config.scenario.dt)
    row["start"] = int(m._start_time_step)
    row["future_time_step"] = int(m.future_time_step)
    row["nominal_check_step"] = round(tv_check / dt) if math.isfinite(tv_check) else str(tv_check)
    row["nominal_check_other"] = other_check
    import numpy as np

    for i, rule in enumerate(m._rules):
        rob = np.asarray(m.rob_rule[i], dtype=float)
        # Per-rule first negative output step of the nominal (multi-rule
        # groups have no per-rule answer from ``calc_tv_updated``).
        info = {"rob_first_negative": int(np.argmax(rob < 0)) if np.any(rob < 0) else "inf"}
        for tag, (tvs, others) in (("old", old), ("new", (new_tv, new_other))):
            tv, other = tvs[rule], others[rule]
            info[f"{tag}_tv"] = tv if math.isfinite(tv) else str(tv)
            info[f"{tag}_other"] = other
            info[f"{tag}_cnf_false"] = (cnf_false_at(m, i, rule, tv - m._start_time_step, other)
                                        if math.isfinite(tv) and other is not None else None)
        row["rules"][rule] = info
    return row


def run_isolated(payload, timeout, work_root):
    cmd = [sys.executable, str(Path(__file__).resolve()), "--case", json.dumps(payload)]
    base = {"cohort": payload["cohort"], "group": payload["group"],
            "scenario_id": payload["case"]["scenario_id"], "ego_id": payload["case"]["ego_id"]}
    with tempfile.TemporaryDirectory(prefix="tvp_", dir=work_root) as work:
        env = dict(os.environ, CRREPAIR_BATCH_CASE_OUTPUT_ROOT=str(Path(work) / "out"),
                   PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=str(Path(work) / "mpl"), OMP_NUM_THREADS="1")
        try:
            done = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {**base, "error": "timeout"}
    for line in reversed(done.stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX):])
    return {**base, "error": f"no result: {done.stderr.strip().splitlines()[-2:]}"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case")
    parser.add_argument("--cohort", action="append", default=[], help="name=candidates.csv")
    parser.add_argument("--output", type=Path, default=DEMO_DIR / "results" / "tv_patch" / "tv_compare.jsonl")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true", help="skip cases already in --output and append")
    parser.add_argument("--only-changed", type=Path, help="rerun only cases whose tv changed in this jsonl")
    parser.add_argument("--work-root", type=Path, default=Path(tempfile.gettempdir()) / "tvp_work")
    args = parser.parse_args()
    if args.case:
        print(RESULT_PREFIX + json.dumps(run_case(json.loads(args.case)), default=str), flush=True)
        return
    import batch_test_vp_repairer_all_rules_updated as batch

    os.environ[batch.VP_BRIDGE_MODE_ENV] = "1"
    os.environ[batch.VP_SAT_SOLVER_MODE_ENV] = "domain_dpll"
    os.environ[batch.VP_BRIDGE_FIX_TERMINAL_ACCELERATION_ENV] = "0"
    os.environ[batch.VP_BRIDGE_TERMINAL_POSITION_TOLERANCE_ENV] = "0"
    os.environ[batch.VP_BRIDGE_TERMINAL_VELOCITY_TOLERANCE_ENV] = "0"
    os.environ[batch.VP_HIGHD_APPEND_STEPS_ENV] = "40"
    os.environ[batch.VP_HIGHD_ALLOW_PARTIAL_ENV] = "1"
    os.environ[batch.VP_HIGHD_BACKFILL_PREFIX_ENV] = "1"
    os.environ[batch.VP_HIGHD_TARGET_FINAL_STEP_ENV] = "59"
    payloads, seen = [], set()
    for item in args.cohort:
        name, path = item.split("=", 1)
        for r in csv.DictReader(open(path, newline="")):
            key = (r["group"], r["scenario_id"], r["ego_id"])
            if r["candidate"].strip().lower() != "true" or key in seen:
                continue
            seen.add(key)
            payloads.append({"cohort": name, "group": r["group"], "limits": [-8.0, 3.0, -10.0, 10.0],
                             "case": {"scenario_id": r["scenario_id"], "scenario_path": r.get("scenario_path", ""),
                                      "ego_id": int(r["ego_id"]), "rule": r["rule"]}})
    if args.only_changed:
        changed = set()
        for line in args.only_changed.open():
            r = json.loads(line)
            if not r.get("error") and any(v["old_tv"] != v["new_tv"] or v["old_other"] != v["new_other"]
                                          for v in r["rules"].values()):
                changed.add((r["group"], r["scenario_id"], int(r["ego_id"])))
        payloads = [p for p in payloads if (p["group"], p["case"]["scenario_id"], p["case"]["ego_id"]) in changed]
    if args.limit:
        payloads = payloads[: args.limit]
    mode = "w"
    if args.resume and args.output.exists():
        done = set()
        for line in args.output.open():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not r.get("error"):
                done.add((r["group"], r["scenario_id"], int(r["ego_id"])))
        payloads = [p for p in payloads if (p["group"], p["case"]["scenario_id"], p["case"]["ego_id"]) not in done]
        mode = "a"
        print(f"resume: {len(done)} done, {len(payloads)} to run", flush=True)
    args.work_root.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as pool, args.output.open(mode) as out:
        futures = [pool.submit(run_isolated, p, 1200, args.work_root) for p in payloads]
        for i, future in enumerate(as_completed(futures), 1):
            r = future.result()
            out.write(json.dumps(r, default=str) + "\n")
            out.flush()
            if i % 100 == 0 or r.get("error"):
                print(f"[{i}/{len(payloads)}] {r.get('scenario_id')} err={r.get('error', '')}", flush=True)
    print(f"wrote {len(payloads)} rows to {args.output}")


if __name__ == "__main__":
    main()
