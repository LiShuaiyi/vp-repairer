#!/usr/bin/env python3
"""Why do undetermined cases fail?  Inspect every monitor-rejected candidate.

Undetermined = rejoin at T fails although the filter (or the theory lemmas)
did not refute it, i.e. at least one SAT model gives a feasible LP whose
trajectory the monitor rejects.  For every such candidate this records:

* the SAT model, which literals got constraints (selected) and which were
  left to "stay as in the nominal" (unselected);
* the first violation step of the candidate vs. the nominal, and the other
  vehicle involved;
* proposition values (robustness) of the candidate and the nominal around
  the candidate violation step (``CRREPAIR_VP_PREDICATE_DEBUG``).

Repair setup is identical to ``bench_theory.py`` (fixed DPLL, rejoin at T,
exact junction bounds, comfort limits).  Output: one JSON line per case.
"""

import argparse
import contextlib
import copy
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
for path in (REPO_ROOT, REPO_ROOT / "examples"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

RESULT_PREFIX = "__DIAG_RESULT__="


def scalar(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return repr(value)
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return round(value, 6)


def run_case(payload):
    os.environ["CRREPAIR_VP_PREDICATE_DEBUG"] = "1"
    from connectback_demo.bench_theory import build

    case = payload["case"]
    row = {"cohort": payload["cohort"], "group": payload["group"],
           "scenario_id": case["scenario_id"], "ego_id": case["ego_id"]}
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        repairer = build(payload["group"], case, payload["limits"], False)
        checked = []
        original_calc = repairer.calc_tv_updated

        def recording_calc(states, cut_off_time=None):
            tv, other = original_calc(states, cut_off_time)
            # ``calc_tv_updated`` returns -inf whenever the rules stop at
            # different steps (multi-rule groups), so locate the first
            # violation step ourselves and collect the debug trace there.
            world = copy.deepcopy(repairer.rule_monitor.world)
            monitor = copy.copy(repairer.rule_monitor)
            monitor._world = world
            ego = world.vehicle_by_id(repairer.ego_vehicle.obstacle_id)
            repairer.update_ego_vehicle(world.road_network, ego, states, 0, world.dt)
            rule_rob, _ = monitor.evaluate_consecutively(world, monitor.start_time_step)
            first = [int(np.argmax(np.asarray(r) < 0)) if np.any(np.asarray(r) < 0) else None
                     for r in rule_rob]
            steps = [k for k in first if k is not None]
            debug = None
            if steps:
                repairer._collect_candidate_predicate_debug(world, min(steps) * world.dt)
                debug = repairer._last_candidate_predicate_debug
            checked.append({"model": list(repairer._model or []), "tv": scalar(tv),
                            "other_id": other, "violation_step": min(steps) if steps else None,
                            "violated_rules": [repairer.rule_monitor._rules[i]
                                               for i, k in enumerate(first) if k is not None and k == min(steps)],
                            "selected": [p.alphabet for p in (repairer._sel_prop or [])],
                            "own_debug": debug})
            return tv, other

        repairer.calc_tv_updated = recording_calc
        trajectory = repairer.repair(check_flag=True)
    monitor = repairer.rule_monitor
    row["success"] = trajectory is not None
    row["formula"] = str(repairer.sat_solver.formula)
    row["nominal_tv_step"] = scalar(monitor.tv_time_step)
    row["nominal_other_id"] = monitor.other_id
    row["future_time_step"] = scalar(monitor.future_time_step)
    row["dt"] = float(repairer.config.scenario.dt)
    row["domains"] = {k: sorted(v) for k, v in (getattr(repairer, "domain_dict", {}) or {}).items()}
    row["propositions"] = [{"var": p.alphabet[-1], "name": p.name, "ttv_value": scalar(p.ttv_value)}
                           for p in monitor.proposition_nodes if p is not None]
    diags = [d for d in repairer.candidate_diagnostics if d.get("status") == "checked"]
    row["candidates"] = []
    for info, diag in zip(checked, diags):
        info["predicate_debug"] = info.pop("own_debug") or diag.get("predicate_debug")
        info["max_position_delta"] = scalar(diag.get("max_position_delta"))
        row["candidates"].append(info)
    row["other_candidates"] = [{"status": d.get("status"), "selected": d.get("selected"),
                                "error": str(d.get("error", ""))[:200]}
                               for d in repairer.candidate_diagnostics if d.get("status") != "checked"]
    return row


def run_isolated(payload, timeout, work_root):
    cmd = [sys.executable, str(Path(__file__).resolve()), "--case", json.dumps(payload)]
    base = {"cohort": payload["cohort"], "group": payload["group"],
            "scenario_id": payload["case"]["scenario_id"], "ego_id": payload["case"]["ego_id"]}
    with tempfile.TemporaryDirectory(prefix="diag_", dir=work_root) as work:
        env = dict(os.environ, CRREPAIR_BATCH_CASE_OUTPUT_ROOT=str(Path(work) / "out"),
                   PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=str(Path(work) / "mpl"),
                   OMP_NUM_THREADS="1")
        try:
            done = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {**base, "error": "timeout"}
    for line in reversed(done.stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX):])
    return {**base, "error": f"no result: {done.stderr.strip().splitlines()[-3:]}"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case")
    parser.add_argument("--cohort", action="append", default=[], help="name=candidates.csv")
    parser.add_argument("--bench", type=Path, default=DEMO_DIR / "results" / "theory" / "bench.csv",
                        help="undetermined cases are taken from this bench result")
    parser.add_argument("--output", type=Path, default=DEMO_DIR / "results" / "undetermined" / "diagnosis.jsonl")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--work-root", type=Path, default=Path(tempfile.gettempdir()) / "diag_work")
    args = parser.parse_args()
    if args.case:
        print(RESULT_PREFIX + json.dumps(run_case(json.loads(args.case)), default=str), flush=True)
        return
    import pandas as pd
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

    bench = pd.read_csv(args.bench)
    true = lambda s: s.astype(str).str.lower() == "true"
    wanted = bench[~true(bench.base_ok) & ~true(bench.theory_refuted_at_start)]
    wanted = {(r.cohort, r.group, r.scenario_id, int(r.ego_id)) for r in wanted.itertuples()}
    payloads = []
    for item in args.cohort:
        name, path = item.split("=", 1)
        with open(path, newline="") as handle:
            for r in csv.DictReader(handle):
                key = (name, r["group"], r["scenario_id"], int(r["ego_id"]))
                if r["candidate"].strip().lower() != "true" or key not in wanted:
                    continue
                wanted.discard(key)
                payloads.append({"cohort": name, "group": r["group"], "limits": [-8.0, 3.0, -10.0, 10.0],
                                 "case": {"scenario_id": r["scenario_id"], "scenario_path": r.get("scenario_path", ""),
                                          "ego_id": int(r["ego_id"]), "rule": r["rule"]}})
    if args.limit:
        payloads = payloads[: args.limit]
    args.work_root.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool, args.output.open("w") as out:
        futures = [pool.submit(run_isolated, p, args.timeout, args.work_root) for p in payloads]
        for i, future in enumerate(as_completed(futures), 1):
            r = future.result()
            out.write(json.dumps(r, default=str) + "\n")
            out.flush()
            print(f"[{i}/{len(payloads)}] {r.get('cohort')} {r.get('scenario_id')} "
                  f"candidates={len(r.get('candidates', []))} err={str(r.get('error', ''))[:100]}", flush=True)
    print(f"wrote {len(payloads)} rows to {args.output}")


if __name__ == "__main__":
    main()
