#!/usr/bin/env python3
"""Scratch scan: for each (scenario, ego) evaluate several rules on the
original trajectory (one STLRuleMonitor per rule), then for every target
rule that is violated (finite tv) run a single-rule VP repair and re-monitor
the repaired trajectory under every rule -> secondary violations.

cwd must be the repo root.  Output: JSONL, one line per (case, target).
"""
import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

SP = Path(__file__).resolve().parent
sys.path.insert(0, str(SP))
import run_one_vp as R  # noqa: E402  (inserts repo on sys.path)

from crrepairer.repairer.vp_repairer import VPTrajectoryRepairer  # noqa
from crrepairer.utils.repair import retrieve_ego_vehicle  # noqa


_MON_CACHE = {}


def eval_rule(scenario_path, ego_id, rule, ref_rule, out, itype, states=None,
              helper=None, n_r=None):
    key = (scenario_path, ego_id, rule, ref_rule, itype, n_r)
    if key not in _MON_CACHE:
        _MON_CACHE.clear() if len(_MON_CACHE) > 12 else None
        cfg = R.build_config(scenario_path, ego_id, [rule], ref_rule, out, n_r)
        if itype:
            cfg.repair.intersection_type = itype
            cfg.update()
        ego = retrieve_ego_vehicle(cfg)
        R.populate_acceleration(ego, cfg.scenario.dt)
        mon = R.make_monitor(cfg)
        o = R.robustness_traces(mon, ego_id)[rule]
        _MON_CACHE[key] = (mon, o)
    mon, o = _MON_CACHE[key]
    res = {"orig_fv": R.first_neg(o), "orig_min": min(o) if o else None,
           "monitor_tv": mon.tv_time_step}
    if states is not None:
        n = R.robustness_traces(mon, ego_id, states, helper)[rule]
        res.update(rep_fv=R.first_neg(n), rep_min=min(n) if n else None)
    return res


def run_case(task):
    scenario_path, ego_id, eval_rules, targets, itype, out, n_r = task
    rec = {"scenario": Path(scenario_path).stem, "scenario_path": scenario_path,
           "ego_id": ego_id, "eval_rules": eval_rules}
    t0 = time.time()
    lines = []
    try:
        orig = {}
        for r in eval_rules:
            try:
                ref = targets[0] if targets else r  # single target per run
                orig[r] = eval_rule(scenario_path, ego_id, r, ref, out, itype,
                                    n_r=n_r)
            except Exception as exc:
                orig[r] = {"error": f"{type(exc).__name__}: {str(exc)[:160]}"}
        rec["orig"] = orig
        rec["orig_eval_wall"] = time.time() - t0
        for tgt in targets:
            o = orig.get(tgt, {})
            if "error" in o or o.get("orig_fv") in (None, 0):
                continue
            t1 = time.time()
            line = dict(rec, target=tgt)
            try:
                cfg = R.build_config(scenario_path, ego_id, [tgt], tgt, out, n_r)
                if itype and tgt not in ("R_IN1",):
                    pass  # keep batch default for target repair
                ego = retrieve_ego_vehicle(cfg)
                if R.RULE_DEFAULTS[tgt][4]:
                    R.populate_acceleration(ego, cfg.scenario.dt)
                mon = R.make_monitor(cfg)
                line["target_tv"] = mon.tv_time_step
                if mon.tv_time_step in (-math.inf, math.inf):
                    line["status"] = "invalid_tv"
                    lines.append(line)
                    continue
                rep = VPTrajectoryRepairer(mon, ego, cfg)
                traj = rep.repair(check_flag=True)
                line.update(success=traj is not None, iterations=rep.nr_iter,
                            mode=rep.successful_repair_mode,
                            core_runtime=rep.core_runtime,
                            repair_wall=time.time() - t1)
                if traj is None:
                    line["status"] = "repair_failed"
                    lines.append(line)
                    continue
                after = {}
                for r in eval_rules:
                    try:
                        after[r] = eval_rule(scenario_path, ego_id, r, tgt, out,
                                             itype, traj.state_list, rep, n_r)
                    except Exception as exc:
                        after[r] = {"error": f"{type(exc).__name__}: {str(exc)[:160]}"}
                line["after"] = after
                line["secondary"] = [
                    r for r in eval_rules if r != tgt
                    and "error" not in after[r] and "error" not in orig[r]
                    and orig[r]["orig_fv"] is None
                    and after[r].get("rep_fv") is not None]
                line["collateral_fix"] = [
                    r for r in eval_rules if r != tgt
                    and "error" not in after[r] and "error" not in orig[r]
                    and orig[r]["orig_fv"] is not None
                    and after[r].get("rep_fv") is None]
                line["margin_drop"] = {
                    r: (after[r]["rep_min"] - orig[r]["orig_min"])
                    for r in eval_rules if r != tgt
                    and "error" not in after[r] and "error" not in orig[r]
                    and orig[r]["orig_min"] is not None
                    and after[r].get("rep_min") is not None
                    and math.isfinite(orig[r]["orig_min"])
                    and math.isfinite(after[r]["rep_min"])}
                line["target_fixed_by_remonitor"] = after[tgt].get("rep_fv") is None
                line["status"] = "ok"
            except Exception as exc:
                line["status"] = "error"
                line["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            line["case_wall"] = time.time() - t1
            lines.append(line)
        if not lines:
            lines.append(dict(rec, target=None, status="no_target_violated"))
    except Exception as exc:
        lines.append(dict(rec, target=None, status="error",
                          error=f"{type(exc).__name__}: {str(exc)[:200]}",
                          tb=traceback.format_exc()[-800:]))
    for l in lines:
        l["total_wall"] = time.time() - t0
    return lines


def worker(task):
    devnull = open(os.devnull, "w")
    old = sys.stdout
    sys.stdout = devnull  # repair code prints a lot
    try:
        return run_case(task)
    finally:
        sys.stdout = old


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True,
                    help="csv with scenario_path,ego_id")
    ap.add_argument("--eval-rules", required=True)
    ap.add_argument("--targets", required=True)
    ap.add_argument("--intersection-type", default="")
    ap.add_argument("--n-r", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    rows = list(csv.DictReader(open(args.cases)))[: args.limit]
    out = str(SP / "out")
    tasks = [(r["scenario_path"], int(r["ego_id"]),
              args.eval_rules.split(","), args.targets.split(","),
              args.intersection_type, out, args.n_r) for r in rows]
    t0 = time.time()
    n = 0
    with open(args.output, "w") as f, mp.get_context("fork").Pool(
            args.workers, maxtasksperchild=8) as pool:
        for lines in pool.imap_unordered(worker, tasks):
            for l in lines:
                f.write(json.dumps(l, default=str) + "\n")
            f.flush()
            n += 1
            print(f"{n}/{len(tasks)} {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
