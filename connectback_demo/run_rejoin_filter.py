#!/usr/bin/env python3
"""Run the sound rejoin pre-filter (``rejoin_filter.py``) on candidate cases."""

import argparse
import contextlib
import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
for path in (REPO_ROOT, REPO_ROOT / "examples"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

RESULT_PREFIX = "__FILTER_RESULT__="


def filter_case(payload):
    import batch_test_vp_repairer_all_rules_updated as batch
    import crrepairer.smt.monitor_wrapper as monitor_wrapper
    from crrepairer.smt.monitor_wrapper import STLRuleMonitor
    from crrepairer.utils.repair import retrieve_ego_vehicle

    from connectback_demo.rejoin_filter import RejoinFilterMixin
    from connectback_demo.rejoin_repairer import RejoinVPTrajectoryRepairer

    group, case, options = payload["group"], payload["case"], payload["options"]
    if options.get("variants"):
        from connectback_demo.filter_variants import FilterVariantsMixin

        class FilterRepairer(FilterVariantsMixin, RejoinVPTrajectoryRepairer):
            pass
    else:
        class FilterRepairer(RejoinFilterMixin, RejoinVPTrajectoryRepairer):
            pass

    if not options.get("original_tv"):
        from connectback_demo.tv_patch import install as install_tv_patch

        install_tv_patch()  # tv_patch.py: element-wise tv for RG rules, aligned pastified tv for IN rules
    if options.get("unified_anchors"):
        from connectback_demo.unified_anchors import install as install_unified_anchors

        install_unified_anchors()  # same anchor set K as the repair (unified_anchors.py)
    result = {"group": group, **case, "error": ""}
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        spec = batch.RULE_SPECS[group]
        config = batch.build_config(group, case, "vp", spec["vp_planner"], spec["vp_constraint_mode"])
        q = config.vehicle.qp_veh_config
        q.a_lon_min, q.a_lon_max, q.j_lon_min, q.j_lon_max = options["limits"]
        ego = retrieve_ego_vehicle(config)
        if spec.get("populate_acceleration"):
            # Same signed ego accelerations as the repair runner (R_G2).
            batch.populate_acceleration(ego, config.scenario.dt)
        original = batch.patch_rtamt_bound_alignment_for_batch(config)
        try:
            monitor = STLRuleMonitor(config)
        finally:
            if original is not None:
                monitor_wrapper.get_traffic_rule_config = original
        repairer = FilterRepairer(monitor, ego, config)
        batch.disable_visualization(repairer)
    repairer.exact_junction_bounds = True
    repairer.nominal_branch_guidance = False
    horizon = len(ego.prediction.trajectory.state_list)
    repairer.set_rejoin(horizon, 0)
    repairer.filter_model_enumeration = not options.get("no_model_enumeration")
    repairer.filter_l3_polytope = not options.get("no_l3_polytope")
    if options.get("no_polytope_vertex_cap"):
        repairer.filter_polytope_vertex_caps = None
    if options.get("complete_level2"):
        repairer.filter_complete_level2 = True  # report the eager-order level and literals
    repairer.filter_validate_lp = bool(options.get("validate_lp"))
    repairer.filter_polytope_impl = "python" if options.get("polytope_python") else "cpp"
    repairer.filter_polytope_validate_all = bool(options.get("validate_polytope_all"))
    try:
        result.update(repairer.filter_variants() if options.get("variants") else repairer.rejoin_filter())
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"[:300]
    return result


def run_isolated(payload, timeout):
    cmd = [sys.executable, str(Path(__file__).resolve()), "--case", json.dumps(payload)]
    work_root = Path(payload["options"]["work_root"])
    work_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="filter_", dir=work_root) as work:
        env = dict(os.environ, CRREPAIR_BATCH_CASE_OUTPUT_ROOT=str(Path(work) / "out"),
                   PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=str(Path(work) / "mpl"))
        try:
            done = subprocess.run(cmd, cwd=work, env=env, capture_output=True,
                                  text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"group": payload["group"], **payload["case"], "error": "timeout"}
    for line in reversed(done.stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX):])
    return {"group": payload["group"], **payload["case"],
            "error": f"no result: {done.stderr.strip().splitlines()[-3:]}"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case")
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--groups", default="")
    parser.add_argument("--only", nargs="*", default=None,
                        help="scenario_id/ego_id pairs to run")
    parser.add_argument("--output", type=Path, default=DEMO_DIR / "results" / "rejoin_filter.csv")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limits", default="-8,3,-10,10")
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--no-model-enumeration", action="store_true",
                        help="skip level 3 (model enumeration on the pruned CNF)")
    parser.add_argument("--no-l3-polytope", action="store_true",
                        help="level 3 with interval propagation only (ablation)")
    parser.add_argument("--complete-level2", action="store_true",
                        help="after a lazy refutation, complete level 2 to report the eager-order level and literals")
    parser.add_argument("--no-polytope-vertex-cap", action="store_true",
                        help="no per-rule vertex cap for the level-3 polytope (comparison)")
    parser.add_argument("--polytope-python", action="store_true",
                        help="use the Python polytope implementation instead of C++")
    parser.add_argument("--polytope", action="store_true", help="(default; kept for compatibility)")
    parser.add_argument("--polytope-cpp", action="store_true", help="(default; kept for compatibility)")
    parser.add_argument("--validate-polytope-all", action="store_true",
                        help="validation: run the polytope on every box-feasible literal (needs --validate-lp)")
    parser.add_argument("--validate-lp", action="store_true", help="record an exact LP per literal (validation)")
    parser.add_argument("--unified-anchors", action="store_true",
                        help="rule-level constraint-activation anchors K (unified_anchors.py)")
    parser.add_argument("--resume", action="store_true",
                        help="skip the cases already in <output>.partial.jsonl (interrupted run)")
    parser.add_argument("--variants", action="store_true",
                        help="experiment: current filter vs polytope-only vs model enumeration (filter_variants.py)")
    parser.add_argument("--original-tv", action="store_true",
                        help="use the monitor's original tv computation (default: tv_patch.py for RG rules)")
    parser.add_argument("--work-root", type=Path, default=Path(tempfile.gettempdir()) / "filter_work")
    args = parser.parse_args()
    if args.case:
        from connectback_demo.polygon_propagation import limit_memory

        limit_memory(24.0)
        print(RESULT_PREFIX + json.dumps(filter_case(json.loads(args.case)), default=str), flush=True)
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
    groups = {g for g in args.groups.split(",") if g}
    with args.candidates.open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle)
                if r["candidate"].strip().lower() == "true" and (not groups or r["group"] in groups)]
    if args.only:
        wanted = set(args.only)
        rows = [r for r in rows if f"{r['scenario_id']}/{r['ego_id']}" in wanted]
    options = {"limits": [float(x) for x in args.limits.split(",")], "work_root": str(args.work_root),
               "no_model_enumeration": args.no_model_enumeration, "no_l3_polytope": args.no_l3_polytope, "no_polytope_vertex_cap": args.no_polytope_vertex_cap, "complete_level2": args.complete_level2, "polytope_python": args.polytope_python, "validate_lp": args.validate_lp, "validate_polytope_all": args.validate_polytope_all, "original_tv": args.original_tv,
               "unified_anchors": args.unified_anchors, "variants": args.variants}
    payloads = [{"group": r["group"], "case": {"scenario_id": r["scenario_id"],
                 "scenario_path": r.get("scenario_path", ""), "ego_id": int(r["ego_id"]),
                 "rule": r["rule"]}, "options": options} for r in rows]
    # Every finished case is appended to <output>.partial.jsonl, so an
    # interrupted run keeps its progress; --resume skips the cases found there.
    partial = args.output.with_suffix(".partial.jsonl")
    partial.parent.mkdir(parents=True, exist_ok=True)
    results = []
    if args.resume and partial.exists():
        results = [json.loads(line) for line in partial.open() if line.strip()]
        done = {(r["group"], r["scenario_id"], int(r["ego_id"])) for r in results}
        payloads = [p for p in payloads
                    if (p["group"], p["case"]["scenario_id"], p["case"]["ego_id"]) not in done]
        print(f"resume: {len(results)} cases from {partial}, {len(payloads)} to run", flush=True)
    elif partial.exists():
        partial.unlink()
    with ThreadPoolExecutor(max_workers=args.workers) as pool, partial.open("a") as log:
        futures = [pool.submit(run_isolated, p, args.timeout) for p in payloads]
        for i, future in enumerate(as_completed(futures), 1):
            r = future.result()
            results.append(r)
            log.write(json.dumps(r, default=str) + "\n")
            log.flush()
            print(f"[{i}/{len(payloads)}] {r.get('group')} {r.get('scenario_id')} ego={r.get('ego_id')} "
                  f"filtered={r.get('filtered', r.get('cur_filtered'))} a={r.get('a_filtered', '')} "
                  f"b={r.get('b_status', '')} level={r.get('level')} pruned={r.get('pruned', '')[:60]} "
                  f"t={r.get('filter_time')} err={r.get('error', '')[:100]}", flush=True)
    fields = []
    for r in results:
        fields += [k for k in r if k not in fields]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    print(f"wrote {len(results)} rows to {args.output}")


if __name__ == "__main__":
    main()
