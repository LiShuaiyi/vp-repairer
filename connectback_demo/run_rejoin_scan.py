#!/usr/bin/env python3
"""Scan connect-back junctions for screened bridge candidates.

For every candidate case this runs, in one isolated subprocess:

1. ``onesided``  - the paper's deceleration-then-acceleration VP repair;
2. ``fixed_end`` - the existing fixed-endpoint bridge (rejoin at T);
3. ``rejoin``    - time-indexed rejoin, scanning the junction c upward from a
                   rule-dependent lower bound and stopping at the first
                   monitor-validated success (earliest rejoin);
4. ``delay``     - delayed (phase-plane) rejoin x(k) = x_nom(k - d), scanning
                   d upward and, for each d, the junction c upward.

Every success is re-validated by the original monitor on the complete spliced
trajectory, exactly as in the unified batch runner.
"""

import argparse
import contextlib
import csv
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
for path in (REPO_ROOT, REPO_ROOT / "examples"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

RESULT_PREFIX = "__REJOIN_RESULT__="
# Conservative past horizon (steps at dt = 0.2 s) of each rule body.  A
# junction c can only succeed if every nominal violation anchor k_v satisfies
# k_v < c + horizon, because later anchors inherit the nominal valuation.
PAST_HORIZON_STEPS = {
    "rg1": 17,
    "rg1_rg3": 17,
    "rg2": 2,
    "rg3": 2,
    "in1": None,  # unbounded once: no inheritance lower bound
    "in3": 8,
    "in4": 8,
    "in5": 8,
}
DEFAULT_DELAYS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25)


class AttemptTimeout(BaseException):
    """Raised by SIGALRM; BaseException so the repairer cannot swallow it."""


def _alarm_handler(signum, frame):
    raise AttemptTimeout()


def _is_true(value):
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


EFFECTIVE_REJOIN_TOLERANCES = (0.01, 0.05, 0.2)


def deviation_profile(states, nominal_by_step):
    """Per-step position and velocity deviation from the nominal, as JSON lists."""
    position, velocity = [], []
    for state in states:
        nominal = nominal_by_step.get(int(state.time_step))
        if nominal is None:
            continue
        position.append(round(float(np.linalg.norm(
            np.asarray(state.position, dtype=float) - np.asarray(nominal.position, dtype=float)
        )), 4))
        velocity.append(round(abs(float(state.velocity) - float(nominal.velocity)), 4))
    return {"position_dev_profile": json.dumps(position), "velocity_dev_profile": json.dumps(velocity)}


def trajectory_metrics(states, nominal_by_step, dt):
    """Deviation and comfort metrics of a repaired trajectory."""
    position_dev, velocity_dev, changed = [], [], []
    last_above = {tol: 0 for tol in EFFECTIVE_REJOIN_TOLERANCES}
    start_step = min(nominal_by_step)
    for state in states:
        nominal = nominal_by_step.get(int(state.time_step))
        if nominal is None:
            continue
        dp = float(
            np.linalg.norm(
                np.asarray(state.position, dtype=float)
                - np.asarray(nominal.position, dtype=float)
            )
        )
        dv = abs(float(state.velocity) - float(nominal.velocity))
        position_dev.append(dp)
        velocity_dev.append(dv)
        if dp > 1.0e-3 or dv > 1.0e-3:
            changed.append(int(state.time_step))
        for tol in EFFECTIVE_REJOIN_TOLERANCES:
            if dp > tol or dv > tol:
                last_above[tol] = int(state.time_step) - start_step + 1
    velocities = np.asarray([float(state.velocity) for state in states])
    accelerations = np.diff(velocities) / dt if len(velocities) > 1 else np.zeros(1)
    jerks = np.diff(accelerations) / dt if len(accelerations) > 1 else np.zeros(1)
    first_step = int(states[0].time_step)
    return {
        "sum_position_dev": float(np.sum(position_dev)),
        "max_position_dev": float(np.max(position_dev, initial=0.0)),
        "terminal_position_dev": float(position_dev[-1]) if position_dev else 0.0,
        "max_velocity_dev": float(np.max(velocity_dev, initial=0.0)),
        "changed_steps": len(changed),
        "first_changed_index": (min(changed) - first_step) if changed else "",
        "last_changed_index": (max(changed) - first_step) if changed else "",
        "max_abs_acceleration": float(np.max(np.abs(accelerations))),
        "max_acceleration": float(np.max(accelerations)),
        "min_acceleration": float(np.min(accelerations)),
        "max_abs_jerk": float(np.max(np.abs(jerks))),
        # First step from which position and velocity stay within tolerance.
        **{f"effective_rejoin_{tol}": last_above[tol] for tol in EFFECTIVE_REJOIN_TOLERANCES},
        "last_quarter_position_dev": float(np.sum(position_dev[-len(position_dev) // 4:])),
    }


def run_case(payload):
    """Run every scan for one case inside the current (isolated) process."""
    import batch_test_vp_repairer_all_rules_updated as batch
    import crrepairer.smt.monitor_wrapper as monitor_wrapper
    from crrepairer.smt.monitor_wrapper import STLRuleMonitor
    from crrepairer.utils.repair import retrieve_ego_vehicle

    from connectback_demo.rejoin_repairer import (
        RejoinVPTrajectoryRepairer,
        rejoin_dynamics_feasible,
    )

    group = payload["group"]
    case = payload["case"]
    options = payload["options"]
    if not options.get("original_tv"):
        from connectback_demo.tv_patch import install as install_tv_patch

        install_tv_patch()  # tv_patch.py: element-wise tv for RG rules, aligned pastified tv for IN rules
    if options.get("theory"):
        from connectback_demo.theory_propagation import theory_repairer

        RejoinVPTrajectoryRepairer = theory_repairer(RejoinVPTrajectoryRepairer)
    if options.get("objective"):
        from connectback_demo.rejoin_objective import objective_repairer

        RejoinVPTrajectoryRepairer = objective_repairer(
            RejoinVPTrajectoryRepairer, options["objective"]
        )
    if options.get("embedded_filter"):
        from connectback_demo.embedded_filter import EmbeddedFilterMixin

        _base_repairer = RejoinVPTrajectoryRepairer

        class RejoinVPTrajectoryRepairer(EmbeddedFilterMixin, _base_repairer):  # noqa: F811
            pass
    if options.get("unified_anchors"):
        from connectback_demo.unified_anchors import install as install_unified_anchors

        install_unified_anchors()  # rule-level anchor set K (unified_anchors.py)
    summary = {"group": group, **case, "error": ""}
    attempts = []
    signal.signal(signal.SIGALRM, _alarm_handler)
    devnull = open(os.devnull, "w")
    case_start = time.time()

    spec = batch.RULE_SPECS[group]
    with contextlib.redirect_stdout(devnull):
        config = batch.build_config(
            group, case, "vp", spec["vp_planner"], spec["vp_constraint_mode"]
        )
        limits = options.get("limits")
        if limits:
            # Comfort limits for every mode, so catch-up rejoins cannot rely
            # on the model's broad numerical acceleration/jerk bounds.
            qp_veh_config = config.vehicle.qp_veh_config
            (qp_veh_config.a_lon_min, qp_veh_config.a_lon_max,
             qp_veh_config.j_lon_min, qp_veh_config.j_lon_max) = limits
        ego_vehicle = retrieve_ego_vehicle(config)
        if spec.get("populate_acceleration"):
            batch.populate_acceleration(ego_vehicle, config.scenario.dt)
        original_get_config = batch.patch_rtamt_bound_alignment_for_batch(config)
        try:
            rule_monitor = STLRuleMonitor(config)
        finally:
            if original_get_config is not None:
                monitor_wrapper.get_traffic_rule_config = original_get_config
        repairer = RejoinVPTrajectoryRepairer(rule_monitor, ego_vehicle, config)
        batch.disable_visualization(repairer)
        repairer.rejoin_exact_projection = bool(options.get("exact_projection"))
        repairer.exact_junction_bounds = bool(options.get("exact_junction"))
        repairer.nominal_branch_guidance = bool(options.get("nominal_branch"))
        if options.get("embedded_filter"):
            repairer.embedded_skip = not options.get("no_embedded_skip")
            repairer.embedded_learn = bool(options.get("embedded_learn"))
            repairer.filter_max_level = int(options.get("filter_max_level") or 3)
            repairer.embedded_reuse = not options.get("no_constraint_reuse")
            repairer.embedded_reuse_validate = bool(options.get("validate_constraint_reuse"))
            if options.get("no_l3_polytope"):
                repairer.filter_l3_polytope = False
            if options.get("no_polytope_vertex_cap"):
                repairer.filter_polytope_vertex_caps = None
            if options.get("complete_level2"):
                repairer.filter_complete_level2 = True  # report the eager-order level and literals
        repairer.nominal_branch_mode = options.get("nominal_branch_mode", "nominal")
        repairer.bridge_counterexample_leads = bool(options.get("counterexample_leads"))
        repairer.bridge_early_rejoin = bool(options.get("early_rejoin"))
        repairer.bridge_early_rejoin_monitor_tries = int(options.get("early_rejoin_tries") or 2)
        repairer.bridge_late_start = bool(options.get("late_start"))
        if options.get("no_lp_smoothing"):
            from connectback_demo.lp_no_smoothing import install as install_no_smoothing

            install_no_smoothing()
            repairer.bridge_lp_smoothing = False

    dt = float(config.scenario.dt)
    all_states = [ego_vehicle.initial_state] + list(
        ego_vehicle.prediction.trajectory.state_list
    )
    nominal_by_step = {int(state.time_step): state for state in all_states}
    horizon = len(all_states) - 1
    amin, amax, jmin, jmax = repairer._get_longitudinal_planning_limits()
    vmax = float(config.vehicle.qp_veh_config.v_lon_max)
    positions = np.asarray([state.position for state in all_states], dtype=float)
    arc = np.concatenate(
        ([0.0], np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=1)))
    )
    v_nom = np.asarray([max(0.0, float(state.velocity)) for state in all_states])
    a0 = float(getattr(all_states[0], "acceleration", 0.0) or 0.0)
    summary.update(
        {
            "horizon": horizon,
            "dt": dt,
            "tv": rule_monitor.tv_time_step,
            "limits": json.dumps([amin, amax, jmin, jmax, vmax]),
        }
    )

    if any(str(r).startswith("R_IN") for r in config.repair.rules):
        # Case-level preprocessing (9.20), not part of any attempt's time: the
        # IN turning atoms' shape test along the fixed ego path.
        from crrepairer.repairer.vp.semantic_predicate_regions import precompute_turning_shape_samples

        pre_start = time.process_time()
        try:
            with contextlib.redirect_stdout(devnull):
                summary["pre_turning_samples"] = bool(precompute_turning_shape_samples(repairer))
        except Exception as exc:  # noqa: BLE001 - the repair then samples by itself
            summary["pre_turning_samples"] = f"error: {type(exc).__name__}: {exc}"[:200]
        summary["pre_turning_samples_cpu"] = time.process_time() - pre_start

    def attempt(mode, rejoin_index=None, delay=0, bridge=True):
        config.repair.bridge_mode = bool(bridge)
        if rejoin_index is None:
            repairer.clear_rejoin()
        else:
            repairer.set_rejoin(rejoin_index, delay)
        row = {
            "group": group,
            "scenario_id": case["scenario_id"],
            "ego_id": case["ego_id"],
            "mode": mode,
            "rejoin_index": "" if rejoin_index is None else int(rejoin_index),
            "delay": int(delay),
            "success": False,
            "error": "",
        }
        start = time.time()
        cpu_start = time.process_time()
        trajectory = None
        signal.alarm(int(options["attempt_timeout"]))
        try:
            with contextlib.redirect_stdout(devnull):
                trajectory = repairer.repair(check_flag=True)
                if trajectory is not None:
                    updated_tv, _ = repairer.calc_tv_updated(
                        trajectory.state_list, repairer.tc
                    )
                    row["success"] = bool(math.isinf(updated_tv) and updated_tv > 0)
                    if not row["success"]:
                        row["error"] = f"non-compliant updated_tv={updated_tv}"
                else:
                    row["error"] = "repair returned None"
        except AttemptTimeout:
            row["error"] = "attempt timeout"
        except Exception as exc:  # noqa: BLE001 - record and continue scanning
            row["error"] = f"{type(exc).__name__}: {exc}"[:300]
        finally:
            signal.alarm(0)
        row["wall_time"] = time.time() - start
        row["cpu_time"] = time.process_time() - cpu_start
        row.update({f"rt_{k}": v for k, v in (getattr(repairer, "runtime_breakdown", None) or {}).items()})
        row.update(getattr(repairer, "embedded_stats", None) or {})
        row["core_time"] = float(getattr(repairer, "core_runtime", 0.0) or 0.0)
        row["iterations"] = int(getattr(repairer, "nr_iter", 0) or 0)
        row["successful_repair_mode"] = getattr(repairer, "successful_repair_mode", "")
        row.update(getattr(repairer, "theory_stats", None) or {})
        row.update(getattr(repairer, "cex_stats", None) or {})
        row.update(getattr(repairer, "early_stats", None) or {})
        if trajectory is not None:
            row.update(trajectory_metrics(trajectory.state_list, nominal_by_step, dt))
            if options.get("save_profiles"):
                row.update(deviation_profile(trajectory.state_list, nominal_by_step))
        attempts.append(row)
        return row

    def physically_feasible(rejoin_index, delay):
        return rejoin_dynamics_feasible(
            arc, v_nom, a0, rejoin_index, delay, dt, amin, amax, jmin, jmax,
            vmax, position_tolerance=float(options["precheck_position_tolerance"]),
        )

    try:
        if options.get("only_at_end"):
            if options.get("with_onesided"):
                onesided = attempt("onesided", bridge=False)
                summary["onesided_success"] = onesided["success"]
            repairer.nominal_branch_anchor_count = 0
            row = attempt("rejoin_at_end", rejoin_index=horizon, delay=0)
            row["nominal_branch_anchors"] = getattr(repairer, "nominal_branch_anchor_count", 0)
            summary["guided_success"] = row["success"] if options.get("nominal_branch") else ""
            if options.get("nominal_branch") and not row["success"]:
                # Fall back to the unguided global branch.
                repairer.nominal_branch_guidance = False
                row = attempt("rejoin_at_end_unguided", rejoin_index=horizon, delay=0)
                repairer.nominal_branch_guidance = True
            summary["rejoin_at_end_success"] = row["success"]
            summary["attempt_count"] = len(attempts)
            summary["case_wall_time"] = time.time() - case_start
            return {"summary": summary, "attempts": attempts}
        onesided = attempt("onesided", bridge=False)
        fixed_end = attempt("fixed_end", bridge=True)
        # Same fixed endpoint through the rejoin code path (suffix-free, so
        # only the terminal state at T is pinned): the fair "rejoin at T".
        rejoin_at_end = attempt("rejoin_at_end", rejoin_index=horizon, delay=0)
        summary["onesided_success"] = onesided["success"]
        summary["fixed_end_success"] = fixed_end["success"]
        summary["rejoin_at_end_success"] = rejoin_at_end["success"]
        for name, row in (("onesided", onesided), ("fixed_end", fixed_end),
                          ("rejoin_at_end", rejoin_at_end)):
            for key in ("sum_position_dev", "changed_steps", "last_changed_index",
                        "max_abs_acceleration", "core_time"):
                summary[f"{name}_{key}"] = row.get(key, "")

        past = PAST_HORIZON_STEPS.get(group)
        last_violation = int(payload["screen"].get("last_violation_index") or 0)
        future = int(payload["screen"].get("monitor_future_steps") or 0)
        lower = 2 if past is None else max(2, last_violation - past - future + 1)
        summary["rejoin_lower_bound"] = lower

        physics_first = ""
        rejoin_success = None
        budget = int(options["max_rejoin_attempts"])
        for c in range(lower, horizon + 1):
            if not physically_feasible(c, 0):
                continue
            if physics_first == "":
                physics_first = c
            if budget <= 0:
                break
            budget -= 1
            row = attempt("rejoin", rejoin_index=c, delay=0, bridge=True)
            if row["success"]:
                rejoin_success = row
                break
        summary["physics_first_rejoin_index"] = physics_first
        summary["rejoin_success"] = rejoin_success is not None
        summary["rejoin_index"] = rejoin_success["rejoin_index"] if rejoin_success else ""
        for key in ("sum_position_dev", "changed_steps", "max_abs_acceleration",
                    "max_acceleration", "core_time"):
            summary[f"rejoin_{key}"] = rejoin_success.get(key, "") if rejoin_success else ""

        run_delay = options["delay_for_all"] or rejoin_success is None
        delay_success = None
        if run_delay:
            budget = int(options["max_delay_attempts"])
            for delay in options["delays"]:
                if budget <= 0 or delay_success is not None:
                    break
                for c in range(max(lower, delay + 1), horizon):
                    if budget <= 0:
                        break
                    if not physically_feasible(c, delay):
                        continue
                    budget -= 1
                    row = attempt("delay", rejoin_index=c, delay=delay, bridge=True)
                    if row["success"]:
                        delay_success = row
                        break
        summary["delay_scanned"] = run_delay
        summary["delay_success"] = delay_success is not None
        summary["delay"] = delay_success["delay"] if delay_success else ""
        summary["delay_rejoin_index"] = delay_success["rejoin_index"] if delay_success else ""
        for key in ("sum_position_dev", "changed_steps", "max_abs_acceleration",
                    "max_acceleration", "core_time"):
            summary[f"delay_{key}"] = delay_success.get(key, "") if delay_success else ""
    except Exception as exc:  # noqa: BLE001
        summary["error"] = f"{type(exc).__name__}: {exc}"[:300]
        traceback.print_exc(file=sys.stderr)
    summary["attempt_count"] = len(attempts)
    summary["case_wall_time"] = time.time() - case_start
    return {"summary": summary, "attempts": attempts}


def run_case_isolated(payload, timeout):
    cmd = [sys.executable, str(Path(__file__).resolve()), "--case", json.dumps(payload)]
    work_root = Path(payload["options"]["work_root"])
    work_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rejoin_", dir=work_root) as work_dir:
        env = os.environ.copy()
        env["CRREPAIR_BATCH_CASE_OUTPUT_ROOT"] = str(Path(work_dir) / "output")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env.setdefault("MPLCONFIGDIR", str(Path(work_dir) / "mpl"))
        try:
            completed = subprocess.run(
                cmd, cwd=work_dir, env=env, capture_output=True, text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return {"summary": {"group": payload["group"], **payload["case"],
                                "error": f"case timeout after {timeout}s"},
                    "attempts": []}
    for line in reversed(completed.stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX):])
    tail = completed.stderr.strip().splitlines()[-3:]
    return {"summary": {"group": payload["group"], **payload["case"],
                        "error": f"no result (exit={completed.returncode}): {tail}"},
            "attempts": []}


def write_csv(path, rows):
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", help=argparse.SUPPRESS)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--groups", default="")
    parser.add_argument("--limit-per-group", type=int, default=None)
    parser.add_argument("--output-prefix", type=Path,
                        default=DEMO_DIR / "results" / "rejoin_scan")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--case-timeout", type=int, default=1800)
    parser.add_argument("--attempt-timeout", type=int, default=60)
    parser.add_argument("--max-rejoin-attempts", type=int, default=60)
    parser.add_argument("--max-delay-attempts", type=int, default=120)
    parser.add_argument("--delays", default=",".join(map(str, DEFAULT_DELAYS)))
    parser.add_argument("--delay-for-all", action="store_true")
    parser.add_argument("--exact-projection", action="store_true")
    parser.add_argument("--exact-junction", action="store_true",
                        help="check the pinned junction state exactly (monitor) instead of extracted bounds")
    parser.add_argument("--nominal-branch", action="store_true",
                        help="nominal-guided per-anchor branch for RG1 (prototype), with unguided fallback")
    parser.add_argument("--nominal-branch-mode", choices=("nominal", "exact"), default="nominal",
                        help="branch bound: nominal run-start position or exact lane-change boundary")
    parser.add_argument("--with-onesided", action="store_true",
                        help="with --only-at-end: also run the one-sided baseline")
    parser.add_argument("--save-profiles", action="store_true",
                        help="store per-step deviation lists in the attempts CSV")
    parser.add_argument("--theory", action="store_true",
                        help="unit lemmas and infeasible cores in the rejoin SAT loop")
    parser.add_argument("--objective", default="",
                        help="LP objective variant of rejoin_objective.VARIANTS")
    parser.add_argument("--unified-anchors", action="store_true",
                        help="rule-level constraint-activation anchors K (unified_anchors.py)")
    parser.add_argument("--original-tv", action="store_true",
                        help="use the monitor's original tv computation (default: tv_patch.py for RG rules)")
    parser.add_argument("--embedded-filter", action="store_true",
                        help="run the rejoin pre-filter inside the rejoin repair (embedded_filter.py)")
    parser.add_argument("--no-embedded-skip", action="store_true",
                        help="with --embedded-filter: do not reject SAT models with known-infeasible literals")
    parser.add_argument("--filter-max-level", type=int, default=3, choices=(1, 2, 3),
                        help="with --embedded-filter: highest filter level run (per-level ablation; the method uses 3)")
    parser.add_argument("--no-constraint-reuse", action="store_true",
                        help="with --embedded-filter: extract every model's constraints again (no reuse of the filter's)")
    parser.add_argument("--validate-constraint-reuse", action="store_true",
                        help="with --embedded-filter: on a reuse hit extract anyway and count differences (ef_reuse_mismatch)")
    parser.add_argument("--no-l3-polytope", action="store_true",
                        help="with --embedded-filter: level 3 with interval propagation only (no polytope)")
    parser.add_argument("--complete-level2", action="store_true",
                        help="after a lazy refutation, complete level 2 to report the eager-order level and literals")
    parser.add_argument("--no-polytope-vertex-cap", action="store_true",
                        help="with --embedded-filter: no per-rule vertex cap for the level-3 polytope (comparison)")
    parser.add_argument("--counterexample-leads", action="store_true",
                        help="RG1: add the vehicle of a rejected candidate's first RG1 violation to the protected leads and re-solve")
    parser.add_argument("--early-rejoin", action="store_true",
                        help="after an accepted rejoin at T: re-solve only the LP (same SAT model and constraints) "
                             "pinned to the nominal from the earliest feasible step c (bisection), keep it if the monitor accepts")
    parser.add_argument("--late-start", action="store_true",
                        help="with --early-rejoin: also keep the nominal before the latest feasible start b (window repair [b, c])")
    parser.add_argument("--early-rejoin-tries", type=int, default=2,
                        help="with --early-rejoin: monitor checks of earlier candidates before keeping the solution at T")
    parser.add_argument("--no-lp-smoothing", action="store_true",
                        help="rejoin LP without the second (smoothing) stage (lp_no_smoothing.py)")
    parser.add_argument("--embedded-learn", action="store_true",
                        help="with --embedded-filter: add the filter's infeasible literals/sets to the SAT formula as clauses")
    parser.add_argument("--only-at-end", action="store_true",
                        help="only run the rejoin-at-T attempt")
    parser.add_argument("--limits", default="",
                        help="amin,amax,jmin,jmax applied to every mode")
    parser.add_argument("--precheck-position-tolerance", type=float, default=0.5)
    parser.add_argument("--append-highd-steps", type=int, default=0)
    parser.add_argument("--backfill-prefix", action="store_true")
    parser.add_argument("--target-final-step", type=int, default=None)
    parser.add_argument("--path-rewrite", default="",
                        help="OLD=NEW prefix rewrite for scenario_path columns")
    parser.add_argument("--work-root", type=Path,
                        default=Path(tempfile.gettempdir()) / "rejoin_scan_work")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.case:
        payload = json.loads(args.case)
        result = run_case(payload)
        print(RESULT_PREFIX + json.dumps(result, default=str), flush=True)
        return

    import batch_test_vp_repairer_all_rules_updated as batch

    os.environ[batch.VP_BRIDGE_MODE_ENV] = "1"
    os.environ[batch.VP_SAT_SOLVER_MODE_ENV] = "domain_dpll"
    os.environ[batch.VP_BRIDGE_FIX_TERMINAL_ACCELERATION_ENV] = "0"
    os.environ[batch.VP_BRIDGE_TERMINAL_POSITION_TOLERANCE_ENV] = "0"
    os.environ[batch.VP_BRIDGE_TERMINAL_VELOCITY_TOLERANCE_ENV] = "0"
    os.environ[batch.VP_HIGHD_APPEND_STEPS_ENV] = str(args.append_highd_steps)
    os.environ[batch.VP_HIGHD_ALLOW_PARTIAL_ENV] = "1"
    os.environ[batch.VP_HIGHD_BACKFILL_PREFIX_ENV] = "1" if args.backfill_prefix else "0"
    if args.target_final_step is None:
        os.environ.pop(batch.VP_HIGHD_TARGET_FINAL_STEP_ENV, None)
    else:
        os.environ[batch.VP_HIGHD_TARGET_FINAL_STEP_ENV] = str(args.target_final_step)

    groups = {g.strip() for g in args.groups.split(",") if g.strip()}
    old_prefix, _, new_prefix = args.path_rewrite.partition("=")
    with args.candidates.open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if _is_true(row["candidate"])]
    if groups:
        rows = [row for row in rows if row["group"] in groups]
    if args.limit_per_group is not None:
        counts, kept = {}, []
        for row in rows:
            counts[row["group"]] = counts.get(row["group"], 0) + 1
            if counts[row["group"]] <= args.limit_per_group:
                kept.append(row)
        rows = kept

    options = {
        "attempt_timeout": args.attempt_timeout,
        "max_rejoin_attempts": args.max_rejoin_attempts,
        "max_delay_attempts": args.max_delay_attempts,
        "delays": [int(d) for d in args.delays.split(",") if d.strip()],
        "delay_for_all": bool(args.delay_for_all),
        "exact_projection": bool(args.exact_projection),
        "exact_junction": bool(args.exact_junction),
        "only_at_end": bool(args.only_at_end),
        "with_onesided": bool(args.with_onesided),
        "unified_anchors": bool(args.unified_anchors),
        "original_tv": bool(args.original_tv),
        "objective": args.objective,
        "theory": bool(args.theory),
        "embedded_filter": bool(args.embedded_filter),
        "no_embedded_skip": bool(args.no_embedded_skip),
        "embedded_learn": bool(args.embedded_learn),
        "counterexample_leads": bool(args.counterexample_leads),
        "early_rejoin": bool(args.early_rejoin),
        "early_rejoin_tries": int(args.early_rejoin_tries),
        "late_start": bool(args.late_start),
        "no_lp_smoothing": bool(args.no_lp_smoothing),
        "filter_max_level": int(args.filter_max_level),
        "no_constraint_reuse": bool(args.no_constraint_reuse),
        "validate_constraint_reuse": bool(args.validate_constraint_reuse),
        "no_l3_polytope": bool(args.no_l3_polytope),
        "no_polytope_vertex_cap": bool(args.no_polytope_vertex_cap),
        "complete_level2": bool(args.complete_level2),
        "save_profiles": bool(args.save_profiles),
        "nominal_branch": bool(args.nominal_branch),
        "nominal_branch_mode": args.nominal_branch_mode,
        "precheck_position_tolerance": args.precheck_position_tolerance,
        "limits": [float(x) for x in args.limits.split(",")] if args.limits else None,
        "work_root": str(args.work_root),
    }
    payloads = []
    for row in rows:
        path = row.get("scenario_path", "")
        if old_prefix and path.startswith(old_prefix):
            path = new_prefix + path[len(old_prefix):]
        payloads.append({
            "group": row["group"],
            "case": {"scenario_id": row["scenario_id"], "scenario_path": path,
                     "ego_id": int(row["ego_id"]), "rule": row["rule"]},
            "screen": {key: row.get(key, "") for key in (
                "first_violation_index", "last_violation_index", "recovery_index",
                "compliant_suffix_steps", "monitor_future_steps", "trace_length")},
            "options": options,
        })

    summaries, attempts = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_case_isolated, p, args.case_timeout): p for p in payloads}
        for done, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            summary = result["summary"]
            summaries.append(summary)
            attempts.extend(result["attempts"])
            print(
                f"[{done}/{len(payloads)}] {summary.get('group')} {summary.get('scenario_id')} "
                f"ego={summary.get('ego_id')} onesided={summary.get('onesided_success')} "
                f"fixed_end={summary.get('fixed_end_success')} "
                f"rejoin={summary.get('rejoin_success')}@{summary.get('rejoin_index')} "
                f"delay={summary.get('delay_success')}@{summary.get('delay')}/"
                f"{summary.get('delay_rejoin_index')} err={summary.get('error', '')[:80]}",
                flush=True,
            )
            if done % 10 == 0:
                write_csv(Path(f"{args.output_prefix}_summary.csv"), summaries)
                write_csv(Path(f"{args.output_prefix}_attempts.csv"), attempts)
    write_csv(Path(f"{args.output_prefix}_summary.csv"), summaries)
    write_csv(Path(f"{args.output_prefix}_attempts.csv"), attempts)
    print(f"wrote {len(summaries)} cases to {args.output_prefix}_summary.csv", flush=True)


if __name__ == "__main__":
    main()
