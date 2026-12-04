#!/usr/bin/env python3
"""Diagnose RG1 bridge infeasibility with safety and terminal slack LPs.

The diagnostic never changes repair acceptance.  It instruments the first
failed bridge LP for each already-classified safe-distance failure and asks:

* how many metres of uniform safe-distance relaxation make the fixed endpoint
  feasible;
* how far the terminal position or velocity must move while safety stays hard;
* whether removing the fixed terminal altogether restores feasibility; and
* whether replacing conservative secants by the exact convex quadratic
  safe-distance constraint restores feasibility.
"""

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULT_PREFIX = "__RG1_SLACK_DIAGNOSTIC__="
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "examples") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "examples"))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--failure-diagnostics",
        type=Path,
        default=REPO_ROOT
        / "output/rg1_extended60_same_lane_refined_failure_diagnostics.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT
        / "output/rg1_extended60_safe_distance_slack_diagnostics.csv",
    )
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--case-json", default=None)
    return parser.parse_args()


def padded_matrix(matrix, extra_columns):
    if matrix is None:
        return None
    matrix = np.asarray(matrix, dtype=float)
    return np.pad(matrix, ((0, 0), (0, extra_columns)))


def solve_uniform_safe_slack(
    A_ub, b_ub, A_eq, b_eq, bounds, coupled_count
):
    n_x = len(bounds)
    objective = np.zeros(n_x + 1)
    objective[-1] = 1.0
    relaxed_A_ub = padded_matrix(A_ub, 1)
    relaxed_A_ub[:coupled_count, -1] = -1.0
    result = linprog(
        c=objective,
        A_ub=relaxed_A_ub,
        b_ub=b_ub,
        A_eq=padded_matrix(A_eq, 1),
        b_eq=b_eq,
        bounds=list(bounds) + [(0.0, None)],
        method="highs",
    )
    return float(result.x[-1]) if result.success else math.inf


def solve_terminal_relaxation(
    A_ub,
    b_ub,
    A_eq,
    b_eq,
    bounds,
    T,
    target_s,
    target_v,
    relax_s,
    relax_v,
    velocity_upper,
):
    n_x = len(bounds)
    extra = int(relax_s) + int(relax_v)
    objective = np.zeros(n_x + extra)
    relaxed_bounds = list(bounds)
    s_index = T - 1
    v_index = 2 * T - 1
    if relax_s:
        relaxed_bounds[s_index] = (0.0, None)
    else:
        relaxed_bounds[s_index] = (target_s, target_s)
    if relax_v:
        relaxed_bounds[v_index] = (0.0, velocity_upper)
    else:
        relaxed_bounds[v_index] = (target_v, target_v)

    rows = []
    rhs = []
    next_aux = n_x
    s_aux = v_aux = None
    if relax_s:
        s_aux = next_aux
        next_aux += 1
        objective[s_aux] = 1.0
        row = np.zeros(n_x + extra)
        row[s_index], row[s_aux] = 1.0, -1.0
        rows.append(row)
        rhs.append(target_s)
        row = np.zeros(n_x + extra)
        row[s_index], row[s_aux] = -1.0, -1.0
        rows.append(row)
        rhs.append(-target_s)
    if relax_v:
        v_aux = next_aux
        objective[v_aux] = 1.0
        row = np.zeros(n_x + extra)
        row[v_index], row[v_aux] = 1.0, -1.0
        rows.append(row)
        rhs.append(target_v)
        row = np.zeros(n_x + extra)
        row[v_index], row[v_aux] = -1.0, -1.0
        rows.append(row)
        rhs.append(-target_v)

    relaxed_A_ub = padded_matrix(A_ub, extra)
    if rows:
        relaxed_A_ub = np.vstack((relaxed_A_ub, np.asarray(rows)))
        relaxed_b_ub = np.concatenate((b_ub, np.asarray(rhs)))
    else:
        relaxed_b_ub = b_ub
    result = linprog(
        c=objective,
        A_ub=relaxed_A_ub,
        b_ub=relaxed_b_ub,
        A_eq=padded_matrix(A_eq, extra),
        b_eq=b_eq,
        bounds=relaxed_bounds + [(0.0, None)] * extra,
        method="highs",
    )
    if not result.success:
        return None
    return {
        "position_shift": float(result.x[s_index] - target_s),
        "velocity_shift": float(result.x[v_index] - target_v),
        "position_abs": (
            float(result.x[s_aux]) if s_aux is not None else 0.0
        ),
        "velocity_abs": (
            float(result.x[v_aux]) if v_aux is not None else 0.0
        ),
    }


def solve_free_terminal(
    A_ub, b_ub, A_eq, b_eq, bounds, T, velocity_upper
):
    free_bounds = list(bounds)
    free_bounds[T - 1] = (0.0, None)
    free_bounds[2 * T - 1] = (0.0, velocity_upper)
    result = linprog(
        c=np.zeros(len(bounds)),
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=free_bounds,
        method="highs",
    )
    return bool(result.success)


def remove_fixed_terminal_backward_box(repairer, context, bounds, T):
    """Replace active backward-box faces by their forward-only counterparts.

    Merely freeing the last two variable bounds is not a terminal-relaxation
    experiment: every earlier bridge bound already contains the backward set
    generated from that terminal.  Preserve independent corridor/predicate
    faces and relax only faces equal to the forward/backward intersection.
    """
    cache = getattr(repairer, "_bridge_reachability_cache", None)
    if cache is None:
        return list(bounds)
    boxes = cache[1]
    forward_lower = np.asarray(boxes.forward_lower, dtype=float)[-T:]
    forward_upper = np.asarray(boxes.forward_upper, dtype=float)[-T:]
    intersection_lower = np.asarray(boxes.intersection_lower, dtype=float)[-T:]
    intersection_upper = np.asarray(boxes.intersection_upper, dtype=float)[-T:]
    relaxed = list(bounds)
    tolerance = 1.0e-6
    for time_index in range(T):
        for component, variable_index in (
            (0, time_index),
            (1, T + time_index),
        ):
            lower, upper = relaxed[variable_index]
            if lower is not None and abs(
                float(lower) - float(intersection_lower[time_index, component])
            ) <= tolerance:
                lower = float(forward_lower[time_index, component])
            if upper is not None and abs(
                float(upper) - float(intersection_upper[time_index, component])
            ) <= tolerance:
                upper = float(forward_upper[time_index, component])
            relaxed[variable_index] = (lower, upper)
    # The production bridge explicitly overwrites the final state with a
    # singleton after intersecting the boxes.  Always restore its forward set.
    relaxed[T - 1] = (
        float(forward_lower[-1, 0]),
        float(forward_upper[-1, 0]),
    )
    relaxed[2 * T - 1] = (
        float(forward_lower[-1, 1]),
        float(forward_upper[-1, 1]),
    )
    return relaxed


def solve_exact_quadratic_safe_distance(
    A_ub,
    b_ub,
    A_eq,
    b_eq,
    bounds,
    coupled_rows,
    linearization_debug,
    T,
    follow_deceleration,
    reaction_time,
):
    import cvxpy as cp

    n_x = len(bounds)
    x = cp.Variable(n_x)
    constraints = []
    coupled_count = len(coupled_rows)
    if A_eq is not None:
        constraints.append(np.asarray(A_eq) @ x == np.asarray(b_eq))
    if A_ub is not None and len(A_ub) > coupled_count:
        constraints.append(
            np.asarray(A_ub)[coupled_count:] @ x
            <= np.asarray(b_ub)[coupled_count:]
        )
    for index, (lower, upper) in enumerate(bounds):
        if lower is not None:
            constraints.append(x[index] >= float(lower))
        if upper is not None:
            constraints.append(x[index] <= float(upper))

    cursor = 0
    max_secant_error = 0.0
    for debug in linearization_debug:
        segment_count = int(debug["segment_count"])
        if segment_count <= 0 or cursor + segment_count > coupled_count:
            return "reconstruction_failed", math.nan
        velocity_lower = float(debug["velocity_lower"])
        velocity_upper = float(debug["velocity_upper"])
        edges = np.linspace(
            velocity_lower, velocity_upper, segment_count + 1
        )
        segment_width = float(edges[1] - edges[0])
        max_secant_error = max(
            max_secant_error,
            segment_width * segment_width / (8.0 * follow_deceleration),
        )
        time_index, coefficient, upper_bound = coupled_rows[cursor]
        segment_upper = float(edges[1])
        exact_distance_at_upper = (
            segment_upper * segment_upper / (2.0 * follow_deceleration)
            + reaction_time * segment_upper
        )
        intercept = exact_distance_at_upper - float(coefficient) * segment_upper
        exact_cap = float(upper_bound) + intercept
        constraints.append(
            x[int(time_index)]
            + cp.square(x[T + int(time_index)])
            / (2.0 * follow_deceleration)
            + reaction_time * x[T + int(time_index)]
            <= exact_cap
        )
        cursor += segment_count
    if cursor != coupled_count:
        return "reconstruction_failed", max_secant_error
    problem = cp.Problem(cp.Minimize(0.0), constraints)
    try:
        problem.solve(solver="CLARABEL")
    except Exception:
        problem.solve(solver="ECOS")
    return str(problem.status), max_secant_error


def diagnose_case(case):
    import crrepairer.repairer.vp.optimization as optimization_module
    from diagnose_rg1_monitor_rejections import build_repairer

    repairer = build_repairer(case["scenario_id"], int(case["ego_id"]))
    original_solver = repairer._solve_velocity_planning_lp
    original_linprog = optimization_module.linprog
    context = {}
    diagnostic = {}

    def solver_wrapper(*args, **kwargs):
        context.clear()
        context.update(kwargs)
        return original_solver(*args, **kwargs)

    def linprog_wrapper(*args, **kwargs):
        result = original_linprog(*args, **kwargs)
        if result.success or diagnostic or not context:
            return result
        coupled_rows = tuple(
            getattr(repairer, "_vp_coupled_sv_upper_constraints", ())
        )
        if not coupled_rows:
            return result
        A_ub = kwargs.get("A_ub")
        b_ub = kwargs.get("b_ub")
        A_eq = kwargs.get("A_eq")
        b_eq = kwargs.get("b_eq")
        bounds = kwargs.get("bounds")
        if A_ub is None or len(A_ub) < len(coupled_rows):
            return result
        T = len(context["s_hat"])
        target_s = float(context["s_hat"][-1])
        target_v = float(context["v_hat"][-1])
        velocity_upper = float(repairer.config.vehicle.qp_veh_config.v_lon_max)
        follow_vehicle = repairer.rule_monitor.world.vehicle_by_id(
            repairer.ego_vehicle.obstacle_id
        )
        follow_deceleration = abs(
            float(follow_vehicle.vehicle_param.get("a_min"))
        )
        reaction_time = float(follow_vehicle.vehicle_param.get("t_react"))

        safe_slack = solve_uniform_safe_slack(
            A_ub, b_ub, A_eq, b_eq, bounds, len(coupled_rows)
        )
        terminal_diagnostic_bounds = remove_fixed_terminal_backward_box(
            repairer, context, bounds, T
        )
        s_only = solve_terminal_relaxation(
            A_ub, b_ub, A_eq, b_eq, terminal_diagnostic_bounds,
            T, target_s, target_v,
            True, False, velocity_upper,
        )
        v_only = solve_terminal_relaxation(
            A_ub, b_ub, A_eq, b_eq, terminal_diagnostic_bounds,
            T, target_s, target_v,
            False, True, velocity_upper,
        )
        joint = solve_terminal_relaxation(
            A_ub, b_ub, A_eq, b_eq, terminal_diagnostic_bounds,
            T, target_s, target_v,
            True, True, velocity_upper,
        )
        free_terminal = solve_free_terminal(
            A_ub, b_ub, A_eq, b_eq, terminal_diagnostic_bounds,
            T, velocity_upper
        )
        exact_status, max_secant_error = solve_exact_quadratic_safe_distance(
            A_ub,
            b_ub,
            A_eq,
            b_eq,
            bounds,
            coupled_rows,
            tuple(
                getattr(
                    repairer,
                    "_last_rg1_safe_distance_linearization_debug",
                    (),
                )
            ),
            T,
            follow_deceleration,
            reaction_time,
        )
        if exact_status in {"optimal", "optimal_inaccurate"}:
            category = "secant_linearization_false_infeasible"
        elif not free_terminal:
            category = "safe_even_with_free_terminal_infeasible"
        elif joint is not None and (
            joint["position_abs"] <= 1.0
            and joint["velocity_abs"] <= 1.0
        ):
            category = "small_terminal_mismatch"
        else:
            category = "endpoint_horizon_conflict"
        diagnostic.update(
            {
                "scenario_id": case["scenario_id"],
                "ego_id": int(case["ego_id"]),
                "classification": category,
                "uniform_safe_slack_m": safe_slack,
                "exact_quadratic_status": exact_status,
                "max_secant_error_m": max_secant_error,
                "free_terminal_feasible": free_terminal,
                "terminal_s_only_abs_m": (
                    s_only["position_abs"] if s_only else math.inf
                ),
                "terminal_s_only_shift_m": (
                    s_only["position_shift"] if s_only else math.nan
                ),
                "terminal_v_only_abs_mps": (
                    v_only["velocity_abs"] if v_only else math.inf
                ),
                "terminal_v_only_shift_mps": (
                    v_only["velocity_shift"] if v_only else math.nan
                ),
                "terminal_joint_position_abs_m": (
                    joint["position_abs"] if joint else math.inf
                ),
                "terminal_joint_position_shift_m": (
                    joint["position_shift"] if joint else math.nan
                ),
                "terminal_joint_velocity_abs_mps": (
                    joint["velocity_abs"] if joint else math.inf
                ),
                "terminal_joint_velocity_shift_mps": (
                    joint["velocity_shift"] if joint else math.nan
                ),
            }
        )
        return result

    repairer._solve_velocity_planning_lp = solver_wrapper
    optimization_module.linprog = linprog_wrapper
    try:
        repairer.repair(check_flag=True)
    finally:
        optimization_module.linprog = original_linprog
        repairer._solve_velocity_planning_lp = original_solver
    if not diagnostic:
        raise RuntimeError("No failed safe-distance bridge LP was captured")
    return diagnostic


def parent_main(args):
    with args.failure_diagnostics.open(newline="") as csv_file:
        cases = [
            row
            for row in csv.DictReader(csv_file)
            if row["category"] == "safe_distance_dynamic_infeasible"
        ]
    rows = []
    for index, case in enumerate(cases, start=1):
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--case-json",
            json.dumps(
                {"scenario_id": case["scenario_id"], "ego_id": case["ego_id"]}
            ),
        ]
        completed = subprocess.run(
            command,
            cwd=REPO_ROOT,
            env={**os.environ, "MPLCONFIGDIR": "/tmp/matplotlib-rg1-slack"},
            capture_output=True,
            text=True,
            timeout=args.timeout,
        )
        payload = None
        for line in completed.stdout.splitlines():
            if line.startswith(RESULT_PREFIX):
                payload = json.loads(line[len(RESULT_PREFIX) :])
        if payload is None:
            payload = {
                "scenario_id": case["scenario_id"],
                "ego_id": case["ego_id"],
                "classification": "diagnostic_error",
                "error": (completed.stderr or completed.stdout)[-2000:],
            }
        rows.append(payload)
        print(
            f"[{index}/{len(cases)}] {case['scenario_id']} ego={case['ego_id']} "
            f"{payload['classification']}",
            flush=True,
        )
    fieldnames = []
    for row in rows:
        for field in row:
            if field not in fieldnames:
                fieldnames.append(field)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.output} rows={len(rows)}", flush=True)


def main():
    args = parse_args()
    if args.case_json:
        result = diagnose_case(json.loads(args.case_json))
        print(RESULT_PREFIX + json.dumps(result, allow_nan=True), flush=True)
        return
    parent_main(args)


if __name__ == "__main__":
    main()
