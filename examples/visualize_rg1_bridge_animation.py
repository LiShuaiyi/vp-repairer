#!/usr/bin/env python3
"""Animate an RG1 bridge candidate against its original trajectory.

The default case is the diagnostic example where the target-specific bridge LP
for vehicle 16 is feasible, but the complete RG1 monitor subsequently reports
vehicle 17.  The visualization intentionally captures that intermediate LP
candidate without changing the repairer's production acceptance behavior.
"""

import argparse
import copy
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "examples") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "examples"))

import batch_test_vp_repairer_all_rules_updated as batch
import crrepairer.smt.monitor_wrapper as monitor_wrapper
from crrepairer.repairer.vp_repairer import VPTrajectoryRepairer
from crrepairer.smt.monitor_wrapper import STLRuleMonitor
from crrepairer.utils.repair import retrieve_ego_vehicle


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario-id", default="DEU_LocationALower-11_4_T-1"
    )
    parser.add_argument("--ego-id", type=int, default=18)
    parser.add_argument("--target-id", type=int, default=16)
    parser.add_argument("--secondary-id", type=int, default=17)
    parser.add_argument("--append-highd-steps", type=int, default=40)
    parser.add_argument("--fps", type=int, default=6)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "output/rg1_bridge_11_4_ego18_target16.gif",
    )
    return parser.parse_args()


def all_obstacle_states(obstacle):
    states = [obstacle.initial_state]
    prediction = getattr(obstacle, "prediction", None)
    trajectory = getattr(prediction, "trajectory", None)
    states.extend(getattr(trajectory, "state_list", ()) or ())
    return {int(state.time_step): copy.deepcopy(state) for state in states}


def obstacle_dimensions(obstacle):
    shape = obstacle.obstacle_shape
    return float(getattr(shape, "length", 4.8)), float(
        getattr(shape, "width", 1.9)
    )


def vehicle_vertices(state, length, width):
    position = np.asarray(state.position, dtype=float)
    angle = float(getattr(state, "orientation", 0.0))
    forward = np.array([np.cos(angle), np.sin(angle)])
    left = np.array([-np.sin(angle), np.cos(angle)])
    return np.asarray(
        [
            position + 0.5 * length * forward + 0.5 * width * left,
            position + 0.5 * length * forward - 0.5 * width * left,
            position - 0.5 * length * forward - 0.5 * width * left,
            position - 0.5 * length * forward + 0.5 * width * left,
        ]
    )


def update_polygon(polygon, state, dimensions):
    if state is None:
        polygon.set_visible(False)
        return
    polygon.set_xy(vehicle_vertices(state, *dimensions))
    polygon.set_visible(True)


def evaluate_rule_trace(repairer, states):
    monitor = copy.copy(repairer.rule_monitor)
    world = copy.deepcopy(repairer.rule_monitor.world)
    monitor._world = world
    world_ego = world.vehicle_by_id(repairer.ego_vehicle.obstacle_id)
    repairer.update_ego_vehicle(
        world.road_network, world_ego, states, 0, world.dt
    )
    # ``evaluate_consecutively`` intentionally stops on the first violation,
    # which is correct for acceptance but hides whether a fixed terminal state
    # is also non-compliant.  Run the same Boolean evaluator to the end for the
    # diagnostic plot.
    evaluator = monitor.rule_eval[0]
    evaluator.reset(
        world.vehicle_by_id(monitor.vehicle_id),
        world,
        monitor.start_time_step,
    )
    monitor.switch_to_boolean(evaluator)
    trace = []
    other_ids = []
    while evaluator.current_time < evaluator.ego_vehicle.end_time:
        trace.append(evaluator.update())
        other_ids.append(evaluator.other_ids)
    return np.asarray(trace, dtype=float), other_ids


def other_id_at(other_ids, index):
    if index >= len(other_ids):
        return None
    value = other_ids[index]
    if value in (None, ()):
        return None
    if isinstance(value, (tuple, list, np.ndarray)):
        return int(value[0]) if len(value) else None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def capture_bridge_candidates(repairer):
    captured = []
    original_plan = repairer._repair_with_velocity_planning

    def capture(*args, **kwargs):
        trajectory = original_plan(*args, **kwargs)
        if trajectory is not None:
            captured.append(
                {
                    "trajectory": copy.deepcopy(trajectory),
                    "selected": tuple(
                        prop.name
                        for prop in (getattr(repairer, "_sel_prop", None) or ())
                    ),
                }
            )
        return trajectory

    repairer._repair_with_velocity_planning = capture
    try:
        repairer.repair(check_flag=True)
    finally:
        repairer._repair_with_velocity_planning = original_plan

    for item in captured:
        item["updated_tv"], item["violating_id"] = repairer.calc_tv_updated(
            item["trajectory"].state_list, repairer.tc
        )
    return captured


def make_config(args):
    os.environ[batch.VP_BRIDGE_MODE_ENV] = "1"
    os.environ[batch.VP_SAT_SOLVER_MODE_ENV] = "domain_dpll"
    os.environ[batch.VP_BRIDGE_FIX_TERMINAL_ACCELERATION_ENV] = "0"
    os.environ[batch.VP_HIGHD_APPEND_STEPS_ENV] = str(args.append_highd_steps)
    os.environ[batch.VP_HIGHD_RAW_ROOT_ENV] = str(
        Path("/data_linux/Lab/highD-cr-scenarios/highd")
    )
    os.environ[batch.VP_HIGHD_ALLOW_PARTIAL_ENV] = "1"
    os.environ.pop("CRREPAIR_VP_BRIDGE_EXACT_PROJECTION", None)
    case = {
        "scenario_id": args.scenario_id,
        "scenario_path": "",
        "ego_id": args.ego_id,
        "rule": "R_G1",
    }
    return batch.build_config("rg1", case, "vp", 1, 1)


def main():
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    config = make_config(args)
    ego_vehicle = retrieve_ego_vehicle(config)
    original_ego = all_obstacle_states(ego_vehicle)

    original_get_config = batch.patch_rtamt_bound_alignment_for_batch(config)
    try:
        rule_monitor = STLRuleMonitor(config)
    finally:
        if original_get_config is not None:
            monitor_wrapper.get_traffic_rule_config = original_get_config

    repairer = VPTrajectoryRepairer(rule_monitor, ego_vehicle, config)
    batch.disable_visualization(repairer)
    candidates = capture_bridge_candidates(repairer)
    if not candidates:
        raise RuntimeError("No dynamically feasible bridge candidate was produced")

    candidate = next(
        (
            item
            for item in candidates
            if item.get("violating_id") == args.secondary_id
        ),
        candidates[0],
    )
    candidate_states = {
        int(state.time_step): state
        for state in candidate["trajectory"].state_list
    }
    candidate_trace, candidate_other_ids = evaluate_rule_trace(
        repairer, candidate["trajectory"].state_list
    )
    original_trace, _ = evaluate_rule_trace(
        repairer, list(original_ego.values())
    )

    scenario = config.scenario
    highlighted_ids = (args.target_id, args.secondary_id)
    obstacle_states = {}
    dimensions = {args.ego_id: obstacle_dimensions(ego_vehicle)}
    for obstacle_id in highlighted_ids:
        obstacle = scenario.obstacle_by_id(obstacle_id)
        if obstacle is None:
            raise RuntimeError(f"Scenario has no vehicle {obstacle_id}")
        obstacle_states[obstacle_id] = all_obstacle_states(obstacle)
        dimensions[obstacle_id] = obstacle_dimensions(obstacle)

    times = sorted(set(original_ego) & set(candidate_states))
    if not times:
        raise RuntimeError("Original and candidate trajectories do not overlap")
    dt = float(config.scenario.dt)
    time_seconds = np.asarray(times, dtype=float) * dt

    def values_at(states, attribute):
        return np.asarray(
            [float(getattr(states[time], attribute, np.nan)) for time in times]
        )

    original_speed = values_at(original_ego, "velocity")
    candidate_speed = values_at(candidate_states, "velocity")
    robustness_times = (
        np.arange(len(candidate_trace), dtype=float)
        + float(rule_monitor.start_time_step)
    ) * dt

    all_positions = []
    for states in (original_ego, candidate_states, *obstacle_states.values()):
        all_positions.extend(
            np.asarray(state.position, dtype=float)
            for time, state in states.items()
            if time in times
        )
    all_positions = np.asarray(all_positions)
    x_min, y_min = np.min(all_positions, axis=0) - np.array([12.0, 8.0])
    x_max, y_max = np.max(all_positions, axis=0) + np.array([12.0, 8.0])

    fig = plt.figure(figsize=(14, 8.5), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=(2.1, 1.0))
    ax_scene = fig.add_subplot(grid[0, :])
    ax_speed = fig.add_subplot(grid[1, 0])
    ax_rule = fig.add_subplot(grid[1, 1])

    for lanelet in scenario.lanelet_network.lanelets:
        for vertices, style, width in (
            (lanelet.left_vertices, "-", 0.7),
            (lanelet.right_vertices, "-", 0.7),
            (lanelet.center_vertices, "--", 0.45),
        ):
            vertices = np.asarray(vertices)
            if (
                np.max(vertices[:, 0]) < x_min
                or np.min(vertices[:, 0]) > x_max
                or np.max(vertices[:, 1]) < y_min
                or np.min(vertices[:, 1]) > y_max
            ):
                continue
            ax_scene.plot(
                vertices[:, 0], vertices[:, 1], style, color="0.72", linewidth=width
            )

    original_path = np.asarray([original_ego[t].position for t in times])
    candidate_path = np.asarray([candidate_states[t].position for t in times])
    ax_scene.plot(
        original_path[:, 0], original_path[:, 1], color="tab:blue",
        linestyle="--", linewidth=1.4, alpha=0.75, label="original ego path"
    )
    ax_scene.plot(
        candidate_path[:, 0], candidate_path[:, 1], color="tab:orange",
        linewidth=2.0, alpha=0.9, label="bridge candidate path"
    )

    original_patch = Polygon(
        np.zeros((4, 2)), closed=True, facecolor="none", edgecolor="tab:blue",
        linestyle="--", linewidth=1.8, label="original ego"
    )
    candidate_patch = Polygon(
        np.zeros((4, 2)), closed=True, facecolor="tab:orange",
        edgecolor="black", alpha=0.85, label="candidate ego"
    )
    target_patch = Polygon(
        np.zeros((4, 2)), closed=True, facecolor="tab:red",
        edgecolor="black", alpha=0.8, label=f"SAT target {args.target_id}"
    )
    secondary_patch = Polygon(
        np.zeros((4, 2)), closed=True, facecolor="tab:purple",
        edgecolor="black", alpha=0.8,
        label=f"global-monitor vehicle {args.secondary_id}"
    )
    for patch in (original_patch, candidate_patch, target_patch, secondary_patch):
        ax_scene.add_patch(patch)

    ax_scene.set_xlim(x_min, x_max)
    ax_scene.set_ylim(y_min, y_max)
    ax_scene.set_aspect("equal", adjustable="box")
    ax_scene.set_xlabel("global x [m]")
    ax_scene.set_ylabel("global y [m]")
    ax_scene.grid(alpha=0.15)
    ax_scene.legend(loc="upper left", ncol=2, fontsize=8)

    ax_speed.plot(time_seconds, original_speed, "--", color="tab:blue", label="original")
    ax_speed.plot(time_seconds, candidate_speed, color="tab:orange", label="candidate")
    speed_cursor = ax_speed.axvline(time_seconds[0], color="black", linewidth=1.0)
    ax_speed.set(title="Ego speed", xlabel="time [s]", ylabel="v [m/s]")
    ax_speed.grid(alpha=0.25)
    ax_speed.legend(fontsize=8)

    original_rule_times = (
        np.arange(len(original_trace), dtype=float)
        + float(rule_monitor.start_time_step)
    ) * dt
    ax_rule.axhline(0.0, color="black", linewidth=1.0)
    ax_rule.plot(
        original_rule_times, original_trace, "--", color="tab:blue",
        alpha=0.8, label="original R_G1 robustness"
    )
    ax_rule.plot(
        robustness_times, candidate_trace, color="tab:orange",
        linewidth=2.0, label="candidate R_G1 robustness"
    )
    ax_rule.fill_between(
        robustness_times, candidate_trace, 0.0,
        where=candidate_trace < 0.0, color="tab:red", alpha=0.18
    )
    rule_cursor = ax_rule.axvline(time_seconds[0], color="black", linewidth=1.0)
    rule_marker, = ax_rule.plot([], [], "o", color="tab:red", markersize=5)
    ax_rule.set(
        title="Complete monitor (all vehicles)",
        xlabel="time [s]",
        ylabel="R_G1 robustness",
    )
    ax_rule.grid(alpha=0.25)
    ax_rule.legend(fontsize=8)

    status = fig.text(0.5, 0.985, "", ha="center", va="top", fontsize=11)

    def animate(frame):
        time_step = times[frame]
        seconds = time_step * dt
        update_polygon(
            original_patch, original_ego.get(time_step), dimensions[args.ego_id]
        )
        update_polygon(
            candidate_patch, candidate_states.get(time_step), dimensions[args.ego_id]
        )
        update_polygon(
            target_patch,
            obstacle_states[args.target_id].get(time_step),
            dimensions[args.target_id],
        )
        update_polygon(
            secondary_patch,
            obstacle_states[args.secondary_id].get(time_step),
            dimensions[args.secondary_id],
        )
        speed_cursor.set_xdata([seconds, seconds])
        rule_cursor.set_xdata([seconds, seconds])
        robustness_index = time_step - int(rule_monitor.start_time_step)
        if 0 <= robustness_index < len(candidate_trace):
            robustness = float(candidate_trace[robustness_index])
            active_id = other_id_at(candidate_other_ids, robustness_index)
            rule_marker.set_data([seconds], [robustness])
            compliance = "SAT" if robustness >= 0.0 else "VIOLATION"
            active_text = "none" if active_id is None else str(active_id)
        else:
            robustness = float("nan")
            active_text = "n/a"
            compliance = "n/a"
            rule_marker.set_data([], [])
        status.set_text(
            f"{args.scenario_id} | step {time_step}, t={seconds:.1f}s | "
            f"candidate monitor={compliance}, robustness={robustness:.3f}, "
            f"associated vehicle={active_text}"
        )
        return (
            original_patch,
            candidate_patch,
            target_patch,
            secondary_patch,
            speed_cursor,
            rule_cursor,
            rule_marker,
            status,
        )

    movie = animation.FuncAnimation(
        fig, animate, frames=len(times), interval=1000 / args.fps, blit=False
    )
    movie.save(args.output, writer=animation.PillowWriter(fps=args.fps), dpi=105)
    plt.close(fig)
    print(
        f"wrote {args.output} frames={len(times)} "
        f"candidate_tv={candidate['updated_tv']} "
        f"candidate_violating_id={candidate['violating_id']} "
        f"selected={candidate['selected']}"
    )


if __name__ == "__main__":
    main()
