#!/usr/bin/env python3
"""Judge the unchecked end of IN traces with the recorded continuation.

RTAMT pastifies future operators: the monitor output at step ``k`` is the rule
verdict at ``k - H`` (``H``: future horizon of the rule), so the verdicts of the
last ``H`` steps are never produced.  This script extends an inD scenario by
``H`` steps from the raw recording (all existing obstacles, plus vehicles and
bicycles that appear in the extension window), re-evaluates the monitor output
stream, and reports the newly produced tail verdicts for

* the nominal (recorded) ego trajectory, and
* the rejoin-at-T repair, continued with the recorded ego states after T.

The extension is only valid for a rejoined trajectory: after T it equals the
recording, so its continuation is known.
"""

import argparse
import contextlib
import copy
import csv
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
for path in (REPO_ROOT, REPO_ROOT / "examples"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

RESULT_PREFIX = "__TAIL_RESULT__="
RAW_ROOT = Path("/data_linux/Lab/highD-cr-scenarios/13_inD/inD-dataset-v1.1/data")
RULES_YAML = Path("/data_linux/Lab/commonroad-stl-monitor/crmonitor/traffic_rules_rtamt.yaml")
OBSTACLE_ID_OFFSET = 10000
ADDED_CLASSES = {"car": "car", "truck_bus": "truck", "bicycle": "bicycle"}
FUTURE_OPERATOR = re.compile(r"(?:eventually|always)\s*\[\s*([0-9.]+)\s*,\s*([0-9.]+)\s*s?\s*\]")


def future_horizon_steps(rule, dt):
    """Largest future-operator bound of ``rule`` in steps (bounds rounded up)."""
    text = RULES_YAML.read_text()
    match = re.search(rf"^\s*{rule}:\s*\"(.*?)\"", text, re.S | re.M)
    if match is None:
        raise ValueError(f"rule {rule} not found")
    bounds = [float(high) for _, high in FUTURE_OPERATOR.findall(match.group(1))]
    return max((math.ceil(b / dt - 1e-9) for b in bounds), default=0)


def locate_recording(scenario, ego):
    """Recording and raw frame of time step 0, matched by the ego's raw track."""
    track_id = ego.obstacle_id - OBSTACLE_ID_OFFSET
    state = ego.initial_state
    for meta_path in sorted(RAW_ROOT.glob("*_tracksMeta.csv")):
        recording = int(meta_path.name[:2])
        meta = pd.read_csv(meta_path)
        if track_id not in set(meta.trackId):
            continue
        tracks = pd.read_csv(RAW_ROOT / f"{recording:02d}_tracks.csv")
        rows = tracks[tracks.trackId == track_id]
        error = np.hypot(rows.xCenter - state.position[0], rows.yCenter - state.position[1])
        if error.min() < 1e-3:
            frame = int(rows.frame[error.idxmin()])
            rate = float(pd.read_csv(RAW_ROOT / f"{recording:02d}_recordingMeta.csv").frameRate[0])
            downsample = int(round(float(scenario.dt) * rate))
            return recording, frame - downsample * int(state.time_step), downsample, tracks, meta
    raise RuntimeError("ego track not found in the raw recordings")


def raw_state(row, time_step):
    from commonroad.scenario.state import ExtendedPMState

    orientation = math.atan2(math.sin(math.radians(row.heading)), math.cos(math.radians(row.heading)))
    return ExtendedPMState(time_step=int(time_step), position=np.array([row.xCenter, row.yCenter]),
                           velocity=float(row.lonVelocity), orientation=orientation,
                           acceleration=float(row.lonAcceleration))


def extend_scenario(scenario, frame0, downsample, tracks, meta, horizon, steps):
    """Append ``steps`` recorded steps after ``horizon`` to the scenario."""
    from commonroad.geometry.shape import Rectangle
    from commonroad.prediction.prediction import TrajectoryPrediction
    from commonroad.scenario.obstacle import DynamicObstacle, ObstacleType
    from commonroad.scenario.state import InitialState
    from commonroad.scenario.trajectory import Trajectory

    frames = {horizon + j: frame0 + downsample * (horizon + j) for j in range(1, steps + 1)}
    by_track = {tid: rows.set_index("frame") for tid, rows in
                tracks[tracks.frame.isin(frames.values())].groupby("trackId")}
    extended, added = 0, 0
    present = {o.obstacle_id for o in scenario.dynamic_obstacles}
    for obstacle in scenario.dynamic_obstacles:
        rows = by_track.get(obstacle.obstacle_id - OBSTACLE_ID_OFFSET)
        states = list(obstacle.prediction.trajectory.state_list)
        if rows is None or not states or int(states[-1].time_step) != horizon:
            continue
        new = [raw_state(rows.loc[f], k) for k, f in frames.items() if f in rows.index]
        if new:
            obstacle.prediction = TrajectoryPrediction(
                Trajectory(int(states[0].time_step), states + new), obstacle.obstacle_shape)
            extended += 1
    classes = meta.set_index("trackId")["class"]
    for track_id, rows in by_track.items():
        obstacle_id = track_id + OBSTACLE_ID_OFFSET
        cls = classes.get(track_id)
        if obstacle_id in present or cls not in ADDED_CLASSES:
            continue
        samples = [(k, rows.loc[f]) for k, f in frames.items() if f in rows.index]
        if len(samples) < 2:
            continue
        first_k, first = samples[0]
        initial = raw_state(first, first_k)
        shape = Rectangle(float(first.length), float(first.width))
        future = [raw_state(row, k) for k, row in samples[1:]]
        scenario.add_objects(DynamicObstacle(
            obstacle_id, ObstacleType(ADDED_CLASSES[cls]), shape,
            InitialState(**{a: getattr(initial, a) for a in ("time_step", "position", "velocity",
                                                             "orientation", "acceleration")}),
            TrajectoryPrediction(Trajectory(first_k + 1, future), shape)))
        added += 1
    return extended, added


def output_stream(repairer, states):
    """Boolean monitor outputs of every rule for the ego trajectory ``states``."""
    monitor = copy.copy(repairer.rule_monitor)
    world = copy.deepcopy(repairer.rule_monitor.world)
    monitor._world = world
    world_ego = world.vehicle_by_id(repairer.ego_vehicle.obstacle_id)
    repairer.update_ego_vehicle(world.road_network, world_ego, states, 0, world.dt)
    streams = []
    for evaluator in monitor._rule_eval:
        evaluator.reset(world.vehicle_by_id(monitor._vehicle_id), world, monitor.start_time_step)
        monitor.switch_to_boolean(evaluator)
        values = []
        while evaluator.current_time < evaluator.ego_vehicle.end_time:
            values.append(float(evaluator.update()))
        streams.append(values)
    return streams


def build_repairer(group, case, limits, extra_steps=0):
    import batch_test_vp_repairer_all_rules_updated as batch
    import crrepairer.smt.monitor_wrapper as monitor_wrapper
    from crrepairer.smt.monitor_wrapper import STLRuleMonitor
    from crrepairer.utils.repair import retrieve_ego_vehicle

    from connectback_demo.rejoin_repairer import RejoinVPTrajectoryRepairer

    spec = batch.RULE_SPECS[group]
    config = batch.build_config(group, case, "vp", spec["vp_planner"], spec["vp_constraint_mode"])
    # The ego trajectory is cut to N_r steps (20 for IN1/IN4); keep the extension.
    config.repair.N_r += int(extra_steps)
    q = config.vehicle.qp_veh_config
    q.a_lon_min, q.a_lon_max, q.j_lon_min, q.j_lon_max = limits
    ego = retrieve_ego_vehicle(config)
    if spec.get("populate_acceleration"):
        batch.populate_acceleration(ego, config.scenario.dt)
    original = batch.patch_rtamt_bound_alignment_for_batch(config)
    try:
        monitor = STLRuleMonitor(config)
    finally:
        if original is not None:
            monitor_wrapper.get_traffic_rule_config = original
    repairer = RejoinVPTrajectoryRepairer(monitor, ego, config)
    batch.disable_visualization(repairer)
    repairer.exact_junction_bounds = True
    repairer.nominal_branch_guidance = False
    config.repair.bridge_mode = True
    return repairer, ego, config


def run_case(payload):
    from commonroad.common.file_reader import CommonRoadFileReader
    from commonroad.common.file_writer import CommonRoadFileWriter, OverwriteExistingFile

    group, case = payload["group"], payload["case"]
    row = {"group": group, "scenario_id": case["scenario_id"], "ego_id": case["ego_id"], "error": ""}
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
        repairer, ego, config = build_repairer(group, case, payload["limits"])
        dt = float(config.scenario.dt)
        nominal = [ego.initial_state] + list(ego.prediction.trajectory.state_list)
        horizon = len(nominal) - 1
        steps = future_horizon_steps(case["rule"], dt)
        row.update(horizon=horizon, future_steps=steps)
        if steps == 0:
            row["error"] = "no future operator"
            return row
        scenario, problems = CommonRoadFileReader(case["scenario_path"]).open()
        file_ego = scenario.obstacle_by_id(case["ego_id"])
        recording, frame0, downsample, tracks, meta = locate_recording(scenario, file_ego)
        extended, added = extend_scenario(scenario, frame0, downsample, tracks, meta, horizon, steps)
        row.update(recording=recording, frame0=frame0, extended_obstacles=extended, added_obstacles=added)
        path = Path(payload["work"]) / f"{case['scenario_id']}_tail.xml"
        CommonRoadFileWriter(scenario, problems, author="", affiliation="", source="",
                             tags=set()).write_to_file(str(path), OverwriteExistingFile.ALWAYS)
        ext_repairer, ext_ego, _ = build_repairer(group, {**case, "scenario_path": str(path)},
                                                  payload["limits"], extra_steps=steps)
        ext_nominal = [ext_ego.initial_state] + list(ext_ego.prediction.trajectory.state_list)
        row["extension_steps"] = len(ext_nominal) - 1 - horizon
        if row["extension_steps"] < steps:
            row["error"] = f"recording ends: {row['extension_steps']} of {steps} steps"
            return row
        before = output_stream(repairer, nominal)
        after = output_stream(ext_repairer, ext_nominal)
        row["prefix_consistent"] = all(a[:len(b)] == b for a, b in zip(after, before))
        row["nominal_last_output_ok"] = all(b[-1] >= 0 for b in before)
        row["nominal_tail_ok"] = all(min(a[len(b):]) >= 0 for a, b in zip(after, before))
        row["nominal_tail_first_violation"] = min(
            (len(b) + int(np.argmax(np.asarray(a[len(b):]) < 0)) - steps
             for a, b in zip(after, before) if min(a[len(b):]) < 0), default="")
        repairer.set_rejoin(horizon, 0)
        trajectory = repairer.repair(check_flag=True)
        row["at_t_ok"] = False
        if trajectory is not None:
            ok, _ = repairer.calc_tv_updated(list(trajectory.state_list), repairer.tc)
            row["at_t_ok"] = bool(math.isinf(ok) and ok > 0)
        if row["at_t_ok"]:
            repaired = list(trajectory.state_list) + ext_nominal[horizon + 1:]
            streams = output_stream(ext_repairer, repaired)
            row["repaired_tail_ok"] = all(min(s[horizon + 1:]) >= 0 for s in streams)
            row["repaired_full_ok"] = all(min(s) >= 0 for s in streams)
    return row


def run_isolated(payload, timeout, work_root):
    cmd = [sys.executable, str(Path(__file__).resolve()), "--case"]
    base = {"group": payload["group"], "scenario_id": payload["case"]["scenario_id"],
            "ego_id": payload["case"]["ego_id"]}
    with tempfile.TemporaryDirectory(prefix="tail_", dir=work_root) as work:
        payload = {**payload, "work": work}
        env = dict(os.environ, CRREPAIR_BATCH_CASE_OUTPUT_ROOT=str(Path(work) / "out"),
                   PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=str(Path(work) / "mpl"))
        try:
            done = subprocess.run(cmd + [json.dumps(payload)], cwd=work, env=env, capture_output=True,
                                  text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {**base, "error": "timeout"}
    for line in reversed(done.stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            return json.loads(line[len(RESULT_PREFIX):])
    return {**base, "error": f"no result: {done.stderr.strip().splitlines()[-2:]}"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case")
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--groups", default="in3,in4,in5")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=26)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--work-root", type=Path, default=Path(tempfile.gettempdir()) / "tail_work")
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
    groups = set(args.groups.split(","))
    with args.candidates.open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle)
                if r["candidate"].strip().lower() == "true" and r["group"] in groups]
    seen, payloads = set(), []
    for r in rows:
        key = (r["group"], r["scenario_id"], r["ego_id"])
        if key in seen:
            continue
        seen.add(key)
        payloads.append({"group": r["group"], "limits": [-8.0, 3.0, -10.0, 10.0],
                         "case": {"scenario_id": r["scenario_id"], "scenario_path": r["scenario_path"],
                                  "ego_id": int(r["ego_id"]), "rule": r["rule"]}})
    if args.limit:
        payloads = payloads[: args.limit]
    args.work_root.mkdir(parents=True, exist_ok=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_isolated, p, args.timeout, args.work_root) for p in payloads]
        for i, future in enumerate(as_completed(futures), 1):
            r = future.result()
            results.append(r)
            print(f"[{i}/{len(payloads)}] {r.get('group')} {r.get('scenario_id')} "
                  f"tail_ok={r.get('nominal_tail_ok')} err={str(r.get('error', ''))[:120]}", flush=True)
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
