"""Extend converted highD scenarios with observations from the raw recording.

This module deliberately performs no motion extrapolation.  It reconstructs
the converter's source window and uses only samples which are present in the
original highD ``*_tracks.csv`` file.  An optional prefix backfill keeps the
requested horizon when the ego track has too few observations after the
converted window.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd
from commonroad.geometry.shape import Rectangle
from commonroad.prediction.prediction import TrajectoryPrediction
from commonroad.scenario.obstacle import DynamicObstacle, ObstacleType
from commonroad.scenario.state import ExtendedPMState, InitialState
from commonroad.scenario.trajectory import Trajectory


_HIGHD_SCENARIO_RE = re.compile(
    r"DEU_Location[A-Z](?P<direction>Upper|Lower)-"
    r"(?P<recording>\d+)_(?P<window>\d+)_T-1"
)
_OBSTACLE_TYPES = {
    "Car": ObstacleType.CAR,
    "Truck": ObstacleType.TRUCK,
}


class HighDRawExtensionError(RuntimeError):
    """Raised when a requested extension is not supported by raw observations."""


@dataclass(frozen=True)
class HighDExtensionReport:
    recording_id: int
    window_index: int
    raw_frame_start: int
    raw_frame_start_before: int
    raw_frame_end_before: int
    raw_frame_end_after: int
    downsample: int
    appended_steps: int
    actual_ego_appended_steps: int
    actual_ego_prepended_steps: int
    mapped_obstacles: int
    added_obstacles: int
    ego_track_id: int
    ego_final_time_step_before: int
    ego_final_time_step_after: int


def _extension_frame_window(
    frame_start: int,
    frame_end_before: int,
    downsample: int,
    append_steps: int,
    ego_initial_frame: int,
    ego_final_frame: int,
    backfill_prefix: bool,
    require_full: bool = True,
):
    """Choose an aligned raw window, preferring future over past samples.

    ``append_steps`` denotes the number of samples to add to the converter's
    original horizon.  With prefix backfill disabled, all of them must come
    after the original window.  With it enabled, unavailable future samples
    are replaced by equally spaced observations before the original window.
    """
    frame_start = int(frame_start)
    frame_end_before = int(frame_end_before)
    downsample = int(downsample)
    append_steps = int(append_steps)
    ego_initial_frame = int(ego_initial_frame)
    ego_final_frame = int(ego_final_frame)
    if downsample <= 0:
        raise ValueError("downsample must be positive")
    if append_steps < 0:
        raise ValueError("append_steps must be non-negative")

    future_available = max(
        0, (ego_final_frame - frame_end_before) // downsample
    )
    appended = min(append_steps, future_available)
    prepended = append_steps - appended if backfill_prefix else 0
    past_available = max(0, (frame_start - ego_initial_frame) // downsample)
    if prepended > past_available:
        if require_full:
            total_available = (
                frame_end_before
                - frame_start
                + (future_available + past_available) * downsample
            ) // downsample
            raise HighDRawExtensionError(
                "ego raw track cannot supply the requested full horizon: "
                f"needs {append_steps} extra steps, has {future_available} "
                f"after and {past_available} before the converted window "
                f"({total_available + 1} states total)"
            )
        prepended = past_available

    return (
        frame_start - prepended * downsample,
        frame_end_before + appended * downsample,
        prepended,
        appended,
    )


def highd_window_start(window_index: int, original_window_frames: int = 100) -> int:
    """Return the converter's inclusive raw start frame for one window."""
    index_zero = int(window_index) - 1
    return index_zero * int(original_window_frames) + int(window_index)


def _scenario_id_text(scenario) -> str:
    scenario_id = getattr(scenario, "scenario_id", "")
    benchmark_id = getattr(scenario_id, "benchmark_id", None)
    return str(benchmark_id if benchmark_id is not None else scenario_id)


def _parse_scenario(scenario):
    scenario_id = _scenario_id_text(scenario)
    match = _HIGHD_SCENARIO_RE.fullmatch(scenario_id)
    if match is None:
        raise HighDRawExtensionError(
            f"not a supported highD scenario id: {scenario_id!r}"
        )
    if match.group("direction") != "Lower":
        raise HighDRawExtensionError(
            "raw extension currently supports the RG Lower scenarios only"
        )
    return int(match.group("recording")), int(match.group("window"))


def _center_position(row, length: float, width: float) -> np.ndarray:
    # highD x/y locate the upper-left corner of the axis-aligned bounding box;
    # the converted CommonRoad states use its center and a flipped y axis.
    return np.asarray(
        [float(row.x) + length / 2.0, -(float(row.y) + width / 2.0)],
        dtype=float,
    )


def _speed(row) -> float:
    return float(np.hypot(float(row.xVelocity), float(row.yVelocity)))


def _orientation(row) -> float:
    return float(np.arctan2(-float(row.yVelocity), float(row.xVelocity)))


def _acceleration(row) -> float:
    return float(np.hypot(float(row.xAcceleration), float(row.yAcceleration)))


def _sample_track(
    track_rows: pd.DataFrame,
    frame_start: int,
    frame_end: int,
    downsample: int,
):
    window = track_rows[
        (track_rows.frame >= frame_start) & (track_rows.frame <= frame_end)
    ].sort_values("frame")
    if window.empty:
        return []
    first_frame = int(window.iloc[0].frame)
    initial_time_step = int(math.ceil((first_frame - frame_start) / downsample))
    return [
        (initial_time_step + offset, row)
        for offset, (_, row) in enumerate(window.iloc[::downsample].iterrows())
    ]


@lru_cache(maxsize=4)
def _load_raw_recording(raw_root: str, recording_id: int):
    """Load one recording; the small LRU avoids repeated cohort CSV reads."""
    root = Path(raw_root)
    recording = pd.read_csv(
        root / "data" / f"{recording_id:02d}_recordingMeta.csv"
    )
    tracks = pd.read_csv(root / "data" / f"{recording_id:02d}_tracks.csv")
    metadata = pd.read_csv(
        root / "data" / f"{recording_id:02d}_tracksMeta.csv"
    ).set_index("id", drop=False)
    return recording, tracks, metadata


def _all_obstacle_states(obstacle) -> list:
    prediction = getattr(obstacle, "prediction", None)
    trajectory = getattr(prediction, "trajectory", None)
    predicted = [] if trajectory is None else list(trajectory.state_list)
    return [obstacle.initial_state, *predicted]


def _prefix_match_error(obstacle, samples, length: float, width: float) -> float:
    expected = {int(time_step): row for time_step, row in samples}
    states = _all_obstacle_states(obstacle)
    compared = 0
    worst = 0.0
    for state in states[: min(4, len(states))]:
        row = expected.get(int(state.time_step))
        if row is None:
            return math.inf
        position_error = float(
            np.linalg.norm(
                np.asarray(state.position, dtype=float)
                - _center_position(row, length, width)
            )
        )
        velocity_error = abs(float(state.velocity) - _speed(row))
        worst = max(worst, position_error, velocity_error)
        compared += 1
    return worst if compared else math.inf


def _match_existing_obstacles(
    scenario,
    tracks: pd.DataFrame,
    metadata: pd.DataFrame,
    frame_start: int,
    frame_end_before: int,
    downsample: int,
) -> Dict[int, int]:
    lower_metadata = metadata[metadata.drivingDirection == 2]
    candidates = {
        int(track_id): _sample_track(
            rows, frame_start, frame_end_before, downsample
        )
        for track_id, rows in tracks.groupby("id", sort=False)
        if int(track_id) in lower_metadata.index
    }
    mapping: Dict[int, int] = {}
    used_tracks = set()
    for obstacle in scenario.dynamic_obstacles:
        length = float(obstacle.obstacle_shape.length)
        width = float(obstacle.obstacle_shape.width)
        possible = []
        for track_id, samples in candidates.items():
            if track_id in used_tracks or not samples:
                continue
            meta = metadata.loc[track_id]
            if abs(float(meta.width) - length) > 1.0e-6:
                continue
            if abs(float(meta.height) - width) > 1.0e-6:
                continue
            error = _prefix_match_error(obstacle, samples, length, width)
            possible.append((error, track_id))
        if not possible:
            raise HighDRawExtensionError(
                f"cannot map CommonRoad obstacle {obstacle.obstacle_id} to highD"
            )
        error, track_id = min(possible)
        if error > 5.0e-3:
            raise HighDRawExtensionError(
                f"raw mapping mismatch for obstacle {obstacle.obstacle_id}: "
                f"best track {track_id}, error {error:.6g}"
            )
        mapping[int(obstacle.obstacle_id)] = int(track_id)
        used_tracks.add(int(track_id))
    return mapping


def _predicted_state(row, time_step: int, length: float, width: float):
    return ExtendedPMState(
        time_step=int(time_step),
        position=_center_position(row, length, width),
        velocity=_speed(row),
        orientation=_orientation(row),
        acceleration=_acceleration(row),
    )


def _initial_state(row, time_step: int, length: float, width: float):
    return InitialState(
        time_step=int(time_step),
        position=_center_position(row, length, width),
        velocity=_speed(row),
        orientation=_orientation(row),
        acceleration=_acceleration(row),
        yaw_rate=0.0,
        slip_angle=0.0,
    )


def _replace_prediction(obstacle, samples, length: float, width: float) -> None:
    initial_time_step, _ = samples[0]
    obstacle.initial_state = _initial_state(
        samples[0][1], initial_time_step, length, width
    )
    states = [
        _predicted_state(row, time_step, length, width)
        for time_step, row in samples[1:]
    ]
    trajectory = Trajectory(int(initial_time_step) + 1, states)
    obstacle.prediction = TrajectoryPrediction(
        trajectory,
        obstacle.obstacle_shape,
    )


def _new_obstacle(scenario, track_id: int, samples, meta):
    length = float(meta.width)
    width = float(meta.height)
    shape = Rectangle(length=length, width=width)
    initial_time_step, initial_row = samples[0]
    initial_state = _initial_state(
        initial_row, initial_time_step, length, width
    )
    predicted_states = [
        _predicted_state(row, time_step, length, width)
        for time_step, row in samples[1:]
    ]
    prediction = TrajectoryPrediction(
        Trajectory(int(initial_time_step) + 1, predicted_states),
        shape,
    )
    obstacle_type = _OBSTACLE_TYPES.get(str(meta["class"]), ObstacleType.UNKNOWN)
    return DynamicObstacle(
        scenario.generate_object_id(),
        obstacle_type,
        shape,
        initial_state,
        prediction,
    )


def extend_highd_scenario_from_raw(
    scenario,
    raw_root: Path | str,
    append_steps: int,
    ego_id: int,
    require_full_ego: bool = True,
    backfill_prefix: bool = False,
    target_final_time_step: Optional[int] = None,
    raw_window_start_step: int = 0,
) -> HighDExtensionReport:
    """Append exact highD samples to a converted RG scenario in place.

    Other vehicles are retained for as long as their raw tracks exist, and
    vehicles entering in the extended window are added from their observations.
    When ``backfill_prefix`` is enabled, unavailable future ego samples are
    replaced by real observations before the converted window.  Setting
    ``target_final_time_step`` makes short converted ego trajectories request
    enough total extra samples to end at that common time index.
    ``raw_window_start_step`` shifts the complete output window forward in the
    source recording while resetting its CommonRoad time index to zero.
    """
    append_steps = int(append_steps)
    if append_steps <= 0:
        raise ValueError("append_steps must be positive")
    raw_window_start_step = int(raw_window_start_step)
    if raw_window_start_step < 0:
        raise ValueError("raw_window_start_step must be non-negative")
    if raw_window_start_step and target_final_time_step is None:
        raise ValueError(
            "raw_window_start_step requires target_final_time_step"
        )
    recording_id, window_index = _parse_scenario(scenario)
    raw_root = Path(raw_root)
    recording, tracks, metadata = _load_raw_recording(
        str(raw_root.resolve()), recording_id
    )
    frame_rate = int(recording.iloc[0].frameRate)
    downsample = int(round(float(scenario.dt) * frame_rate))
    if downsample <= 0 or not math.isclose(
        downsample / frame_rate, float(scenario.dt), abs_tol=1.0e-9
    ):
        raise HighDRawExtensionError(
            f"scenario dt {scenario.dt} is not an integer highD downsample"
        )

    original_window_frames = 20 * downsample
    frame_start = highd_window_start(window_index, original_window_frames)
    frame_end_before = frame_start + original_window_frames
    frame_end_after = frame_end_before + append_steps * downsample
    mapping = _match_existing_obstacles(
        scenario,
        tracks,
        metadata,
        frame_start,
        frame_end_before,
        downsample,
    )
    if int(ego_id) not in mapping:
        raise HighDRawExtensionError(f"ego obstacle {ego_id} is not in scenario")

    ego = scenario.obstacle_by_id(int(ego_id))
    ego_initial_before = int(ego.initial_state.time_step)
    ego_final_before = int(_all_obstacle_states(ego)[-1].time_step)
    if backfill_prefix and ego_initial_before != 0:
        raise HighDRawExtensionError(
            "prefix backfill currently requires ego initial time step 0"
        )
    requested_extra_steps = append_steps
    crop_to_target = False
    if target_final_time_step is not None:
        requested_extra_steps = int(target_final_time_step) - ego_final_before
        if requested_extra_steps < 0:
            crop_to_target = True
            requested_extra_steps = 0
    grouped_tracks = {
        int(track_id): rows
        for track_id, rows in tracks.groupby("id", sort=False)
    }
    ego_track_id = mapping[int(ego_id)]
    ego_meta = metadata.loc[ego_track_id]
    if raw_window_start_step:
        raw_frame_start = frame_start + raw_window_start_step * downsample
        frame_end_after = (
            raw_frame_start + int(target_final_time_step) * downsample
        )
        prepended_steps = 0
        appended_steps_actual = max(
            0, (frame_end_after - frame_end_before) // downsample
        )
        requested_extra_steps = appended_steps_actual
    elif crop_to_target:
        raw_frame_start = frame_start
        frame_end_after = (
            frame_start + int(target_final_time_step) * downsample
        )
        prepended_steps = 0
        appended_steps_actual = 0
    else:
        ego_frame_end_before = frame_start + ego_final_before * downsample
        (
            raw_frame_start,
            frame_end_after,
            prepended_steps,
            appended_steps_actual,
        ) = _extension_frame_window(
            frame_start,
            ego_frame_end_before,
            downsample,
            requested_extra_steps,
            int(ego_meta.initialFrame),
            int(ego_meta.finalFrame),
            bool(backfill_prefix),
            require_full=bool(require_full_ego),
        )

    samples_by_track = {}
    for obstacle_id, track_id in mapping.items():
        samples = _sample_track(
            grouped_tracks[track_id],
            raw_frame_start,
            frame_end_after,
            downsample,
        )
        samples_by_track[track_id] = samples
        obstacle = scenario.obstacle_by_id(obstacle_id)
        if len(samples) < 2:
            if int(obstacle_id) == int(ego_id):
                raise HighDRawExtensionError(
                    f"ego raw track {track_id} has only {len(samples)} "
                    "sample(s) in the shifted window"
                )
            scenario.remove_obstacle(obstacle)
            continue
        _replace_prediction(
            obstacle,
            samples,
            float(obstacle.obstacle_shape.length),
            float(obstacle.obstacle_shape.width),
        )

    ego_samples = samples_by_track[ego_track_id]
    ego_final_after = int(ego_samples[-1][0])
    expected_final_after = (
        int(target_final_time_step)
        if target_final_time_step is not None
        else ego_final_before + requested_extra_steps
    )
    if require_full_ego and ego_final_after < expected_final_after:
        raise HighDRawExtensionError(
            f"ego raw track {ego_track_id} supplies only "
            f"{appended_steps_actual} future and {prepended_steps} prefix "
            f"steps of {requested_extra_steps} requested extra steps"
        )

    existing_track_ids = set(mapping.values())
    added = 0
    lower_metadata = metadata[metadata.drivingDirection == 2]
    for track_id, rows in grouped_tracks.items():
        if track_id in existing_track_ids or track_id not in lower_metadata.index:
            continue
        meta = lower_metadata.loc[track_id]
        if frame_end_after - int(meta.initialFrame) < 2 * downsample:
            continue
        if int(meta.finalFrame) - raw_frame_start < 2 * downsample:
            continue
        samples = _sample_track(
            rows, raw_frame_start, frame_end_after, downsample
        )
        if len(samples) < 2:
            continue
        scenario.add_objects(_new_obstacle(scenario, track_id, samples, meta))
        added += 1

    # Replacing TrajectoryPrediction objects clears the lanelet assignments
    # created by the CommonRoad loader.  The monitor requires those mappings
    # and uses empty shape assignments to reject off-road tracks.
    scenario.assign_obstacles_to_lanelets()

    return HighDExtensionReport(
        recording_id=recording_id,
        window_index=window_index,
        raw_frame_start=raw_frame_start,
        raw_frame_start_before=frame_start,
        raw_frame_end_before=frame_end_before,
        raw_frame_end_after=frame_end_after,
        downsample=downsample,
        appended_steps=requested_extra_steps,
        actual_ego_appended_steps=appended_steps_actual,
        actual_ego_prepended_steps=prepended_steps,
        mapped_obstacles=len(mapping),
        added_obstacles=added,
        ego_track_id=ego_track_id,
        ego_final_time_step_before=ego_final_before,
        ego_final_time_step_after=ego_final_after,
    )
