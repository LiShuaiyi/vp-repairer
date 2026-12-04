#!/usr/bin/env python3
"""Pre-scan raw highD tracks for transient RG2/RG3 violations.

The cohort needs violations that start after the first steps of the 60-step
trace and end at least a few steps before the trace end, with the complete
trace inside the ego's raw track.  This script finds such episodes in the raw
25 Hz tracks with cheap proxies, picks a converted ``DEU_Location?Lower`` window
whose 60-step extended trace contains the episode with margins, and maps the
raw track to the CommonRoad obstacle id.  The output is a case list; the
unchanged monitor screen (``screen_cases.py``) decides which cases qualify.

Proxies (the monitor remains authoritative):

* R_G3: speed above min(recording speed limit, truck limit 22.22 m/s for
  trucks, braking limit 43 m/s, field-of-view limit 50 m/s).
* R_G2: signed longitudinal acceleration below -2 m/s^2 while no preceding
  vehicle explains it (no preceding vehicle or time headway above 1.5 s).
* R_G1: gap to the preceding vehicle (same for the last 3 s, i.e. outside the
  cut-in exception) below the monitor's safe distance.
"""

import argparse
import contextlib
import csv
import io
import math
from pathlib import Path

import numpy as np
import pandas as pd

RAW_ROOT = Path("/data_linux/Lab/highD-cr-scenarios/highd/data")
SCENARIO_ROOT = Path("/data_linux/Lab/highD-cr-scenarios/highD-repair")
REPO_ROOT = Path(__file__).resolve().parents[1]
DOWNSAMPLE = 5          # 25 Hz -> 0.2 s
TRACE_STEPS = 60        # target_final_step 59
WINDOW_FRAMES = 100     # converter window (20 steps)
TRUCK_LIMIT, BRAKE_LIMIT, FOV_LIMIT = 22.22, 43.0, 50.0
A_ABRUPT = -2.0
A_MIN_EGO, A_MIN_LEAD, T_REACT = 10.0, 10.5, 0.4   # crmonitor config.yaml
CUT_IN_FRAMES = 75                                 # 3 s at 25 Hz


def window_start(window_index):
    return (int(window_index) - 1) * WINDOW_FRAMES + int(window_index)


def episodes(mask, frames, merge_gap=10, min_len=3):
    """Contiguous violating frame intervals (frames), small gaps merged."""
    out = []
    idx = np.flatnonzero(mask)
    if not len(idx):
        return out
    start = prev = idx[0]
    for i in idx[1:]:
        if i - prev > merge_gap:
            out.append((frames[start], frames[prev]))
            start = i
        prev = i
    out.append((frames[start], frames[prev]))
    return [(a, b) for a, b in out if b - a >= min_len]


def trace_start_for(window, first_frame, final_frame):
    """Raw start frame of the 60-step extended trace for this window.

    Mirrors ``extend_highd_scenario_from_raw`` with target_final_step=59 and
    backfill: future samples are preferred, missing ones are prepended.
    """
    start = window_start(window)
    if first_frame > start:
        return None  # ego must be present at the window start
    needed_end = start + (TRACE_STEPS - 1) * DOWNSAMPLE
    if final_frame >= needed_end:
        return start
    missing = math.ceil((needed_end - final_frame) / DOWNSAMPLE)
    new_start = start - missing * DOWNSAMPLE
    return new_start if new_start >= first_frame else None


def map_obstacle_id(scenario_path, track_rows, meta, start_frame):
    """CommonRoad obstacle id of the raw track in a converted window."""
    from commonroad.common.file_reader import CommonRoadFileReader

    with contextlib.redirect_stdout(io.StringIO()):
        scenario, _ = CommonRoadFileReader(str(scenario_path)).open()
    length, width = float(meta.width), float(meta.height)
    best = (np.inf, None)
    for obstacle in scenario.dynamic_obstacles:
        shape = obstacle.obstacle_shape
        if abs(shape.length - length) > 1e-6 or abs(shape.width - width) > 1e-6:
            continue
        state = obstacle.initial_state
        frame = start_frame + int(state.time_step) * DOWNSAMPLE
        row = track_rows[track_rows.frame == frame]
        if row.empty:
            continue
        row = row.iloc[0]
        center = np.array([row.x + length / 2.0, -(row.y + width / 2.0)])
        error = float(np.linalg.norm(center - np.asarray(state.position)))
        if error < best[0]:
            best = (error, int(obstacle.obstacle_id))
    return best[1] if best[0] < 0.05 else None


def safe_distance_violation(rows, lead_lookup):
    """R_G1 proxy: gap to a stable preceding vehicle below the safe distance.

    Same formula as ``PredSafeDistPrec`` with the monitor's parameters.  The
    preceding vehicle must have been the same for 3 s (outside the cut-in
    exception window); highD's precedingId implies the same lane.
    """
    preceding = rows.precedingId.to_numpy()
    n = len(rows)
    stable = np.zeros(n, dtype=bool)
    run = 0
    for i in range(n):
        run = run + 1 if i and preceding[i] != 0 and preceding[i] == preceding[i - 1] else (1 if preceding[i] else 0)
        stable[i] = run >= CUT_IN_FRAMES
    keys = list(zip(preceding, rows.frame.to_numpy()))
    lead = lead_lookup.reindex(keys)
    gap = lead.x.to_numpy() - (rows.x.to_numpy() + rows.width.to_numpy())
    v_ego = rows.xVelocity.to_numpy()
    v_lead = lead.xVelocity.to_numpy()
    d_safe = (v_lead ** 2 / (-2 * A_MIN_LEAD) - v_ego ** 2 / (-2 * A_MIN_EGO) + v_ego * T_REACT)
    with np.errstate(invalid="ignore"):
        raw = np.isfinite(gap) & (gap < d_safe)
    # ``raw`` ignores the stability requirement; it is used to keep the trace
    # start compliant, because the monitor has no history before the start.
    return stable & raw, raw


def scan_recording(rec, location_letter, groups, existing, args):
    tracks = pd.read_csv(RAW_ROOT / f"{rec:02d}_tracks.csv")
    metas = pd.read_csv(RAW_ROOT / f"{rec:02d}_tracksMeta.csv").set_index("id", drop=False)
    rec_meta = pd.read_csv(RAW_ROOT / f"{rec:02d}_recordingMeta.csv").iloc[0]
    lane_limit = float(rec_meta.speedLimit) if float(rec_meta.speedLimit) > 0 else None
    windows = sorted(
        int(p.stem.split("_")[2])
        for p in SCENARIO_ROOT.glob(f"DEU_Location{location_letter}Lower-{rec}_*_T-1.xml")
    )
    lead_lookup = tracks.set_index(["id", "frame"])[["x", "width", "xVelocity"]] if "rg1" in groups else None
    cases = []
    lower = metas[metas.drivingDirection == 2]
    for track_id, rows in tracks[tracks.id.isin(lower.index)].groupby("id", sort=False):
        meta = metas.loc[track_id]
        rows = rows.sort_values("frame")
        frames = rows.frame.to_numpy()
        speed = np.hypot(rows.xVelocity.to_numpy(), rows.yVelocity.to_numpy())
        found = []
        if {"rg3", "rg1_rg3"} & groups:
            limits = [BRAKE_LIMIT, FOV_LIMIT]
            if lane_limit:
                limits.append(lane_limit)
            if str(meta["class"]) == "Truck":
                limits.append(TRUCK_LIMIT)
            for ep in episodes(speed > min(limits), frames):
                found += [(g, ep) for g in ("rg3", "rg1_rg3") if g in groups]
        raw_rg1 = None
        if "rg1" in groups:
            stable_rg1, raw_rg1 = safe_distance_violation(rows, lead_lookup)
            for ep in episodes(stable_rg1, frames):
                found.append(("rg1", ep))
        if "rg2" in groups:
            accel = rows.xAcceleration.to_numpy()  # direction 2 drives towards +x
            no_reason = (rows.precedingId.to_numpy() == 0) | (rows.thw.to_numpy() > 1.5)
            for ep in episodes((accel < A_ABRUPT) & no_reason, frames, merge_gap=5, min_len=2):
                found.append(("rg2", ep))
        for group, (ep_start, ep_end) in found:
            for w in windows:
                start = trace_start_for(w, int(meta.initialFrame), int(meta.finalFrame))
                if start is None:
                    continue
                first_step = (ep_start - start) / DOWNSAMPLE
                last_step = (ep_end - start) / DOWNSAMPLE
                if first_step < args.min_pre_steps or last_step > TRACE_STEPS - 1 - args.min_post_steps:
                    continue
                if group == "rg1":
                    head = (frames >= start) & (frames <= start + args.min_pre_steps * DOWNSAMPLE)
                    if raw_rg1[head].any():
                        continue  # already too close at the trace start
                scenario_id = f"DEU_Location{location_letter}Lower-{rec}_{w}_T-1"
                ego = map_obstacle_id(SCENARIO_ROOT / f"{scenario_id}.xml", rows, meta, window_start(w))
                if ego is None or (group, scenario_id, ego) in existing:
                    continue
                rule = {"rg1": "R_G1", "rg2": "R_G2", "rg3": "R_G3", "rg1_rg3": "R_G1_R_G3"}[group]
                cases.append({
                    "group": group, "scenario_id": scenario_id, "scenario_path": "",
                    "ego_id": ego, "rule": rule, "recording": rec, "track_id": int(track_id),
                    "vehicle_class": str(meta["class"]), "episode_frames": f"{ep_start}:{ep_end}",
                    "expected_steps": f"{first_step:.0f}:{last_step:.0f}", "window": w,
                    "trace_start_frame": start,
                })
                break  # one case per episode
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", default="11,12")
    parser.add_argument("--location", default="A")
    parser.add_argument("--groups", default="rg2,rg3,rg1_rg3")
    parser.add_argument("--min-pre-steps", type=int, default=2)
    parser.add_argument("--min-post-steps", type=int, default=5)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "connectback_demo/results/highd_prescan_cases.csv")
    args = parser.parse_args()
    groups = set(args.groups.split(","))
    existing = set()
    for name, group in (("highd_rg1", "rg1"), ("highd_rg2", "rg2"), ("highd_rg3", "rg3"), ("highd_rg1_rg3", "rg1_rg3")):
        with (REPO_ROOT / "evaluation/config" / f"{name}.csv").open(newline="") as handle:
            existing |= {(group, r["scenario_id"], int(r["ego_id"])) for r in csv.DictReader(handle)}
    cases = []
    for rec in [int(x) for x in args.recordings.split(",") if x]:
        found = scan_recording(rec, args.location, groups, existing, args)
        print(f"recording {rec}: {len(found)} cases "
              f"({ {g: sum(c['group'] == g for c in found) for g in sorted(groups)} })", flush=True)
        cases += found
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cases[0]) if cases else ["group"])
        writer.writeheader()
        writer.writerows(cases)
    print(f"wrote {len(cases)} cases to {args.output}")


if __name__ == "__main__":
    main()
