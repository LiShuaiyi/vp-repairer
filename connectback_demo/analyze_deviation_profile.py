#!/usr/bin/env python3
"""Deviation of successful rejoin-at-T repairs before T.

Reads ``results/deviation_profile/<cohort>_attempts.csv`` (``--save-profiles``)
and reports, per rule, how early position and velocity stay within a tolerance,
and the deviation per step.  ``c*`` is the earliest exact rejoin of the per-step
scan, available for the original cohort only.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
DIR = RESULTS / "deviation_profile"  # --dir: e.g. results/current/deviation_profile
KEY = ["group", "scenario_id", "ego_id"]
COHORTS = ("original", "prescan", "prescan_rg1")
TOLERANCES = (0.05, 0.1, 0.2, 0.5, 1.0, 2.0)
STEPS = (10, 20, 30, 40, 45, 50, 55, 58)


def load():
    frames = []
    for cohort in COHORTS:
        frame = pd.read_csv(DIR / f"{cohort}_attempts.csv").drop_duplicates(KEY)
        frame = frame[frame.success.astype(str).str.lower() == "true"].assign(cohort=cohort)
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)
    frame["pos"] = frame.position_dev_profile.map(lambda s: np.asarray(json.loads(s)))
    frame["vel"] = frame.velocity_dev_profile.map(lambda s: np.asarray(json.loads(s)))
    return frame


def settle_step(position, velocity, tol):
    """First step index from which both deviations stay within ``tol``."""
    above = np.flatnonzero((position > tol) | (velocity > tol))
    return int(above[-1]) + 1 if len(above) else 0


def main():
    frame = load()
    horizon = max(len(p) for p in frame.pos) - 1
    lengths = pd.Series([len(p) for p in frame.pos])
    print(f"cases {len(frame)}, horizon step {horizon}, profile lengths {lengths.value_counts().sort_index().to_dict()}")
    print("short profiles by group", frame[lengths.values < horizon + 1].group.value_counts().to_dict())
    rows = []
    for group, part in list(frame.groupby("group")) + [("all", frame)]:
        for tol in TOLERANCES:
            settle = np.array([settle_step(p, v, tol) for p, v in zip(part.pos, part.vel)])
            lengths = np.array([len(p) for p in part.pos])
            remaining = (lengths - 1 - settle) * 0.2
            rows.append({"group": group, "n": len(part), "tol": str(tol), "settle_p25": np.percentile(settle, 25),
                         "settle_med": np.median(settle), "settle_p75": np.percentile(settle, 75),
                         "kept_s_med": np.median(remaining),
                         "kept_ge_2s_pct": 100 * np.mean(remaining >= 2), "kept_ge_4s_pct": 100 * np.mean(remaining >= 4),
                         "whole_within_pct": 100 * np.mean(settle == 0)})
    table = pd.DataFrame(rows).round(1)
    pd.set_option("display.width", 220, "display.max_columns", None, "display.max_rows", None)
    print(table.to_string(index=False))
    table.to_csv(DIR / "settling.csv", index=False)

    rows = []
    for group, part in list(frame.groupby("group")) + [("all", frame)]:
        matrix = np.vstack([p[: horizon + 1] for p in part.pos if len(p) > horizon])
        for step in STEPS:
            values = matrix[:, step]
            rows.append({"group": group, "step": step, "pos_med": np.median(values),
                         "pos_p90": np.percentile(values, 90), "within_0.2_pct": 100 * np.mean(values <= 0.2),
                         "within_1_pct": 100 * np.mean(values <= 1.0)})
    table = pd.DataFrame(rows).round(2)
    print(table.to_string(index=False))
    table.to_csv(DIR / "by_step.csv", index=False)

    rows = []
    for group, part in list(frame.groupby("group")) + [("all", frame)]:
        peak_step = [int(np.argmax(p)) for p in part.pos]
        peak = [float(np.max(p)) for p in part.pos]
        final = [float(p[-2]) for p in part.pos]
        final_v = [float(v[-2]) for v in part.vel]
        rows.append({"group": group, "peak_dev_med": np.median(peak), "peak_dev_p90": np.percentile(peak, 90),
                     "peak_step_med": np.median(peak_step), "dev_before_T_med": np.median(final),
                     "vel_dev_before_T_med": np.median(final_v),
                     "peak_le_1m_pct": 100 * np.mean(np.array(peak) <= 1.0),
                     "peak_le_2m_pct": 100 * np.mean(np.array(peak) <= 2.0)})
    table = pd.DataFrame(rows).round(2)
    print(table.to_string(index=False))
    table.to_csv(DIR / "peak.csv", index=False)
    # Peak deviation vs. depth of the nominal violation (|minimum robustness|).
    cases = pd.concat([pd.read_csv(DIR / f"{c}_cases.csv").drop_duplicates(KEY) for c in COHORTS
                       if (DIR / f"{c}_cases.csv").exists()], ignore_index=True)
    merged = frame.assign(peak=[float(np.max(p)) for p in frame.pos]).merge(
        cases[KEY + ["minimum_robustness"]], on=KEY, how="inner")
    for group, part in merged.groupby("group"):
        r = np.corrcoef(part.peak, part.minimum_robustness.abs())[0, 1]
        print(f"corr(peak, |min robustness|) {group}: {r:.2f} (n={len(part)})")
    summarize_snap_back()


def is_true(series):
    return series.astype(str).str.strip().str.lower() == "true"


def summarize_snap_back():
    """Summarize ``verify_snap_back.py``: settling step, direct snap, pinned repair."""
    path = DIR / "snap_back.csv"
    if not path.exists():
        return
    data = pd.read_csv(path)
    data["snap"] = is_true(data.snap_ok)
    data["dyn"] = is_true(data.dyn_ok)
    data["pin"] = is_true(data.pinned_ok)
    data["kept"] = (data.horizon - data.c) * 0.2
    data["usable"] = (data.c >= 2) & (data.c < data.horizon)
    rows = []
    groups = list(data.groupby(["group", "tolerance"])) + [(("all", t), x) for t, x in data.groupby("tolerance")]
    for (group, tol), part in groups:
        usable = part[part.usable]
        passed = usable[usable.snap & usable.dyn]
        tried = usable[usable.pinned_ok.notna()]
        pinned = tried[tried.pin]
        rows.append({
            "group": group, "tol": tol, "n": len(part), "c_zero": int((part.c < 2).sum()),
            "c_at_T": int((part.c >= part.horizon).sum()), "usable": len(usable),
            "monitor_reject": int((~usable.snap).sum()), "dynamics_bad": int((usable.snap & ~usable.dyn).sum()),
            "snap_pass": len(passed), "snap_kept_med": passed.kept.median(),
            "snap_kept_ge_2s": int((passed.kept >= 2).sum()), "snap_kept_ge_4s": int((passed.kept >= 4).sum()),
            "junction_j_med": usable.junction_j.median(), "junction_a_med": usable.junction_a.median(),
            "pinned_tried": len(tried), "pinned_pass": len(pinned), "pinned_kept_med": pinned.kept.median(),
            "pinned_sum_dev_med": pinned.pinned_sum_dev.median(), "at_t_sum_dev_med": pinned.at_t_sum_dev.median(),
            "pinned_peak_a_med": pinned.pinned_peak_a.median(),
        })
    table = pd.DataFrame(rows).round(2)
    table.to_csv(DIR / "snap_summary.csv", index=False)
    print(table[table.group == "all"].to_string(index=False))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=Path, default=DIR)
    DIR = parser.parse_args().dir
    main()
