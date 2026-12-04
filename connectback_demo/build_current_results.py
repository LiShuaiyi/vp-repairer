#!/usr/bin/env python3
"""Result files of the current configuration -> ``results/current/``.

Current configuration: element-wise tv for RG rules (``tv_patch``), filter with
the C++ polytope, original DomainDPLL (on these data its results equal the
fixed solver's).  The repair of a case only depends on the monitor's
(tv, other vehicle), so the earlier runs are reused for every case whose tv
does not change (``verify_tv_patch.py``: identical tv on all of them); the 70
cases whose tv changes come from the reruns in ``results/tv_fix/``.  The cases
of ``tv_exclusions.csv`` are dropped everywhere.  The filter results come from
a complete rerun (``results/current/filter_<cohort>.csv``, not built here).

Outputs per cohort: ``summary_<cohort>.csv`` (one row per case),
``attempts_<cohort>.csv`` (one-sided and rejoin-at-T attempts), and the
deviation-profile inputs ``deviation_profile/{<cohort>_attempts,<cohort>_cases,
snap_back}.csv`` for ``analyze_deviation_profile.py --dir``.
"""

from pathlib import Path

import pandas as pd

DEMO = Path(__file__).resolve().parent
RESULTS = DEMO / "results"
OUT = RESULTS / "current"
FIX = RESULTS / "tv_fix"
KEY = ["group", "scenario_id", "ego_id"]
CANDIDATES = {"original": DEMO.parent / "output" / "bridge_candidates_rg_all_exact60_backfilled_with_partial.csv",
              "prescan": RESULTS / "highd_prescan_screen.csv", "prescan_rg1": RESULTS / "highd_prescan_rg1_screen.csv"}
AT_T = {"original": "rg_exact60_comfort_atT_exactjunction_summary.csv",
        "prescan": "prescan_comfort_atT_exactjunction_summary.csv",
        "prescan_rg1": "prescan_rg1_comfort_atT_exactjunction_summary.csv"}
ATTEMPTS = {"original": "rg_exact60_comfort_atT_exactjunction_fixeddpll_attempts.csv",  # has the one-sided rows
            "prescan": "prescan_comfort_atT_exactjunction_attempts.csv",
            "prescan_rg1": "prescan_rg1_comfort_atT_exactjunction_attempts.csv"}


def keyed(frame):
    return frame.set_index(KEY).index


def splice(old, new, drop):
    """``old`` without the keys of ``new`` and ``drop``, plus ``new``."""
    keep = old[~keyed(old).isin(keyed(new)) & ~keyed(old).isin(drop)]
    return pd.concat([keep, new[~keyed(new).isin(drop)]], ignore_index=True)


def flag(series):
    return series.astype(str).str.strip().str.lower() == "true"


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "deviation_profile").mkdir(exist_ok=True)
    excl = keyed(pd.read_csv(RESULTS / "tv_exclusions.csv"))
    changed = pd.read_csv(FIX / "candidates_changed.csv")
    fix_summary = pd.read_csv(FIX / "changed_profiles_summary.csv").drop_duplicates(KEY)
    fix_attempts = pd.read_csv(FIX / "changed_profiles_attempts.csv")
    snap = []
    for cohort in AT_T:
        members = keyed(pd.read_csv(CANDIDATES[cohort]).drop_duplicates(KEY))
        new_summary = fix_summary[keyed(fix_summary).isin(members)
                                  & keyed(fix_summary).isin(keyed(changed[changed.cohort == cohort]))]
        new_keys = keyed(new_summary)
        # Summary: rejoin at T (+ one-sided), original cohort also the full comparison scan.
        summary = pd.read_csv(RESULTS / AT_T[cohort]).drop_duplicates(KEY)
        if cohort == "original":
            comfort = pd.read_csv(RESULTS / "rg_exact60_comfort_summary.csv").drop_duplicates(KEY)
            comfort = splice(comfort, pd.read_csv(FIX / "original_changed_comfort_summary.csv").drop_duplicates(KEY),
                             excl)
            extra = comfort[KEY + ["onesided_success", "rejoin_at_end_success", "rejoin_success", "rejoin_index",
                                   "delay_success"]].rename(columns={"rejoin_at_end_success": "bridge_success",
                                                                     "rejoin_success": "pointwise_success",
                                                                     "rejoin_index": "pointwise_index"})
            summary = summary.drop(columns=[c for c in ("onesided_success",) if c in summary])
        summary = splice(summary, new_summary[[c for c in summary.columns if c in new_summary]], excl)
        if cohort == "original":
            summary = summary.merge(extra, on=KEY, how="left")
        summary["cohort"] = cohort
        summary.to_csv(OUT / f"summary_{cohort}.csv", index=False)
        # Attempts (one-sided and rejoin at T).
        attempts = pd.read_csv(RESULTS / ATTEMPTS[cohort])
        attempts = attempts[attempts["mode"].isin(["onesided", "rejoin_at_end"])]
        new_attempts = fix_attempts[keyed(fix_attempts).isin(new_keys)]
        attempts = splice(attempts, new_attempts, excl).assign(cohort=cohort)
        attempts.to_csv(OUT / f"attempts_{cohort}.csv", index=False)
        # Deviation profiles of the successful rejoin-at-T repairs.
        profile = pd.read_csv(RESULTS / "deviation_profile" / f"{cohort}_attempts.csv")
        new_profile = new_attempts[(new_attempts["mode"] == "rejoin_at_end")]
        profile = splice(profile, new_profile[[c for c in profile.columns if c in new_profile]], excl)
        profile = profile[flag(profile.success)]
        profile.to_csv(OUT / "deviation_profile" / f"{cohort}_attempts.csv", index=False)
        cases = pd.read_csv(CANDIDATES[cohort]).drop_duplicates(KEY)
        cases = cases[keyed(cases).isin(keyed(profile))]
        cases.to_csv(OUT / "deviation_profile" / f"{cohort}_cases.csv", index=False)
        ok = keyed(summary[flag(summary.rejoin_at_end_success)])
        if set(ok) != set(keyed(profile)):
            raise SystemExit(f"{cohort}: profiles do not match the successful cases")
        print(f"{cohort}: {len(summary)} cases, {len(ok)} rejoin at T, {len(new_summary)} replaced by the tv fix")
    old_snap = pd.read_csv(RESULTS / "deviation_profile" / "snap_back.csv")
    new_snap = pd.read_csv(FIX / "changed_snap_back.csv")
    changed_keys = keyed(changed)
    old_snap = old_snap[~keyed(old_snap).isin(changed_keys)]
    snap = splice(old_snap, new_snap, excl)
    snap.to_csv(OUT / "deviation_profile" / "snap_back.csv", index=False)
    print(f"snap-back rows: {len(snap)} ({snap[KEY].drop_duplicates().shape[0]} cases)")


if __name__ == "__main__":
    main()
