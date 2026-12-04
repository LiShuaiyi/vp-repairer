#!/usr/bin/env python3
"""RG cases whose tv stays wrong after ``tv_patch`` -> ``results/tv_exclusions.csv``.

With the element-wise tv (``tv_patch``), the monitor's tv of every violated
RG rule should equal the first negative step of that rule's robustness on the
nominal (RG rules have no future operators, start step 0).  Cases where it
does not are excluded from the result tables: their (step, vehicle) is not a
violation of the rule, for a reason other than the list comparison.

Input: ``verify_tv_patch.py`` outputs (rows that record the per-rule robustness:
``tv_compare.jsonl`` and ``tv_rob_check_rg1.jsonl`` for prescan_rg1,
``tv_rob_check.jsonl`` for original and prescan).
"""

import json
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
SOURCES = {"prescan_rg1": ["tv_patch/tv_compare.jsonl", "tv_patch/tv_rob_check_rg1.jsonl"],
           "original": ["tv_patch/tv_rob_check.jsonl"], "prescan": ["tv_patch/tv_rob_check.jsonl"]}


def main():
    rows, checked = [], 0
    for cohort, names in SOURCES.items():
        seen = set()
        records = [json.loads(line) for name in names for line in (RESULTS / name).open()]
        for r in records:
            if (r.get("cohort") != cohort or r.get("error") or not r.get("rules")
                    or any("rob_first_negative" not in v for v in r["rules"].values())):
                continue
            key = (r["group"], r["scenario_id"], int(r["ego_id"]))
            if key in seen:
                continue
            seen.add(key)
            checked += 1
            for rule, v in r["rules"].items():
                if str(v["new_tv"]) != str(v["rob_first_negative"]):
                    rows.append({"cohort": cohort, "group": key[0], "scenario_id": key[1], "ego_id": key[2],
                                 "rule": rule, "tv": v["new_tv"], "other": v["new_other"],
                                 "rob_first_negative": v["rob_first_negative"],
                                 "tv_changed_by_patch": v["old_tv"] != v["new_tv"] or v["old_other"] != v["new_other"]})
        expected = {(r["group"], r["scenario_id"], int(r["ego_id"])) for r in records
                    if r.get("cohort") == cohort and not r.get("error")}
        if expected - seen:
            raise SystemExit(f"{cohort}: {len(expected - seen)} cases without robustness, rerun verify_tv_patch.py")
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "tv_exclusions.csv", index=False)
    print(f"checked {checked} cases, excluded {out[['cohort', 'group', 'scenario_id', 'ego_id']].drop_duplicates().shape[0]}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
