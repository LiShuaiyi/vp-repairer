#!/usr/bin/env python3
"""Summarize ``results/tv_patch/tv_compare.jsonl``.

For old and patched (tv, vehicle): is the rule's CNF false there, and does
tv equal the nominal's own first violation step under ``calc_tv_updated``?
"""
import json
from collections import Counter
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results" / "tv_patch"


def main():
    counts, examples = Counter(), []
    for line in (RESULTS / "tv_compare.jsonl").open():
        r = json.loads(line)
        if r.get("error"):
            counts[("error",)] += 1
            continue
        rule_set = "in" if r["group"].startswith("in") else r["group"]
        check = r["nominal_check_step"]
        for rule, v in r["rules"].items():
            changed = v["old_tv"] != v["new_tv"] or v["old_other"] != v["new_other"]
            def ok(tag):
                tv = v[f"{tag}_tv"]
                return isinstance(tv, int) and isinstance(check, int) and tv - r["start"] == check
            key = (rule_set, rule, "changed" if changed else "same",
                   f"old cnf_false={v['old_cnf_false']}", f"new cnf_false={v['new_cnf_false']}",
                   f"old==check {ok('old')}", f"new==check {ok('new')}")
            counts[key] += 1
            if changed and len(examples) < 10:
                examples.append((r["scenario_id"], rule, v, check, r["nominal_check_other"]))
    for k, n in sorted(counts.items(), key=str):
        print(n, k)
    for e in examples:
        print(e)


if __name__ == "__main__":
    main()
