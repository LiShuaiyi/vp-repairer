#!/usr/bin/env python3
"""Summarize ``run_rejoin_scan.py`` outputs into per-rule Markdown tables."""

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path


def _true(value):
    return str(value).strip().lower() == "true"


def _num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def _fmt(value, digits=1):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def summarize(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    groups["all"] = rows
    lines = [
        f"### {path.name}",
        "",
        "| rule | cases | one-sided | fixed end (bridge) | rejoin at T | earliest rejoin (any c<=T) "
        "| delayed rescue | rejoin or delayed | median c*/T | median preserved suffix "
        "| delays used (steps) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for group in sorted(groups, key=lambda g: (g == "all", g)):
        cases = groups[group]
        n = len(cases)
        onesided = sum(_true(r.get("onesided_success")) for r in cases)
        fixed = sum(_true(r.get("fixed_end_success")) for r in cases)
        at_end = sum(_true(r.get("rejoin_at_end_success")) for r in cases)
        rejoin = [r for r in cases if _true(r.get("rejoin_success"))]
        delayed = [
            r for r in cases
            if _true(r.get("delay_success")) and not _true(r.get("rejoin_success"))
        ]
        union = len(rejoin) + len(delayed)
        ratio = _median([
            _num(r["rejoin_index"]) / _num(r["horizon"]) for r in rejoin
            if _num(r.get("rejoin_index")) is not None and _num(r.get("horizon"))
        ])
        preserved = _median([
            1.0 - _num(r["rejoin_index"]) / _num(r["horizon"]) for r in rejoin
            if _num(r.get("rejoin_index")) is not None and _num(r.get("horizon"))
        ])
        delays = sorted(int(_num(r["delay"])) for r in delayed if _num(r.get("delay")) is not None)
        lines.append(
            f"| {group} | {n} | {onesided} | {fixed} | {at_end} | {len(rejoin)} "
            f"| {len(delayed)} | {union} | {_fmt(ratio, 2)} | {_fmt(preserved, 2)} "
            f"| {delays if delays else '-'} |"
        )
    lines.append("")
    lines += [
        "| rule | mode | n | median sum dev [m] | median changed steps | median max a [m/s^2] "
        "| max max a | median core [ms] |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group in sorted(groups, key=lambda g: (g == "all", g)):
        cases = groups[group]
        for mode, flag in (("onesided", "onesided_success"),
                           ("rejoin", "rejoin_success"),
                           ("delay", "delay_success")):
            subset = [r for r in cases if _true(r.get(flag))]
            if mode == "delay":
                subset = [r for r in subset if not _true(r.get("rejoin_success"))]
            if not subset:
                continue
            acc = [_num(r.get(f"{mode}_max_acceleration")) for r in subset]
            lines.append(
                f"| {group} | {mode} | {len(subset)} "
                f"| {_fmt(_median([_num(r.get(f'{mode}_sum_position_dev')) for r in subset]))} "
                f"| {_fmt(_median([_num(r.get(f'{mode}_changed_steps')) for r in subset]))} "
                f"| {_fmt(_median(acc), 2)} "
                f"| {_fmt(max([a for a in acc if a is not None], default=None), 2)} "
                f"| {_fmt(1000 * (_median([_num(r.get(f'{mode}_core_time')) for r in subset]) or 0.0))} |"
            )
    errors = [r for r in rows if r.get("error")]
    lines.append("")
    lines.append(f"case-level errors: {len(errors)}")
    for r in errors[:10]:
        lines.append(f"- {r['group']} {r['scenario_id']} ego {r['ego_id']}: {r['error'][:160]}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text = "\n\n".join(summarize(path) for path in args.summaries)
    if args.output:
        args.output.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
