"""Markdown tables for the all-rules task (lin_iter | conj_all | target_all | residual_all).

  python3 multirule_demo/summarize_all.py multirule_demo/results/highd_all_rules.jsonl
"""
import json
import statistics as stats
import sys
from collections import Counter, defaultdict

METHODS = ["target_all", "lin_iter", "conj_all_raw", "conj_all", "residual_all", "residual_leader_all"]


def group(r):
    if r.get("cohort") == "control":
        return "control"
    return "stress " + r["target"]


def med(xs):
    xs = [x for x in xs if x is not None]
    return stats.median(xs) if xs else float("nan")


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def main(path):
    rows = [json.loads(l) for l in open(path)]
    by = defaultdict(list)
    for r in rows:
        by[(group(r), r["method"])].append(r)
    groups = sorted({g for g, _ in by})
    print("| group | method | n | ok | secondary | not all fixed | failed | repairs | LP iter | audits "
          "| core ms (median) | audit ms (median) | deviation m (mean, ok) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for g in groups:
        for m in METHODS:
            rs = by.get((g, m), [])
            if not rs:
                continue
            st = Counter(r.get("status") for r in rs)
            ok = [r for r in rs if r.get("status") == "ok"]
            print(f"| {g} | {m} | {len(rs)} | {st['ok']} | {st['secondary_violation']} | "
                  f"{st['not_all_fixed']} | {len(rs) - st['ok'] - st['secondary_violation'] - st['not_all_fixed']} | "
                  f"{mean([r.get('n_repairs') for r in rs]):.2f} | {mean([r.get('lp_iterations') for r in rs]):.2f} | "
                  f"{mean([r.get('audits') for r in rs]):.2f} | "
                  f"{1e3 * med([r.get('core_runtime') for r in rs]):.1f} | "
                  f"{1e3 * med([r.get('audit_time') for r in rs]):.0f} | "
                  f"{mean([r.get('deviation') for r in ok]):.1f} |")
    print()
    print("lin_iter violated-rule sequences:")
    for g in groups:
        seqs = Counter(" -> ".join("+".join(v) if v else "ok" for v in r.get("violated_sequence", []))
                       + ("" if r.get("status") == "ok" else f"  [{r.get('status')}]")
                       for r in by.get((g, "lin_iter"), []))
        print(f"  {g}:")
        for s, n in seqs.most_common():
            print(f"    {n:3d}  {s}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "multirule_demo/results/highd_all_rules.jsonl")
