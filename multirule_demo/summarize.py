"""Summarize a benchmark JSONL into per-cohort/per-method tables (Markdown)."""
import json
import statistics as st
import sys
from collections import defaultdict

METHODS = ["target", "conj", "gentest", "cegar", "residual_eager", "residual"]


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), 4) if xs else None


def main(path):
    rows = [json.loads(l) for l in open(path)]
    by = defaultdict(list)
    for r in rows:
        by[(r.get("cohort"), r.get("target"), r["method"])].append(r)
    groups = sorted({(c, t) for c, t, _ in by})
    for cohort, target in groups:
        print(f"\n### cohort={cohort} target={target}\n")
        print("| method | n | ok | secondary | target not fixed | failed | certified infeasible | crash/other | "
              "median iters | median LP solves | median audits | median repair wall [s] | "
              "audit rejections (sum) |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for m in METHODS:
            rs = by.get((cohort, target, m), [])
            if not rs:
                continue
            cnt = defaultdict(int)
            for r in rs:
                cnt[r.get("status")] += 1
            other = len(rs) - sum(cnt[k] for k in ("ok", "secondary_violation", "target_not_fixed", "repair_failed",
                                                   "certified_no_preserving_repair"))
            stats = [r.get("stats", {}) for r in rs]
            print(f"| {m} | {len(rs)} | {cnt['ok']} | {cnt['secondary_violation']} | {cnt['target_not_fixed']} | "
                  f"{cnt['repair_failed']} | {cnt['certified_no_preserving_repair']} | {other} | {med([r.get('iterations') for r in rs])} | "
                  f"{med([s.get('lp_solves') for s in stats]) if any(stats) else '-'} | "
                  f"{med([s.get('audits') for s in stats]) if any(stats) else '-'} | "
                  f"{med([r.get('repair_wall') for r in rs])} | "
                  f"{sum(s.get('guard_rejections', 0) for s in stats) if any(stats) else '-'} |")
        # paired deviation on cases where target and residual both succeed in fixing the target
        key = lambda r: (r["scenario"], r["ego_id"])
        tgt = {key(r): r for r in by.get((cohort, target, "target"), []) if r.get("deviation") is not None}
        for m in ["gentest", "cegar", "residual"]:
            pairs = [(tgt[key(r)]["deviation"], r["deviation"]) for r in by.get((cohort, target, m), [])
                     if r.get("status") == "ok" and key(r) in tgt]
            if pairs:
                inc = [b - a for a, b in pairs]
                print(f"\n- {m}: paired deviation vs target-only on {len(pairs)} ok cases: "
                      f"median +{med(inc)} m, max +{round(max(inc), 3)} m "
                      f"(target-only median {med([a for a, _ in pairs])} m)")
        res = [r for r in by.get((cohort, target, "residual"), []) if r.get("stats")]
        if res:
            calls = [r["stats"].get("residual_calls", 0) for r in res]
            fb = sum(r["stats"].get("convex_fallbacks", 0) for r in res)
            fbs = sum(r["stats"].get("convex_fallback_success", 0) for r in res)
            print(f"- residual: reduction calls median {med(calls)}; undecided steps (all calls) "
                  f"median {med([r['stats'].get('residual_undecided_total') for r in res])}; convex fallbacks "
                  f"{fbs}/{fb} successful; median reduction time {med([r['stats'].get('residual_time') for r in res])} s")
        fails = [r for r in by.get((cohort, target, "residual"), []) if r.get("status") != "ok"]
        for r in fails:
            print(f"  - residual not ok: {r['scenario']}/{r['ego_id']}: {r.get('status')} "
                  f"{r.get('error', '')[:120]} secondary={r.get('secondary')}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "multirule_demo/results/highd_g1g2.jsonl")
