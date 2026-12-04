#!/usr/bin/env python3
"""Why the undetermined IN cases fail, per monitor-rejected candidate (9.20).

Input: ``results/in_undetermined/diagnosis_values.jsonl``
(``IN_DIAG_OUT=diagnosis_values.jsonl python diagnose_in_undetermined.py``).

For every candidate the monitor rejects:
* ``cnf_at_step``: the rule's CNF, read with the code's convention, at the
  step the monitor reports.  True means the abstraction does not see the
  candidate's violation at that step.
* the model literals the candidate does not satisfy at that step, split into
  selected (a constraint was extracted for it), fixed by a PVE singleton
  domain (no constraint, taken as a certified fact) and other unselected
  literals (no constraint because the nominal already had that value).

For the nominal at its violation step: literals with a singleton PVE domain
that the nominal itself contradicts (the domain claims a value the nominal,
which is in the reachable set, does not have).

Run: cd connectback_demo && [IN_DIAG_OUT=diagnosis_turning.jsonl] python analyze_in_undetermined.py
"""

import collections
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def lit_value(lit):
    return (lit.lstrip("~"), not lit.startswith("~"))


def main():
    name = os.environ.get("IN_DIAG_OUT", "diagnosis_values.jsonl")
    rows = [json.loads(line) for line in (HERE / "results" / "in_undetermined" / name).open()]
    print(len(rows), "cases")
    case_kind = collections.Counter()
    cand_kind = collections.Counter()
    pve_contra = collections.Counter()
    examples = collections.defaultdict(list)
    for r in rows:
        name = f"{r['cohort']}/{r['group']}/{r['scenario_id'][-30:]}/{r['ego_id']}"
        dom = {k: set(v) for k, v in (r.get("domains") or {}).items()}
        props = r.get("propositions") or {}
        nominal = r.get("nominal_values") or {}
        contra = [v for v, d in dom.items() if len(d) == 1 and nominal.get(v) is not None
                  and nominal[v] != bool(next(iter(d)))]
        for v in contra:
            pve_contra[props.get(v, v)[:60]] += 1
        if contra:
            examples["nominal contradicts a PVE singleton"].append((name, contra))
        kinds = set()
        for c in r.get("monitor_checks", []):
            vals = c.get("values") or {}
            if c.get("cnf_at_step") is True:
                k = "CNF true at the monitor's violation step"
            elif c.get("cnf_at_step") is None:
                k = "values unknown"
            else:
                broken = [lit for lit in c["model"] if vals.get(lit_value(lit)[0]) is not None
                          and vals[lit_value(lit)[0]] != lit_value(lit)[1]]
                sel = [lit for lit in broken if lit_value(lit)[0] in [s.lstrip("~") for s in c["selected"]]]
                fixed = [lit for lit in broken if lit not in sel and len(dom.get(lit_value(lit)[0], {0, 1})) == 1]
                other = [lit for lit in broken if lit not in sel and lit not in fixed]
                k = ("violated selected literal" if sel else
                     "violated PVE-fixed literal" if fixed else
                     "violated unselected literal" if other else "CNF false but model literals hold")
                examples[k].append((name, c["model"], c["selected"], sel, fixed, other))
            cand_kind[k] += 1
            kinds.add(k)
        case_kind[" + ".join(sorted(kinds)) or "no candidate reaches the monitor"] += 1
    print("\nper candidate:", dict(cand_kind))
    print("\nper case:")
    for k, n in case_kind.most_common():
        print(f"  {n:3d}  {k}")
    print("\nnominal contradicts a PVE singleton domain (proposition: cases):")
    for k, n in pve_contra.most_common():
        print(f"  {n:3d}  {k}")
    for k, ex in examples.items():
        print(f"\n{k}: {len(ex)}")
        for e in ex[:6]:
            print("   ", e)


if __name__ == "__main__":
    main()
