#!/usr/bin/env python3
"""Classify why undetermined cases fail (input: ``diagnose_undetermined.py``).

Per case: did any candidate reach the monitor?  If not, the failure is at the
LP / extractor level (a combination of literals, or a single literal whose LP
is infeasible although interval propagation found no empty set).

Per monitor-rejected candidate (unique SAT model), at the candidate's first
violation step k (proposition robustness from the monitor):

* ``selected_unmet``: a literal that got constraints is false at k;
* ``unselected_unmet_nominal_too``: a literal that got no constraint (its
  value at the nominal violation time already matches the model) is false at
  k, and the nominal is false there too: the one-time-point selection test
  missed that the literal must hold at all anchors;
* ``unselected_unmet_flipped``: such a literal held in the nominal at k but
  the repair flipped it;
* ``model_met``: every model literal holds at k although the rule is violated.
"""

import json
from collections import Counter
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results" / "undetermined"


def number(value):
    if value in ("inf", "-inf", "nan"):
        return float(value)
    return float(value)


def literal_state(model, props_at_k, name_of):
    """(literal, met) for every model literal with a monitor value at k."""
    out = []
    for literal in model:
        var = literal.lstrip("~")
        name = name_of.get(var)
        if name is None or name not in props_at_k:
            continue
        value = number(props_at_k[name])
        desired = not literal.startswith("~")
        out.append((literal, (value > 0) == desired, value))
    return out


def classify_candidate(row, cand):
    name_of = {p["var"]: p["name"] for p in row["propositions"]}
    debug = cand.get("predicate_debug") or {}
    k = debug.get("tv_step")
    info = {"tv_s": cand["tv"], "tv_step": k, "nominal_tv_step": row["nominal_tv_step"],
            "other_id": cand["other_id"], "nominal_other_id": row["nominal_other_id"],
            "violated_rules": ",".join(cand.get("violated_rules") or []),
            "selected": ",".join(cand["selected"]), "model": ",".join(sorted(cand["model"])),
            "max_position_delta": cand["max_position_delta"]}
    if k is None or not debug.get("rules"):
        info["category"] = "no_debug(tv=%s)" % cand["tv"]
        return info
    cand_k, nom_k = {}, {}
    for rule in debug["rules"]:
        cand_k.update(rule["candidate"].get(str(k), {}).get("propositions", {}))
        nom_k.update(rule["original"].get(str(k), {}).get("propositions", {}))
    sel_lits = {lit.lstrip("~") for lit in cand["selected"]}
    cand_state = literal_state(cand["model"], cand_k, name_of)
    nom_state = {lit: met for lit, met, _ in literal_state(cand["model"], nom_k, name_of)}
    unmet = [(lit, value) for lit, met, value in cand_state if not met]
    info["unmet"] = ";".join(f"{lit}={value:.4g}" for lit, value in unmet)
    info["unmet_names"] = ";".join(name_of[lit.lstrip("~")] for lit, _ in unmet)
    cats = []
    for lit, value in unmet:
        if lit.lstrip("~") in sel_lits:
            cats.append("selected_unmet")
        elif nom_state.get(lit) is False:
            cats.append("unselected_unmet_nominal_too")
        else:
            cats.append("unselected_unmet_flipped")
    info["category"] = "+".join(sorted(set(cats))) if cats else "model_met"
    info["min_abs_unmet"] = min((abs(v) for _, v in unmet), default=None)
    return info


def main():
    rows = [json.loads(line) for line in (RESULTS / "diagnosis.jsonl").open()]
    case_rows, cand_rows = [], []
    for row in rows:
        rule_set = "in" if row["group"].startswith("in") else row["group"]
        base = {"cohort": row["cohort"], "rule_set": rule_set, "group": row["group"],
                "scenario_id": row["scenario_id"], "ego_id": row["ego_id"]}
        seen, cats = set(), []
        for cand in row["candidates"]:
            key = tuple(sorted(cand["model"]))
            if key in seen:
                continue
            seen.add(key)
            info = classify_candidate(row, cand)
            cand_rows.append({**base, **info})
            cats.append(info["category"])
        others = Counter(o["status"] for o in row["other_candidates"])
        if not cats:
            single_lp = any(o["status"] == "planning_failed" and len(o["selected"] or []) == 1
                            for o in row["other_candidates"])
            multi_lp = any(o["status"] == "planning_failed" and len(o["selected"] or []) > 1
                           for o in row["other_candidates"])
            case_cat = "no_monitor:" + ("lp_single_literal" if single_lp else "") + \
                       ("+" if single_lp and multi_lp else "") + ("lp_combination" if multi_lp else "") \
                       if (single_lp or multi_lp) else "no_monitor:unsupported_only"
        else:
            case_cat = "monitor:" + "|".join(sorted(set(cats)))
        case_rows.append({**base, "case_category": case_cat, "checked_models": len(seen),
                          "lp_failed": others.get("planning_failed", 0),
                          "unsupported": others.get("unsupported_candidate", 0)})
    cases = pd.DataFrame(case_rows)
    cands = pd.DataFrame(cand_rows)
    cases.to_csv(RESULTS / "cases.csv", index=False)
    cands.to_csv(RESULTS / "candidates.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", None, "display.max_colwidth", 80)
    print("cases", len(cases))
    print(cases.groupby(["rule_set", "case_category"]).size().to_string())
    print()
    print(cands.groupby(["rule_set", "category"]).size().to_string())
    print()
    cands["no_constraints"] = cands.selected.fillna("") == ""
    cands["same_step"] = cands.tv_step == cands.nominal_tv_step
    cands["other_changed"] = pd.to_numeric(cands.other_id, errors="coerce") != pd.to_numeric(
        cands.nominal_other_id, errors="coerce")
    print(cands.groupby("rule_set")[["no_constraints", "same_step", "other_changed"]].mean().round(2))
    print(cands.groupby(["rule_set", "category"]).unmet_names.agg(lambda s: Counter(s).most_common(3)).to_string())


if __name__ == "__main__":
    main()
