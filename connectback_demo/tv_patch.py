"""Patch for the monitor's time-of-violation computation (original code unchanged).

``NNFFormula.compute_tv_list`` (``crrepairer/utils/smt.py``) combines its two
children with ``compute_tv``.  For a nested ``and``/``or`` child, ``compute_tv``
applies ``min``/``max`` to two *lists*, which Python compares
lexicographically: one child's whole series is kept instead of the element-wise
minimum/maximum.  For RG1 (``a | d | ~b | ~c``, parsed as nested ``or``) this
drops literals that are true only at some steps, e.g. the cut-in exception, so
``_cal_tv_def`` reports a (step, vehicle) at which the rule actually holds.

The patched version recurses with ``compute_tv_list`` and combines
element-wise.  Per-step series semantics are unchanged: a literal's series is
``inf`` where it holds and the step index otherwise; ``or`` takes the
element-wise max, ``and`` the element-wise min, and tv is the minimum.

Scope of the element-wise series: only monitors without intersection rules
(verified on all 1958 cases, ``verify_tv_patch.py``).

IN rules (9.20): the IN rules are pastified (future operators rewritten as
past ones, the verdict at output index k belongs to the source time k - H).
The verdict of the pastified rule at output index k is the CNF over *all*
propositions at the same index k; this reproduces ``rob_rule`` at 1232 of 1236
comparable steps on 75 IN cases (the 4 others at robustness ~0,
``check_in_cnf_alignment.py``).  The original code instead drops each
proposition's leading ``-inf`` (pastified history) before combining, and reads
``ttv_value`` at ``tv + H`` for ``once[a,a]`` propositions only: ``once[a,a]``
is read H steps later than the others, which disagrees with ``rob_rule`` at
133 steps in 39 of the 75 cases.  For IN rules this patch

* takes tv and the other vehicle from ``rob_rule`` (first output index with a
  negative robustness, the vehicle the monitor reports there), i.e. the
  definition of the candidate check ``calc_tv_updated``
  (``STLRuleMonitor._cal_tv_initial``);
* reads ``ttv_value`` / ``ttv_h_min`` of every proposition at that tv (no
  ``+H`` for ``once[a,a]``).

The temporal constraint steps already map pastified evaluation anchors to
physical frames by the operator offsets and are unchanged.
"""

import numpy as np

from crrepairer.utils.smt import NNFFormula

_ORIGINAL = NNFFormula.compute_tv_list
_ORIGINAL_CAL_TV_DEF = None
_ORIGINAL_UPDATE_PROP_NODES = None


def _compute_tv_list(self, tv_values):
    if self.kind == "prop":
        return list(tv_values[self.prop])
    if self.kind == "neg":
        neg_prop = f"~{self.left.prop}"
        if neg_prop not in tv_values:
            raise ValueError(f"TV for negation of {self.left.prop} (as {neg_prop}) not provided in tv_values")
        return list(tv_values[neg_prop])
    left = _compute_tv_list(self.left, tv_values)
    right = _compute_tv_list(self.right, tv_values)
    if self.kind == "and":
        return [min(l, r) for l, r in zip(left, right)]
    if self.kind == "or":
        return [max(l, r) for l, r in zip(left, right)]
    raise ValueError(f"Unknown NNF node kind: {self.kind!r}")


def _is_in(monitor):
    return any(str(rule).startswith("R_IN") for rule in monitor._rules)


def _in_cal_tv_def(self):
    """tv of the pastified IN rules in the frame of ``rob_rule``: the first output
    index with ``rob_rule < 0`` and the vehicle the monitor reports there
    (``STLRuleMonitor._cal_tv_initial``, the same definition as the candidate
    check ``calc_tv_updated``).  No violation: as the original (rule index None)."""
    violated_rules, min_rule_idx, tv, rule_to_tv, rule_to_other_id = self._cal_tv_initial()
    if not violated_rules:
        return violated_rules, None, tv, rule_to_tv, rule_to_other_id
    return violated_rules, min_rule_idx, tv, rule_to_tv, rule_to_other_id


def _update_prop_nodes(self, *args, **kwargs):
    """IN: read ``ttv_value`` / ``ttv_h_min`` of every proposition at tv (the
    original adds ``future_time_step`` for ``once[a,a]`` only)."""
    if not _is_in(self):
        return _ORIGINAL_UPDATE_PROP_NODES(self, *args, **kwargs)
    saved = self._future_time_step
    self._future_time_step = 0
    try:
        return _ORIGINAL_UPDATE_PROP_NODES(self, *args, **kwargs)
    finally:
        self._future_time_step = saved


def _cal_tv_def(self):
    """``STLRuleMonitor._cal_tv_def`` with the element-wise series for RG rules
    and the aligned pastified tv for IN rules."""
    if _is_in(self):
        if np.any(self.rob_rule[:, 0] < 0):
            return _ORIGINAL_CAL_TV_DEF(self)  # immediate violation: unchanged
        return _in_cal_tv_def(self)
    NNFFormula.compute_tv_list = _compute_tv_list
    try:
        return _ORIGINAL_CAL_TV_DEF(self)
    finally:
        NNFFormula.compute_tv_list = _ORIGINAL


def install():
    global _ORIGINAL_CAL_TV_DEF, _ORIGINAL_UPDATE_PROP_NODES
    from crrepairer.smt.monitor_wrapper import STLRuleMonitor

    if _ORIGINAL_CAL_TV_DEF is None:
        _ORIGINAL_CAL_TV_DEF = STLRuleMonitor._cal_tv_def
    if _ORIGINAL_UPDATE_PROP_NODES is None:
        _ORIGINAL_UPDATE_PROP_NODES = STLRuleMonitor._update_prop_nodes
    STLRuleMonitor._cal_tv_def = _cal_tv_def
    STLRuleMonitor._update_prop_nodes = _update_prop_nodes


def uninstall():
    from crrepairer.smt.monitor_wrapper import STLRuleMonitor

    if _ORIGINAL_CAL_TV_DEF is not None:
        STLRuleMonitor._cal_tv_def = _ORIGINAL_CAL_TV_DEF
    if _ORIGINAL_UPDATE_PROP_NODES is not None:
        STLRuleMonitor._update_prop_nodes = _ORIGINAL_UPDATE_PROP_NODES
    NNFFormula.compute_tv_list = _ORIGINAL
