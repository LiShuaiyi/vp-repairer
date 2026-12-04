"""Constraint extraction helpers for velocity-planning repair."""

import math
import os
import re
import time
from fractions import Fraction
from typing import List, Union

import numpy as np
import shapely
from scipy.signal import savgol_filter
from shapely.geometry import LineString, Polygon

from commonroad.scenario.lanelet import LaneletType
from commonroad.scenario.state import CustomState

from commonroad_clcs.clcs import CurvilinearCoordinateSystem

from crmonitor.common.world import World

from crrepairer.repairer.vp.semantic_predicate_regions import (
    FALSE_DOMAIN,
    SemanticINPredicateRegionBuilder,
    TRUE_DOMAIN,
    UNKNOWN_DOMAIN,
    _project_points_to_s,
)
from crrepairer.repairer.vp.temporal import (
    TemporalConstraintSteps,
    constraint_steps_for_anchors,
    constraint_time_interval,
    expand_temporal_expression,
)
from crrepairer.smt.vp_proposition_capabilities import (
    VPConstraintKind,
    predicate_base_name,
    proposition_constraint_kind,
    supported_constraint_kinds,
)


class UnsupportedVPCandidateError(RuntimeError):
    """A SAT assignment that cannot be represented by VP constraints."""


class AccelerationExitStepInfeasibleError(RuntimeError):
    """The selected acceleration exit deadline is dynamically infeasible."""


def safe_distance_secant_velocity_coefficient(
    velocity_lower,
    velocity_upper,
    follow_deceleration,
    reaction_time,
):
    """Return the slope of a conservative safe-distance secant.

    The velocity-dependent part of the RG1 safe distance is
    ``v**2 / (2 * follow_deceleration) + reaction_time * v``.  Its secant on
    ``[velocity_lower, velocity_upper]`` is an upper bound because the
    quadratic is convex.  The corresponding position constraint can
    therefore remain linear without underestimating the required distance.
    """
    velocity_lower = float(velocity_lower)
    velocity_upper = float(velocity_upper)
    follow_deceleration = float(follow_deceleration)
    reaction_time = float(reaction_time)
    if not all(
        math.isfinite(value)
        for value in (
            velocity_lower,
            velocity_upper,
            follow_deceleration,
            reaction_time,
        )
    ):
        raise ValueError("safe-distance secant inputs must be finite")
    if velocity_lower > velocity_upper:
        raise ValueError("safe-distance secant velocity interval is empty")
    if follow_deceleration <= 0.0:
        raise ValueError("safe-distance deceleration magnitude must be positive")
    return reaction_time + (
        velocity_lower + velocity_upper
    ) / (2.0 * follow_deceleration)


def safe_distance_piecewise_secant_constraints(
    lane_cap_at_velocity_upper,
    velocity_lower,
    velocity_upper,
    follow_deceleration,
    reaction_time,
    max_segment_width=1.0,
):
    """Build conservative LP rows for the quadratic RG1 distance term.

    Each returned tuple has the existing ``(lane_cap, velocity_at_cap,
    coefficient)`` representation.  Enforcing all segment secants produces a
    convex piecewise-linear upper approximation on the complete velocity
    interval.  A narrow segment avoids the severe conservatism of one secant
    across a loose interval-box reachable set.
    """
    velocity_lower = float(velocity_lower)
    velocity_upper = float(velocity_upper)
    follow_deceleration = float(follow_deceleration)
    reaction_time = float(reaction_time)
    max_segment_width = float(max_segment_width)
    if max_segment_width <= 0.0 or not math.isfinite(max_segment_width):
        raise ValueError("safe-distance segment width must be finite and positive")
    # Validate the remaining inputs and handle a singleton interval through
    # the same coefficient helper.
    safe_distance_secant_velocity_coefficient(
        velocity_lower,
        velocity_upper,
        follow_deceleration,
        reaction_time,
    )
    span = velocity_upper - velocity_lower
    segment_count = max(1, int(math.ceil(span / max_segment_width)))
    edges = np.linspace(velocity_lower, velocity_upper, segment_count + 1)

    def velocity_distance(velocity):
        return (
            float(velocity) ** 2 / (2.0 * follow_deceleration)
            + reaction_time * float(velocity)
        )

    reference_distance = velocity_distance(velocity_upper)
    constraints = []
    for segment_lower, segment_upper in zip(edges[:-1], edges[1:]):
        coefficient = safe_distance_secant_velocity_coefficient(
            segment_lower,
            segment_upper,
            follow_deceleration,
            reaction_time,
        )
        lane_cap = (
            float(lane_cap_at_velocity_upper)
            + reference_distance
            - velocity_distance(segment_upper)
        )
        constraints.append(
            (float(lane_cap), float(segment_upper), float(coefficient))
        )
    return constraints


class VPConstraintExtraction:
    """Extracts longitudinal position and velocity constraints for VP repair."""

    @staticmethod
    def _once_time_mode():
        """Use SAT-visible discrete end-time alternatives for once windows."""
        return "estimate_or_sat"

    def _constraint_propositions(self):
        """Return selected propositions plus obligations sharing an end time."""
        selected = list(getattr(self, "_sel_prop", None) or ())
        if self._once_time_mode() == "legacy":
            return selected
        if self._once_time_mode() == "estimate_or_sat":
            selectors = [
                prop
                for prop in selected
                if getattr(prop, "vp_once_time_auxiliary", False)
                and not str(prop.alphabet).startswith("~")
            ]
            if not selectors:
                return [
                    prop
                    for prop in selected
                    if not getattr(prop, "vp_once_time_auxiliary", False)
                    and not getattr(prop, "vp_once_obligation", False)
                    and not getattr(prop, "vp_once_parent_auxiliary", False)
                ]
            self.once_group_ever_activated = True
            active_selector_vars = {
                str(prop.alphabet).lstrip("~") for prop in selectors
            }
            result = [
                prop
                for prop in selected
                if not getattr(prop, "vp_once_time_auxiliary", False)
                and not getattr(prop, "vp_once_obligation", False)
                and not getattr(prop, "vp_once_parent_auxiliary", False)
                and getattr(prop, "vp_decomposition_group", None) is None
            ]
            seen = {id(prop) for prop in result}
            for prop in selected:
                if (
                    getattr(prop, "vp_once_obligation", False)
                    and getattr(prop, "vp_once_selector", None)
                    in active_selector_vars
                    and not str(prop.alphabet).startswith("~")
                    and id(prop) not in seen
                ):
                    result.append(prop)
                    seen.add(id(prop))
            return result
        model_values = {
            str(literal).lstrip("~"): not str(literal).startswith("~")
            for literal in (getattr(self, "_model", None) or ())
        }
        group_members = {}
        for prop in self.rule_monitor.proposition_nodes:
            group = getattr(prop, "vp_decomposition_group", None)
            if group is not None:
                group_members.setdefault(group, []).append(prop)
        active_groups = {
            group
            for group, members in group_members.items()
            if members
            and all(model_values.get(str(prop.alphabet).lstrip("~"), False) for prop in members)
        }
        if not active_groups:
            return selected
        seen = {id(prop) for prop in selected}
        for prop in self.rule_monitor.proposition_nodes:
            group = getattr(prop, "vp_decomposition_group", None)
            if group not in active_groups or id(prop) in seen:
                continue
            if not model_values.get(str(prop.alphabet).lstrip("~"), False):
                continue
            selected.append(prop)
            seen.add(id(prop))
        return selected

    @staticmethod
    def _once_historically_duration(expression):
        """Parse O(H[0,T](...)); return T seconds or None."""
        match = re.match(
            r"^\s*once\s*\(\s*historically\[\s*0\s*,\s*"
            r"([0-9]+(?:/[0-9]+|\.[0-9]+)?)\s*\]\s*\(",
            str(expression),
            flags=re.IGNORECASE,
        )
        if match is None:
            return None
        return float(Fraction(match.group(1)))

    def _estimate_once_time_groups(
        self,
        all_states,
        propositions,
        require_selected_group=True,
        record_candidate_counts=True,
    ):
        """Classify possible common end-time intervals for temporal groups."""
        model_values = {
            str(literal).lstrip("~"): not str(literal).startswith("~")
            for literal in (getattr(self, "_model", None) or ())
        }
        groups = {}
        for prop in propositions:
            members = tuple(getattr(prop, "vp_temporal_members", ()) or ())
            group = prop.name if members else None
            group_is_true = members and (
                not require_selected_group
                or model_values.get(str(prop.alphabet).lstrip("~"), False)
            )
            if (
                group is not None
                and group_is_true
                and not str(prop.alphabet).startswith("~")
            ):
                groups[group] = (prop, members)
        if not groups:
            return {}

        builder, _ = self._ensure_semantic_in_region_builder()
        trace_start = int(all_states[0].time_step)
        trajectory_end = int(all_states[-1].time_step)
        dt = float(self.config.scenario.dt)
        plans = {}
        for group, (parent, children) in groups.items():
            duration = self._once_historically_duration(group)
            evaluators = []
            for prop in children:
                child_nodes = list(getattr(prop, "children", ()) or ())
                evaluators.append(
                    getattr(child_nodes[0], "evaluator", None)
                    if len(child_nodes) == 1
                    else None
                )
            if duration is None or not evaluators or any(item is None for item in evaluators):
                continue
            duration_steps = int(math.ceil(duration / dt - 1e-9))
            # Enumerate the complete finite-trace semantics.  A window may
            # start at the fixed initial state; whether that fixed prefix can
            # satisfy the obligation is decided by the predicate estimate,
            # not by deleting the time alternative a priori.
            first_end_step = trace_start + duration_steps
            candidates = []
            rejected = []
            frame_cache = {}

            def can_be_true(evaluator, proposition_name, step):
                key = (id(evaluator), proposition_name, int(step))
                if key not in frame_cache:
                    frame_cache[key] = builder.estimate_frame(
                        evaluator, proposition_name, int(step)
                    ).domain
                return 1 in frame_cache[key]

            for end_step in range(first_end_step, trajectory_end + 1):
                window_start = end_step - duration_steps
                possible = all(
                    can_be_true(evaluator, prop.name, step)
                    for prop, evaluator in zip(children, evaluators)
                    for step in range(window_start, end_step + 1)
                )
                if possible:
                    candidates.append((window_start, end_step))
                else:
                    rejected.append(end_step)

            candidates.sort(key=lambda interval: interval[1], reverse=True)
            plans[group] = {
                "parent": parent,
                "children": tuple(children),
                "duration": duration,
                "duration_steps": duration_steps,
                "candidates": tuple(candidates),
                "rejected_end_steps": tuple(rejected),
            }
        if plans:
            if require_selected_group:
                self.once_group_ever_activated = True
            if record_candidate_counts:
                self.once_time_candidate_counts.extend(
                    len(plan["candidates"]) for plan in plans.values()
                )
        return plans

    def _all_once_time_groups(self, all_states, propositions):
        """Build all finite once-time alternatives for the plain-DPLL baseline.

        This uses only the temporal bounds and planning horizon.  In
        particular it does not query predicate estimates, so it represents
        every legal end time of O(H[0,T](...)) in the SAT formula.
        """
        groups = {}
        for prop in propositions:
            children = tuple(getattr(prop, "vp_temporal_members", ()) or ())
            if children and not str(prop.alphabet).startswith("~"):
                groups[prop.name] = (prop, children)
        if not groups:
            return {}

        trace_start = int(all_states[0].time_step)
        trajectory_end = int(all_states[-1].time_step)
        dt = float(self.config.scenario.dt)
        plans = {}
        for group, (parent, children) in groups.items():
            duration = self._once_historically_duration(group)
            if duration is None:
                continue
            duration_steps = int(math.ceil(duration / dt - 1e-9))
            first_end_step = trace_start + duration_steps
            candidates = tuple(
                (end_step - duration_steps, end_step)
                for end_step in range(trajectory_end, first_end_step - 1, -1)
            )
            plans[group] = {
                "parent": parent,
                "children": tuple(children),
                "duration": duration,
                "duration_steps": duration_steps,
                "candidates": candidates,
                "rejected_end_steps": (),
                "predicate_estimate_pruned": False,
            }
        if plans:
            self.once_time_candidate_counts.extend(
                len(plan["candidates"]) for plan in plans.values()
            )
        return plans

    def _install_sat_once_time_expansion(self):
        """Expose every legal end time, using estimates only as SAT domains.

        Formula construction is independent of predicate estimation: plain
        DPLL and DomainDPLL receive the same time variables and clauses.
        An end time proved impossible by the reachability estimate remains in
        the CNF but is fixed false for DomainDPLL.
        """
        if self._once_time_mode() != "estimate_or_sat":
            return {}
        grouped = [
            prop
            for prop in self.rule_monitor.proposition_nodes
            if getattr(prop, "vp_temporal_members", ())
        ]
        if not grouped:
            return {}
        all_states = self._get_states_with_initial()
        plans = self._all_once_time_groups(all_states, grouped)
        estimated_plans = {}
        if self.sat_solver.solver_mode == "domain_dpll":
            estimated_plans = self._estimate_once_time_groups(
                all_states,
                grouped,
                require_selected_group=False,
                record_candidate_counts=False,
            )
        self._sat_once_time_plans = plans
        selectors = self.sat_solver.add_once_time_selectors(plans)

        rejected_selector_vars = set()
        for group, selector_entries in selectors.items():
            rejected_end_steps = set(
                estimated_plans.get(group, {}).get("rejected_end_steps", ())
            )
            for selector, window, _obligations in selector_entries:
                if int(window[1]) in rejected_end_steps:
                    rejected_selector_vars.add(str(selector).lstrip("~"))

        for variable in rejected_selector_vars:
            self.domain_dict[variable] = {0}
            self.sat_solver._domain_dict[variable] = {0}
        if rejected_selector_vars:
            # DomainDPLL's singleton checks happen during branching.  Put
            # certified-impossible once-time choices at the CNF root as well,
            # so ordinary unit propagation simplifies their Tseitin clauses
            # before any unrelated proposition is selected.
            self.sat_solver.add_certified_false_units(rejected_selector_vars)
            self.sat_solver._repair_literals = [
                literal
                for literal in self.sat_solver._repair_literals
                if literal.lstrip("~") not in rejected_selector_vars
            ]
        return selectors

    def _advance_once_time_choice(self):
        """Advance one local disjunct without asking the main SAT for a model."""
        if self._once_time_mode() != "estimate_or":
            return False
        plans = getattr(self, "_once_time_plans", {}) or {}
        choices = getattr(self, "_once_time_choice", None)
        if choices is None:
            choices = self._once_time_choice = {}
        for group, plan in plans.items():
            current = int(choices.get(group, 0))
            if current + 1 < len(plan.get("candidates", ())):
                choices[group] = current + 1
                self._temporal_constraint_steps_cache = {}
                self.once_time_attempts = int(
                    getattr(self, "once_time_attempts", 1)
                ) + 1
                return True
        return False

    def _reject_unsupported_vp_candidates(self):
        """Return whether missing VP semantics must reject the SAT model.

        Plain DPLL intentionally preserves the original permissive baseline:
        unsupported literals add no LP constraint. DomainDPLL uses the
        explicit controllable/fixed/unsupported classification.
        """
        sat_solver = getattr(self, "sat_solver", None)
        return getattr(sat_solver, "solver_mode", "domain_dpll") != "dpll"

    def _proposition_sequence(self, proposition):
        """Return the monitor sequence associated with one proposition node."""
        try:
            rule_index = self.rule_monitor._rules.index(proposition.source_rule)
            by_vehicle = self.rule_monitor.all_props_all_ids_all[rule_index].get(
                proposition.name,
                {},
            )
            return self.rule_monitor._safe_prop_sequence(
                by_vehicle,
                self.rule_monitor.other_id,
                self.rule_monitor.vehicle_id,
            )
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            return ()

    def _implication_active_source_anchors(
        self,
        proposition,
        trajectory_start,
        trajectory_end,
    ):
        """Find anchors where the selected literal is still necessary.

        SAT chooses a Boolean literal globally, but an outer-global rule is a
        conjunction of per-anchor Boolean formulae.  At one anchor the
        selected literal need not be constrained when the *other* Boolean
        branches already guarantee the formula.  We test exactly that
        residual formula: treat the selected proposition as unknown by proving
        the complete formula with that proposition fixed to ``False`` and to
        ``True`` under the same reachable predicate estimates.  The anchor is
        omitted only when both cofactors are certified true.  A false or
        unknown cofactor retains the constraint conservatively.

        ``None`` asks the caller to use the legacy all-anchor expansion.  This
        is used before a SAT model exists (during domain estimation) and if the
        monitor formula cannot be evaluated reliably.
        """
        # Plain DPLL is the no-predicate-estimation ablation.  Keep its
        # constraint extraction on the legacy all-anchor expansion; only
        # DomainDPLL may use reachable predicate estimates to prune anchors.
        if getattr(self.sat_solver, "solver_mode", "dpll") == "dpll":
            return None
        # Use the same formula-aware filtering path for intersection and
        # interstate rules.  The pointwise-monitor alignment check below is
        # rule agnostic: if a monitor's TV aggregation cannot be represented
        # by per-anchor Boolean evaluation, it conservatively retains every
        # anchor instead of disabling RG filtering at the entry point.
        if getattr(self, "_model", None) is None:
            return None
        formula_anchor_cache = getattr(
            self, "_complete_formula_active_anchor_cache", None
        )
        if formula_anchor_cache is None:
            formula_anchor_cache = self._complete_formula_active_anchor_cache = {}
        target_variable = str(proposition.alphabet).lstrip("~")
        selected_value = not str(proposition.alphabet).startswith("~")
        residual_target_value = not selected_value
        # Test the previously used unsatisfied value first so anchors that
        # still need this constraint fail without evaluating the second side.
        target_values = (residual_target_value, selected_value)
        formula_anchor_cache_key = (
            getattr(self, "_vp_repair_mode", "deceleration"),
            str(proposition.source_rule),
            target_variable,
            int(trajectory_start),
            int(trajectory_end),
        )
        if formula_anchor_cache_key in formula_anchor_cache:
            return formula_anchor_cache[formula_anchor_cache_key]
        try:
            formula = self.rule_monitor.sat_formula_sep[proposition.source_rule]
            rule_propositions = {}
            for node in self.rule_monitor.proposition_nodes:
                if node.source_rule != proposition.source_rule:
                    continue
                base_variable = str(node.alphabet).lstrip("~")
                rule_propositions[base_variable] = node
            formula_symbols = {
                str(symbol): symbol for symbol in formula.free_symbols
            }
        except (AttributeError, KeyError, TypeError, ValueError):
            return None

        if target_variable not in formula_symbols:
            return None

        formula_variables = {str(symbol) for symbol in formula.free_symbols}
        if formula_variables - set(rule_propositions):
            return None
        nominal_sequences = {
            variable: self._proposition_sequence(rule_propositions[variable])
            for variable in formula_variables
        }
        monitor_start = int(self.rule_monitor.start_time_step)
        builder = None
        builder_unavailable = False

        def semantic_builder():
            """Build intersection geometry lazily for supported predicates."""
            nonlocal builder, builder_unavailable
            if builder is None and not builder_unavailable:
                try:
                    builder, _ = self._ensure_semantic_in_region_builder()
                except Exception:
                    builder_unavailable = True
            return builder

        dt = float(self.config.scenario.dt)

        def estimate_at_anchor(node, source_anchor):
            """Estimate one temporal proposition at one evaluation anchor."""
            domain_cache = getattr(self, "_anchor_proposition_domain_cache", None)
            if domain_cache is None:
                domain_cache = self._anchor_proposition_domain_cache = {}
            domain_cache_key = (
                getattr(self, "_vp_repair_mode", "deceleration"),
                str(node.source_rule),
                str(node.alphabet).lstrip("~"),
                str(node.name),
                int(source_anchor),
                int(trajectory_start),
                int(trajectory_end),
            )
            if domain_cache_key in domain_cache:
                return domain_cache[domain_cache_key]

            def finish(domain):
                domain_cache[domain_cache_key] = domain
                return domain

            certified_domain = getattr(
                self, "_semantic_certified_domains", {}
            ).get(str(node.alphabet).lstrip("~"))
            if certified_domain in (FALSE_DOMAIN, TRUE_DOMAIN):
                return finish(certified_domain)

            children = list(getattr(node, "children", ()) or ())
            if len(children) != 1:
                return finish(UNKNOWN_DOMAIN)
            evaluator = getattr(children[0], "evaluator", None)
            if evaluator is None:
                return finish(UNKNOWN_DOMAIN)
            expansion_cache = getattr(
                self, "_temporal_expression_expansion_cache", None
            )
            if expansion_cache is None:
                expansion_cache = self._temporal_expression_expansion_cache = {}
            expansion_key = (str(node.name), dt)
            if expansion_key in expansion_cache:
                expansion = expansion_cache[expansion_key]
            else:
                try:
                    expansion = expand_temporal_expression(str(node.name), dt)
                except (TypeError, ValueError):
                    expansion_cache[expansion_key] = None
                    return finish(UNKNOWN_DOMAIN)
                expansion_cache[expansion_key] = expansion
            if expansion is None:
                return finish(UNKNOWN_DOMAIN)
            if expansion.offsets is None:
                return finish(UNKNOWN_DOMAIN)

            negate = expansion.leaf_expression.strip().lower().startswith("not(")
            operators = {
                operator
                for operator in expansion.operators
                if operator not in {"previous", "prev", "pre"}
            }
            valid_offsets = [
                offset
                for offset in expansion.offsets
                if int(trajectory_start)
                <= int(source_anchor) + int(offset)
                <= int(trajectory_end)
            ]
            if not valid_offsets:
                if operators and operators.issubset({"once", "eventually"}):
                    return finish(FALSE_DOMAIN)
                if operators and operators.issubset(
                    {"historically", "globally", "always"}
                ):
                    return finish(TRUE_DOMAIN)
                return finish(UNKNOWN_DOMAIN)

            variable = str(node.alphabet).lstrip("~")
            estimated_frames = getattr(
                self, "_predicate_frame_domain_cache", {}
            ).get(variable)
            if estimated_frames is not None:
                frame_domains = [
                    frozenset(
                        estimated_frames.get(
                            int(source_anchor) + int(offset), UNKNOWN_DOMAIN
                        )
                    )
                    for offset in valid_offsets
                ]
            else:
                if not SemanticINPredicateRegionBuilder.supports_evaluator(
                    evaluator
                ):
                    return finish(UNKNOWN_DOMAIN)
                active_builder = semantic_builder()
                if active_builder is None:
                    return finish(UNKNOWN_DOMAIN)

                # Several IN propositions share the same ego-turning atom.  A
                # shared false spatial domain avoids evaluating every gate.
                turning_ego = getattr(evaluator, "_turning_ego", None)
                if turning_ego is not None:
                    leaf_steps = tuple(
                        int(source_anchor) + int(offset)
                        for offset in valid_offsets
                    )
                    spatial_domain = (
                        active_builder.estimate_turning_spatial_domain(
                            turning_ego, leaf_steps
                        )
                    )
                    if spatial_domain == FALSE_DOMAIN:
                        return finish(TRUE_DOMAIN if negate else FALSE_DOMAIN)

                frame_domains = [
                    active_builder.estimate_frame(
                        evaluator,
                        str(node.name),
                        int(source_anchor) + int(offset),
                    ).domain
                    for offset in valid_offsets
                ]

            if negate:
                frame_domains = [
                    frozenset(1 - int(value) for value in domain)
                    for domain in frame_domains
                ]
            if not operators:
                return finish(
                    frame_domains[0]
                    if len(frame_domains) == 1
                    else UNKNOWN_DOMAIN
                )
            if operators.issubset({"once", "eventually"}):
                if any(domain == TRUE_DOMAIN for domain in frame_domains):
                    return finish(TRUE_DOMAIN)
                if frame_domains and all(
                    domain == FALSE_DOMAIN for domain in frame_domains
                ):
                    return finish(FALSE_DOMAIN)
                return finish(UNKNOWN_DOMAIN)
            if operators.issubset({"historically", "globally", "always"}):
                if any(domain == FALSE_DOMAIN for domain in frame_domains):
                    return finish(FALSE_DOMAIN)
                if frame_domains and all(
                    domain == TRUE_DOMAIN for domain in frame_domains
                ):
                    return finish(TRUE_DOMAIN)
                return finish(UNKNOWN_DOMAIN)
            return finish(UNKNOWN_DOMAIN)

        def estimate_at_anchor_span(node, source_anchors):
            """Conservatively prove one proposition constant on an anchor run."""
            variable = str(node.alphabet).lstrip("~")
            certified_domain = getattr(
                self, "_semantic_certified_domains", {}
            ).get(variable)
            if certified_domain in (FALSE_DOMAIN, TRUE_DOMAIN):
                return certified_domain

            children = list(getattr(node, "children", ()) or ())
            if len(children) != 1:
                return UNKNOWN_DOMAIN
            evaluator = getattr(children[0], "evaluator", None)
            if evaluator is None:
                return UNKNOWN_DOMAIN
            try:
                expansion = expand_temporal_expression(str(node.name), dt)
            except (TypeError, ValueError):
                return UNKNOWN_DOMAIN
            if expansion.offsets is None:
                return UNKNOWN_DOMAIN
            negate = expansion.leaf_expression.strip().lower().startswith("not(")
            leaf_steps = tuple(sorted({
                int(anchor) + int(offset)
                for anchor in source_anchors
                for offset in expansion.offsets
                if int(trajectory_start)
                <= int(anchor) + int(offset)
                <= int(trajectory_end)
            }))
            if not leaf_steps:
                return UNKNOWN_DOMAIN

            estimated_frames = getattr(
                self, "_predicate_frame_domain_cache", {}
            ).get(variable)
            if estimated_frames is not None:
                possible = set()
                for step in leaf_steps:
                    possible.update(
                        estimated_frames.get(int(step), UNKNOWN_DOMAIN)
                    )
                    if possible == {0, 1}:
                        return UNKNOWN_DOMAIN
                leaf_domain = frozenset(possible)
            else:
                if not SemanticINPredicateRegionBuilder.supports_evaluator(
                    evaluator
                ):
                    return UNKNOWN_DOMAIN
                active_builder = semantic_builder()
                if active_builder is None:
                    return UNKNOWN_DOMAIN
                turning_ego = getattr(evaluator, "_turning_ego", None)
                if turning_ego is not None:
                    spatial_domain = (
                        active_builder.estimate_turning_spatial_domain(
                            turning_ego, leaf_steps
                        )
                    )
                    if spatial_domain == FALSE_DOMAIN:
                        return TRUE_DOMAIN if negate else FALSE_DOMAIN
                leaf_domain = active_builder.estimate_domain(
                    evaluator,
                    str(node.name),
                    leaf_steps,
                )

            if negate:
                leaf_domain = frozenset(
                    1 - int(value) for value in leaf_domain
                )
            return (
                leaf_domain
                if leaf_domain in (FALSE_DOMAIN, TRUE_DOMAIN)
                else UNKNOWN_DOMAIN
            )

        def prove_formula_for_unknown_target(expression, leaf_domain):
            """Prove the formula for both Boolean values of the target.

            Bit 0 represents ``target=False`` and bit 1 represents
            ``target=True``.  Propagating both bits through one Boolean-tree
            traversal is exactly equivalent to proving the two cofactors
            separately, while shared sibling estimates are evaluated once.
            """
            both_targets = 0b11
            target_true = 0b10
            target_false = 0b01
            proof_cache = {}

            def prove_mask(node, desired_value):
                desired_value = bool(desired_value)
                cache_key = (node, desired_value)
                if cache_key in proof_cache:
                    return proof_cache[cache_key]

                if node is True or node == True:
                    result = both_targets if desired_value else 0
                elif node is False or node == False:
                    result = both_targets if not desired_value else 0
                elif bool(getattr(node, "is_Symbol", False)):
                    variable = str(node)
                    if variable == target_variable:
                        result = target_true if desired_value else target_false
                    else:
                        domain = leaf_domain(rule_propositions[variable])
                        required = TRUE_DOMAIN if desired_value else FALSE_DOMAIN
                        result = both_targets if domain == required else 0
                else:
                    arguments = tuple(getattr(node, "args", ()))
                    operator = type(node).__name__
                    if operator == "Not" and len(arguments) == 1:
                        result = prove_mask(arguments[0], not desired_value)
                    elif operator in {"And", "Or"}:
                        use_intersection = (operator == "And") == desired_value
                        result = both_targets if use_intersection else 0
                        for argument in arguments:
                            child = prove_mask(argument, desired_value)
                            if use_intersection:
                                result &= child
                                if result == 0:
                                    break
                            else:
                                result |= child
                                if result == both_targets:
                                    break
                    elif operator == "Implies" and len(arguments) == 2:
                        antecedent, consequent = arguments
                        if desired_value:
                            result = prove_mask(antecedent, False)
                            if result != both_targets:
                                result |= prove_mask(consequent, True)
                        else:
                            result = prove_mask(antecedent, True)
                            if result:
                                result &= prove_mask(consequent, False)
                    else:
                        result = 0

                proof_cache[cache_key] = result
                return result

            return prove_mask(expression, True) == both_targets

        def nominal_formula_at_anchor(expression, nominal_index, values):
            """Evaluate the monitor trace lazily without SymPy substitution."""
            if expression is True or expression == True:
                return True
            if expression is False or expression == False:
                return False
            if bool(getattr(expression, "is_Symbol", False)):
                variable = str(expression)
                if variable in values:
                    return values[variable]
                nominal_cache = getattr(
                    self, "_nominal_proposition_boolean_cache", None
                )
                if nominal_cache is None:
                    nominal_cache = self._nominal_proposition_boolean_cache = {}
                nominal_key = (
                    str(proposition.source_rule),
                    variable,
                    int(nominal_index),
                )
                if nominal_key in nominal_cache:
                    values[variable] = nominal_cache[nominal_key]
                    return values[variable]
                sequence = nominal_sequences[variable]
                if not 0 <= nominal_index < len(sequence):
                    nominal_cache[nominal_key] = None
                    return None
                try:
                    value = float(sequence[nominal_index])
                except (TypeError, ValueError):
                    nominal_cache[nominal_key] = None
                    return None
                if math.isnan(value):
                    nominal_cache[nominal_key] = None
                    return None
                values[variable] = value >= 0.0
                nominal_cache[nominal_key] = values[variable]
                return values[variable]

            arguments = tuple(getattr(expression, "args", ()))
            operator = type(expression).__name__
            if operator == "Not" and len(arguments) == 1:
                value = nominal_formula_at_anchor(
                    arguments[0], nominal_index, values
                )
                return None if value is None else not value
            if operator == "And":
                has_unknown = False
                for argument in arguments:
                    value = nominal_formula_at_anchor(
                        argument, nominal_index, values
                    )
                    if value is False:
                        return False
                    has_unknown = has_unknown or value is None
                return None if has_unknown else True
            if operator == "Or":
                has_unknown = False
                for argument in arguments:
                    value = nominal_formula_at_anchor(
                        argument, nominal_index, values
                    )
                    if value is True:
                        return True
                    has_unknown = has_unknown or value is None
                return None if has_unknown else False
            if operator == "Implies" and len(arguments) == 2:
                antecedent = nominal_formula_at_anchor(
                    arguments[0], nominal_index, values
                )
                if antecedent is False:
                    return True
                consequent = nominal_formula_at_anchor(
                    arguments[1], nominal_index, values
                )
                if consequent is True:
                    return True
                if antecedent is True and consequent is False:
                    return False
                return None
            return None

        def nominal_formula_true_mask(
            expression, first_index, count, target_value
        ):
            """Evaluate the fixed monitor trace with cached integer bitmasks."""
            all_mask = (1 << int(count)) - 1
            bitmask_cache = getattr(
                self, "_nominal_proposition_bitmask_cache", None
            )
            if bitmask_cache is None:
                bitmask_cache = self._nominal_proposition_bitmask_cache = {}

            def evaluate(node):
                if node is True or node == True:
                    return all_mask, 0
                if node is False or node == False:
                    return 0, all_mask
                if bool(getattr(node, "is_Symbol", False)):
                    variable = str(node)
                    if variable == target_variable:
                        return (
                            (all_mask, 0)
                            if target_value
                            else (0, all_mask)
                        )
                    cache_key = (
                        str(proposition.source_rule),
                        variable,
                        int(first_index),
                        int(count),
                    )
                    cached = bitmask_cache.get(cache_key)
                    if cached is not None:
                        return cached
                    true_mask = 0
                    false_mask = 0
                    sequence = nominal_sequences[variable]
                    for position in range(int(count)):
                        sequence_index = int(first_index) + position
                        if not 0 <= sequence_index < len(sequence):
                            continue
                        try:
                            value = float(sequence[sequence_index])
                        except (TypeError, ValueError):
                            continue
                        if math.isnan(value):
                            continue
                        if value >= 0.0:
                            true_mask |= 1 << position
                        else:
                            false_mask |= 1 << position
                    result = (true_mask, false_mask)
                    bitmask_cache[cache_key] = result
                    return result

                arguments = tuple(getattr(node, "args", ()))
                operator = type(node).__name__
                if operator == "Not" and len(arguments) == 1:
                    true_mask, false_mask = evaluate(arguments[0])
                    return false_mask, true_mask
                if operator == "And":
                    true_mask = all_mask
                    false_mask = 0
                    for argument in arguments:
                        child_true, child_false = evaluate(argument)
                        true_mask &= child_true
                        false_mask |= child_false
                    return true_mask, false_mask
                if operator == "Or":
                    true_mask = 0
                    false_mask = all_mask
                    for argument in arguments:
                        child_true, child_false = evaluate(argument)
                        true_mask |= child_true
                        false_mask &= child_false
                    return true_mask, false_mask
                if operator == "Implies" and len(arguments) == 2:
                    antecedent_true, antecedent_false = evaluate(arguments[0])
                    consequent_true, consequent_false = evaluate(arguments[1])
                    return (
                        antecedent_false | consequent_true,
                        antecedent_true & consequent_false,
                    )
                return 0, 0

            true_mask, _ = evaluate(expression)
            return true_mask

        # ``sat_formula_sep`` is a pointwise Boolean abstraction only when its
        # proposition traces reproduce a false rule anchor.  The legacy TV
        # calculation combines proposition transition times and can report a
        # finite TV even though this Boolean formula is true at every frame
        # (notably for some merge scenarios where ``in_front_of`` becomes
        # false before ``in_same_lane`` becomes true).  In that situation a
        # per-anchor sibling proof is not aligned with the monitor's TV
        # semantics and must not delete constraints.  Falling back to the
        # legacy all-anchor expansion is conservative and rule-agnostic.
        alignment_cache = getattr(
            self, "_pointwise_formula_alignment_cache", None
        )
        if alignment_cache is None:
            alignment_cache = self._pointwise_formula_alignment_cache = {}
        monitor_delay = int(self.rule_monitor.future_time_step)
        first_evaluation_anchor = int(trajectory_start) + monitor_delay
        last_evaluation_anchor = int(trajectory_end) + monitor_delay
        alignment_key = (
            str(proposition.source_rule),
            str(formula),
            int(first_evaluation_anchor),
            int(last_evaluation_anchor),
        )
        pointwise_aligned = alignment_cache.get(alignment_key)
        if pointwise_aligned is None:
            pointwise_aligned = any(
                nominal_formula_at_anchor(
                    formula,
                    int(source_anchor) - monitor_start,
                    {},
                )
                is False
                for source_anchor in range(
                    first_evaluation_anchor,
                    last_evaluation_anchor + 1,
                )
            )
            alignment_cache[alignment_key] = bool(pointwise_aligned)
        if not pointwise_aligned:
            return None

        active_anchors = []
        filtered_anchors = []
        unknown_anchors = []
        anchor_evaluations = []
        nominal_both_true_by_anchor = {}
        anchor_count = last_evaluation_anchor - first_evaluation_anchor + 1
        first_nominal_index = first_evaluation_anchor - monitor_start
        nominal_true_masks = [
            nominal_formula_true_mask(
                formula,
                first_nominal_index,
                anchor_count,
                target_value,
            )
            for target_value in target_values
        ]
        nominal_true_mask = nominal_true_masks[0] & nominal_true_masks[1]
        if nominal_true_mask == 0:
            # No anchor passes even the inexpensive nominal two-cofactor
            # guard, so the reachable-set proof cannot remove a constraint.
            # Return the closed-form all-anchor expansion immediately instead
            # of allocating per-anchor diagnostics and semantic queries.
            self._last_implication_anchor_debug = {
                "proposition": proposition.name,
                "active_source_anchors": "all",
                "filtered_source_anchors": [],
                "unknown_source_anchors": [],
                "anchor_evaluations": [],
                "formula": str(formula),
                "reason": "empty_nominal_two_cofactor_mask",
            }
            if os.environ.get("CRREPAIR_VP_FORMULA_DEBUG"):
                print(
                    "COMPLETE_FORMULA_ANCHOR_SUMMARY",
                    proposition.source_rule,
                    proposition.name,
                    proposition.alphabet,
                    "all",
                    [],
                    flush=True,
                )
            formula_anchor_cache[formula_anchor_cache_key] = None
            return None
        for position, source_anchor in enumerate(range(
            first_evaluation_anchor, last_evaluation_anchor + 1
        )):
            nominal_both_true_by_anchor[source_anchor] = bool(
                nominal_true_mask & (1 << position)
            )

        # Prove complete contiguous runs in one operation.  This is a
        # sufficient-only optimization: an unknown span is evaluated exactly
        # anchor by anchor below, so filtering semantics do not change.
        span_proven_true = set()
        run_start = None
        nominal_true_runs = []
        for source_anchor in range(
            first_evaluation_anchor, last_evaluation_anchor + 2
        ):
            is_true = nominal_both_true_by_anchor.get(source_anchor, False)
            if is_true and run_start is None:
                run_start = source_anchor
            elif not is_true and run_start is not None:
                nominal_true_runs.append(tuple(range(run_start, source_anchor)))
                run_start = None
        for source_anchors in nominal_true_runs:
            if len(source_anchors) < 2:
                continue
            span_proven = prove_formula_for_unknown_target(
                formula,
                lambda node: estimate_at_anchor_span(node, source_anchors),
            )
            if span_proven:
                span_proven_true.update(source_anchors)

        for source_anchor in range(
            first_evaluation_anchor, last_evaluation_anchor + 1
        ):
            # Pastified proposition sequences are evaluated on delayed monitor
            # anchors.  Temporal leaf offsets later map these anchors back to
            # trajectory frames, so the delay belongs in the anchor range and
            # must not be added again during leaf expansion.
            nominal_both_true = nominal_both_true_by_anchor[source_anchor]
            estimated_domains = {}
            # Dropping an anchor requires both nominal cofactors and both
            # reachable-set cofactors to be true.  If the inexpensive nominal
            # guard is already false, semantic estimation cannot change the
            # keep/drop decision and is skipped entirely.
            formula_domain = UNKNOWN_DOMAIN
            if source_anchor in span_proven_true:
                formula_domain = TRUE_DOMAIN
            elif nominal_both_true:
                def estimate_domain_with_diagnostics(node):
                    """Return the proof domain unchanged and record diagnostics."""
                    variable = str(node.alphabet).lstrip("~")
                    domain = estimate_at_anchor(node, source_anchor)
                    estimated_domains[variable] = tuple(sorted(domain))
                    return domain

                formula_proven = prove_formula_for_unknown_target(
                    formula,
                    estimate_domain_with_diagnostics,
                )
                formula_domain = (
                    TRUE_DOMAIN if formula_proven else UNKNOWN_DOMAIN
                )
                if any(
                    tuple(domain) == tuple(sorted(UNKNOWN_DOMAIN))
                    for domain in estimated_domains.values()
                ):
                    unknown_anchors.append(source_anchor)
            target_relevant = not (
                formula_domain == TRUE_DOMAIN and nominal_both_true
            )
            anchor_evaluations.append(
                {
                    "source_anchor": source_anchor,
                    "target_relevant": target_relevant,
                    "formula_domain": tuple(sorted(formula_domain)),
                    "nominal_both_true": nominal_both_true,
                    "target_values_tested": target_values,
                    "estimated_domains": estimated_domains,
                }
            )

            # Only a certified-true complete rule permits dropping the
            # constraint.  False and unknown anchors remain active.
            if target_relevant:
                active_anchors.append(source_anchor)
            else:
                filtered_anchors.append(source_anchor)

        self._last_implication_anchor_debug = {
            "proposition": proposition.name,
            "active_source_anchors": active_anchors,
            "filtered_source_anchors": filtered_anchors,
            "unknown_source_anchors": unknown_anchors,
            "anchor_evaluations": anchor_evaluations,
            "formula": str(formula),
        }
        if os.environ.get("CRREPAIR_VP_FORMULA_DEBUG"):
            print(
                "COMPLETE_FORMULA_ANCHOR_SUMMARY",
                proposition.source_rule,
                proposition.name,
                proposition.alphabet,
                active_anchors,
                filtered_anchors,
                flush=True,
            )
            for evaluation in anchor_evaluations:
                print(
                    "COMPLETE_FORMULA_ANCHOR_DETAIL",
                    evaluation,
                    flush=True,
                )
        if not filtered_anchors:
            # Keep the established closed-form all-anchor expansion when the
            # complete-formula analysis did not remove anything.  Besides avoiding
            # extra work, this preserves the monitor's finite-trace delay.
            formula_anchor_cache[formula_anchor_cache_key] = None
            return None
        formula_anchor_cache[formula_anchor_cache_key] = active_anchors
        return active_anchors

    def _temporal_constraint_steps(self, all_states, propositions=None):
        """Map each selected proposition to its VP leaf-predicate frames."""
        start = time.perf_counter()
        trajectory_start = int(all_states[0].time_step)
        trajectory_end = int(all_states[-1].time_step)
        planning_start = int(self._tc) + 1
        dt = float(self.config.scenario.dt)
        future_time_step = int(self.rule_monitor.future_time_step)
        propositions = (
            self._constraint_propositions()
            if propositions is None
            else propositions
        )
        propositions = tuple(propositions or ())
        model_key = tuple(sorted(str(item) for item in (self._model or ())))
        cache_key = (
            getattr(self, "_vp_repair_mode", "deceleration"),
            model_key,
            tuple(id(prop) for prop in propositions),
            trajectory_start,
            trajectory_end,
            planning_start,
            dt,
            future_time_step,
        )
        cache = getattr(self, "_temporal_constraint_steps_cache", None)
        if cache is None:
            cache = {}
            self._temporal_constraint_steps_cache = cache
        cached = cache.get(cache_key)
        if cached is not None:
            active_steps, diagnostics = cached
            self._last_temporal_expansion_time = time.perf_counter() - start
            self._last_temporal_expansion_debug = diagnostics
            return active_steps

        active_steps = {}
        diagnostics = []
        once_mode = self._once_time_mode()
        once_plans = (
            self._estimate_once_time_groups(all_states, propositions)
            if once_mode in {"estimate_hj", "estimate_or"}
            and getattr(self, "_model", None) is not None
            else {}
        )
        self._once_time_plans = once_plans
        once_choice = getattr(self, "_once_time_choice", None)
        if once_choice is None:
            once_choice = self._once_time_choice = {}
        complete_formula_anchor_cache = {}
        for prop in propositions:
            direct_once_interval = getattr(prop, "vp_once_interval", None)
            if (
                once_mode == "estimate_or_sat"
                and getattr(prop, "vp_once_obligation", False)
                and direct_once_interval is not None
            ):
                window_start, end_step = direct_once_interval
                interval = TemporalConstraintSteps(
                    frozenset(range(window_start, end_step + 1))
                )
                active_steps[id(prop)] = interval
                diagnostics.append(
                    {
                        "proposition": prop.name,
                        "operators": ("once", "historically"),
                        "active_start": interval.start,
                        "active_end": interval.end,
                        "active_count": interval.count,
                        "once_time_mode": once_mode,
                        "selected_windows": (tuple(direct_once_interval),),
                        "decomposition_group": getattr(
                            prop, "vp_once_group", None
                        ),
                        "atomic_once_obligation": True,
                    }
                )
                continue
            group = getattr(prop, "vp_decomposition_group", None)
            forced_window = getattr(
                self, "_active_sat_once_intervals", {}
            ).get(group)
            if once_mode == "estimate_or_sat" and forced_window is not None:
                window_start, end_step = forced_window
                interval = TemporalConstraintSteps(
                    frozenset(range(window_start, end_step + 1))
                )
                active_steps[id(prop)] = interval
                diagnostics.append(
                    {
                        "proposition": prop.name,
                        "operators": ("once", "historically"),
                        "active_start": interval.start,
                        "active_end": interval.end,
                        "active_count": interval.count,
                        "once_time_mode": once_mode,
                        "selected_windows": (forced_window,),
                        "decomposition_group": group,
                    }
                )
                continue
            plan = once_plans.get(group)
            if plan is not None:
                candidates = plan["candidates"]
                if not candidates:
                    raise UnsupportedVPCandidateError(
                        "Predicate estimate proves that no complete historical "
                        f"once interval can satisfy {group}."
                    )
                if once_mode == "estimate_hj":
                    steps = {
                        step
                        for window_start, end_step in candidates
                        for step in range(window_start, end_step + 1)
                    }
                    selected_windows = candidates
                else:
                    choice = min(int(once_choice.get(group, 0)), len(candidates) - 1)
                    once_choice[group] = choice
                    window_start, end_step = candidates[choice]
                    steps = set(range(window_start, end_step + 1))
                    selected_windows = ((window_start, end_step),)
                interval = TemporalConstraintSteps(frozenset(steps))
                active_steps[id(prop)] = interval
                diagnostics.append(
                    {
                        "proposition": prop.name,
                        "operators": ("once", "historically"),
                        "active_start": interval.start,
                        "active_end": interval.end,
                        "active_count": interval.count,
                        "once_time_mode": once_mode,
                        "possible_end_time_count": len(candidates),
                        "rejected_end_time_count": len(plan["rejected_end_steps"]),
                        "selected_windows": selected_windows,
                        "decomposition_group": group,
                    }
                )
                continue
            anchor_key = (
                str(prop.source_rule),
                str(prop.alphabet),
            )
            if anchor_key not in complete_formula_anchor_cache:
                complete_formula_anchor_cache[anchor_key] = (
                    self._implication_active_source_anchors(
                        proposition=prop,
                        trajectory_start=trajectory_start,
                        trajectory_end=trajectory_end,
                    )
                )
            source_anchors = complete_formula_anchor_cache[anchor_key]
            if source_anchors is None:
                interval, expansion, pair_count = constraint_time_interval(
                    expression=prop.name,
                    dt=dt,
                    trajectory_start=trajectory_start,
                    planning_start=planning_start,
                    trajectory_end=trajectory_end,
                    future_time_step=future_time_step,
                )
            else:
                interval, expansion, pair_count = constraint_steps_for_anchors(
                    expression=prop.name,
                    dt=dt,
                    source_anchors=source_anchors,
                    planning_start=planning_start,
                    trajectory_end=trajectory_end,
                    # These anchors come from the already-pastified monitor
                    # sequences, hence they are delayed evaluation anchors.
                    # Applying ``future_time_step`` again would shift the leaf
                    # window twice (e.g. evaluation anchor 9 for once[0,1]
                    # must constrain frames 4..9, not 9..14 for dt=0.2).
                    future_time_step=0,
                )
                # Anchor-wise Boolean simplification can leave disjoint leaf
                # intervals.  ``outside conflict`` is represented by the
                # before-region upper bound in deceleration and by the
                # after-region lower bound in acceleration.  Since trajectory
                # progress is monotone, those bounds have a corresponding
                # causal closure: a later upper bound also holds at every
                # earlier planning frame, while an earlier lower bound also
                # holds at every later frame.  Closing only the LP leaf steps
                # keeps the formula/estimate filter phase independent and
                # avoids an infeasible leave-and-return schedule.
                if (
                    interval.count
                    and proposition_constraint_kind(prop)
                    == VPConstraintKind.OUTSIDE_EGO_CONFLICT
                ):
                    mode = getattr(self, "_vp_repair_mode", "deceleration")
                    if mode == "acceleration":
                        closed_steps = range(interval.start, trajectory_end + 1)
                    elif mode == "deceleration":
                        closed_steps = range(planning_start, interval.end + 1)
                    else:
                        # Bridge controls may decelerate and later accelerate,
                        # so neither one-sided causal closure is valid.  Keep
                        # exactly the temporal leaf frames derived above.
                        closed_steps = interval.steps
                    interval = TemporalConstraintSteps(frozenset(closed_steps))
            active_steps[id(prop)] = interval
            diagnostics.append(
                {
                    "proposition": prop.name,
                    "operators": expansion.operators,
                    "leaf_expression": expansion.leaf_expression,
                    "offsets": expansion.offsets,
                    "active_start": interval.start,
                    "active_end": interval.end,
                    "active_count": interval.count,
                    "represented_anchor_offset_pairs": pair_count,
                    "implication_aware": source_anchors is not None,
                    "source_anchor_count": (
                        len(source_anchors) if source_anchors is not None else None
                    ),
                    "universalized": any(
                        operator in {"once", "eventually"}
                        for operator in expansion.operators
                    ),
                }
            )
        self._last_temporal_expansion_time = time.perf_counter() - start
        self._last_temporal_expansion_debug = diagnostics
        cache[cache_key] = (active_steps, diagnostics)
        return active_steps

    def _extract_interstate_constraints_manually(
        self,
        all_states: List[CustomState],
        lanelet_clcs: CurvilinearCoordinateSystem,
        trajectory_clcs: CurvilinearCoordinateSystem = None,
    ):
        """Build VP bounds directly from selected traffic-rule propositions."""
        start_idx = int(self._tc - all_states[0].time_step)
        horizon = len(all_states) - start_idx - 1
        if horizon <= 0:
            raise RuntimeError("No horizon available after tv for VP repair.")

        lane_start = lanelet_clcs.convert_to_curvilinear_coords(
            float(all_states[0].position[0]),
            float(all_states[0].position[1]),
        )[0]
        lane_end = lanelet_clcs.convert_to_curvilinear_coords(
            float(all_states[-1].position[0]),
            float(all_states[-1].position[1]),
        )[0]

        s_min = np.ones(horizon) * min(lane_start, lane_end)
        s_max = np.ones(horizon) * max(lane_start, lane_end)
        if getattr(self, "_vp_repair_mode", "deceleration") == "acceleration":
            # The acceleration CLCS may extend beyond the recorded trajectory.
            # Its original lane progress is not a physical planning bound.
            s_max[:] = math.inf
        v_min = np.zeros(horizon)
        v_max = np.ones(horizon) * math.inf
        # RG2's ``not brakes_abruptly`` literal is temporal: the acceleration
        # lower bound belongs only to the leaf frames selected below.  Bridge
        # repair may legitimately brake harder after those frames in order to
        # reconnect to its fixed terminal state, so it must not tighten the
        # vehicle's global physical acceleration limit.
        self._vp_step_acceleration_lower_constraints = {}
        self._rg1_safe_distance_lane_constraints = {}
        self._last_rg1_safe_distance_linearization_debug = []
        repair_mode = getattr(self, "_vp_repair_mode", "deceleration")
        bridge_boxes = None
        if repair_mode == "bridge":
            if trajectory_clcs is None:
                raise RuntimeError(
                    "Bridge RG constraints require the trajectory CLCS for "
                    "forward/backward velocity bounds."
                )
            bridge_boxes = self._get_bridge_reachability_boxes(
                all_states,
                trajectory_clcs,
                float(self.config.scenario.dt),
            )

        def append_safe_distance_linearization(
            index,
            time_step,
            lane_cap_at_velocity_upper,
            velocity_lower,
            velocity_upper,
            follow_deceleration,
            reaction_time,
        ):
            if repair_mode == "bridge":
                segment_width = float(
                    os.environ.get(
                        "CRREPAIR_VP_SAFE_DISTANCE_SEGMENT_WIDTH", "1.0"
                    )
                )
                constraints = safe_distance_piecewise_secant_constraints(
                    lane_cap_at_velocity_upper,
                    velocity_lower,
                    velocity_upper,
                    follow_deceleration,
                    reaction_time,
                    max_segment_width=segment_width,
                )
            else:
                coefficient = safe_distance_secant_velocity_coefficient(
                    0.0,
                    velocity_upper,
                    follow_deceleration,
                    reaction_time,
                )
                constraints = [
                    (
                        float(lane_cap_at_velocity_upper),
                        float(velocity_upper),
                        float(coefficient),
                    )
                ]
            self._rg1_safe_distance_lane_constraints.setdefault(
                index, []
            ).extend(constraints)
            self._last_rg1_safe_distance_linearization_debug.append(
                {
                    "time_step": int(time_step),
                    "velocity_lower": float(velocity_lower),
                    "velocity_upper": float(velocity_upper),
                    "segment_count": len(constraints),
                    "coefficient_lower": float(constraints[0][2]),
                    "coefficient_upper": float(constraints[-1][2]),
                    "lane_cap_at_velocity_upper": float(
                        lane_cap_at_velocity_upper
                    ),
                }
            )
        speed_limits = self._extract_speed_limit_values() 
        if self._once_time_mode() == "legacy":
            constraint_propositions = self._sel_prop
            temporal_steps = self._temporal_constraint_steps(all_states)
        else:
            constraint_propositions = self._constraint_propositions()
            try:
                temporal_steps = self._temporal_constraint_steps(
                    all_states, propositions=constraint_propositions
                )
            except TypeError as exc:
                # Compatibility for lightweight test/extension shims which
                # still implement the pre-obligation one-argument callback.
                if "propositions" not in str(exc):
                    raise
                temporal_steps = self._temporal_constraint_steps(all_states)

        final_time_step = all_states[-1].time_step
        for time_step in range(int(self._tc) + 1, final_time_step + 1):
            idx = time_step - int(self._tc) - 1
            follow_velocity = all_states[time_step - all_states[0].time_step].velocity
            safe_distance_velocity_lower = 0.0
            safe_distance_velocity_upper = float(follow_velocity)
            if bridge_boxes is not None:
                bridge_state_index = time_step - int(all_states[0].time_step)
                safe_distance_velocity_lower = max(
                    0.0,
                    float(
                        bridge_boxes.intersection_lower[
                            bridge_state_index, 1
                        ]
                    ),
                )
                safe_distance_velocity_upper = float(
                    bridge_boxes.intersection_upper[bridge_state_index, 1]
                )
                if (
                    not math.isfinite(safe_distance_velocity_upper)
                    or safe_distance_velocity_lower
                    > safe_distance_velocity_upper
                ):
                    raise RuntimeError(
                        "Empty/non-finite bridge velocity interval for RG1 at "
                        f"time_step={time_step}: "
                        f"[{safe_distance_velocity_lower}, "
                        f"{safe_distance_velocity_upper}]"
                    )
            safe_distance_evaluation_velocity = (
                safe_distance_velocity_upper
                if repair_mode == "bridge"
                else follow_velocity
            )
            v_max_list = []
            s_max_list = []
            s_min_list = []

            for prop in constraint_propositions:
                if not temporal_steps[id(prop)].contains(time_step):
                    continue
                if "distance" in prop.name:
                    rg1_lead_ids = self._rg1_safe_distance_lead_ids(time_step)
                    if rg1_lead_ids is None:
                        # Preserve the existing code path exactly for every
                        # non-RG1 rule and for RG1 with a valid selected lead.
                        s_up, v_up = self._constraint_keep_safe_distance(
                            world=self.rule_monitor.world,
                            lanelet_clcs=lanelet_clcs,
                            time_step=time_step,
                            lead_id=self.rule_monitor.other_id,
                            follow_id=self.ego_vehicle.obstacle_id,
                            follow_velocity=safe_distance_evaluation_velocity,
                        )
                    else:
                        safe_distance_bounds = [
                            self._constraint_keep_safe_distance(
                                world=self.rule_monitor.world,
                                lanelet_clcs=lanelet_clcs,
                                time_step=time_step,
                                lead_id=lead_id,
                                follow_id=self.ego_vehicle.obstacle_id,
                                follow_velocity=safe_distance_evaluation_velocity,
                            )
                            for lead_id in rg1_lead_ids
                        ]
                        finite_bounds = [
                            (s_bound, v_bound)
                            for s_bound, v_bound in safe_distance_bounds
                            if math.isfinite(s_bound)
                        ]
                        if finite_bounds:
                            s_up, v_up = min(
                                finite_bounds, key=lambda bound: bound[0]
                            )
                        else:
                            s_up, v_up = math.inf, math.inf
                    if (
                        repair_mode in {"deceleration", "bridge"}
                        and math.isfinite(s_up)
                        and math.isfinite(v_up)
                    ):
                        follow_vehicle = self.rule_monitor.world.vehicle_by_id(
                            self.ego_vehicle.obstacle_id
                        )
                        follow_deceleration = abs(
                            float(follow_vehicle.vehicle_param.get("a_min"))
                        )
                        reaction_time = float(
                            follow_vehicle.vehicle_param.get("t_react")
                        )
                        linearization_velocity_lower = (
                            safe_distance_velocity_lower
                            if repair_mode == "bridge"
                            else 0.0
                        )
                        append_safe_distance_linearization(
                            idx,
                            time_step,
                            float(s_up),
                            linearization_velocity_lower,
                            float(v_up),
                            follow_deceleration,
                            reaction_time,
                        )
                    else:
                        s_max_list.append(s_up)
                    v_max_list.append(v_up)
                elif "lane" in prop.name and "same" in prop.name:
                    if prop.alphabet.startswith("~"):
                        s_low, s_up = self._constraint_not_in_same_lane(
                            proposition=prop,
                            lanelet_clcs=lanelet_clcs,
                            time_step=time_step,
                            other_id=self.rule_monitor.other_id,
                        )
                        if s_low is None or s_up is None:
                            raise RuntimeError(
                                "Infeasible negative lane constraint at time "
                                f"step {time_step} with prop {prop.name}."
                            )
                        s_min_list.append(s_low)
                        s_max_list.append(s_up)
                        # ``not in_same_lane`` is itself a complete RG1
                        # disjunct.  The positive same-lane branch below also
                        # enforces safe distance, but doing that here would
                        # silently turn ``~c`` into ``~c and a``.
                        v_max_list.append(follow_velocity)
                        continue
                    else:
                        s_low, s_up = self._constraint_in_same_lane(
                            world=self.rule_monitor.world,
                            lanelet_clcs=lanelet_clcs,
                            time_step=time_step,
                            other_id=self.rule_monitor.other_id,
                            ego_id=self.ego_vehicle.obstacle_id,
                            t_c=int(self._tc),
                            t_f=final_time_step,
                        )
                    if s_low is None or s_up is None:
                        raise RuntimeError(
                            f"Infeasible lane constraint at time step {time_step} with prop {prop.name}."
                        )
                    s_up_safe, v_up_safe = self._constraint_keep_safe_distance(
                        world=self.rule_monitor.world,
                        lanelet_clcs=lanelet_clcs,
                        time_step=time_step,
                        lead_id=self.rule_monitor.other_id,
                        follow_id=self.ego_vehicle.obstacle_id,
                        follow_velocity=safe_distance_evaluation_velocity,
                    )
                    s_min_list.append(s_low)
                    if (
                        repair_mode == "bridge"
                        and math.isfinite(s_up_safe)
                        and math.isfinite(v_up_safe)
                    ):
                        follow_vehicle = self.rule_monitor.world.vehicle_by_id(
                            self.ego_vehicle.obstacle_id
                        )
                        follow_deceleration = abs(
                            float(follow_vehicle.vehicle_param.get("a_min"))
                        )
                        reaction_time = float(
                            follow_vehicle.vehicle_param.get("t_react")
                        )
                        append_safe_distance_linearization(
                            idx,
                            time_step,
                            float(s_up_safe),
                            safe_distance_velocity_lower,
                            float(v_up_safe),
                            follow_deceleration,
                            reaction_time,
                        )
                        s_max_list.append(s_up)
                    else:
                        s_max_list.append(min(s_up, s_up_safe))
                    v_max_list.append(v_up_safe)
                elif "lane" in prop.name and "speed" in prop.name and speed_limits["lane"] is not None:
                    v_max_list.append(speed_limits["lane"] - 0.01)
                elif "type" in prop.name and "speed" in prop.name and speed_limits["type"] is not None:
                    v_max_list.append(speed_limits["type"] - 0.01)
                elif "fov" in prop.name and "speed" in prop.name and speed_limits["fov"] is not None:
                    v_max_list.append(speed_limits["fov"] - 0.01)
                elif "brake" in prop.name and "speed" in prop.name and speed_limits["brake"] is not None:
                    v_max_list.append(speed_limits["brake"] - 0.01)
                elif "brakes_abruptly" in prop.name:
                    acceleration_lower = self._constraint_not_break_abruptly(
                        prop,
                        apply_globally=(
                            getattr(self, "_vp_repair_mode", "deceleration")
                            != "bridge"
                        ),
                    )
                    if acceleration_lower is not None:
                        existing_lower = (
                            self._vp_step_acceleration_lower_constraints.get(
                                idx, -math.inf
                            )
                        )
                        self._vp_step_acceleration_lower_constraints[idx] = max(
                            float(existing_lower), float(acceleration_lower)
                        )
                else:
                    if self._reject_unsupported_vp_candidates():
                        raise UnsupportedVPCandidateError(
                            "Unsupported RG predicate has no VP constraint: "
                            f"{prop.name} ({prop.alphabet})."
                        )
                    raise RuntimeError(
                        "Unsupported RG predicate has no VP constraint: "
                        f"{prop.name} ({prop.alphabet})."
                    )
                if (
                    getattr(self, "_vp_repair_mode", "deceleration")
                    == "deceleration"
                ):
                    v_max_list.append(follow_velocity)
                # print('v_max candidates at time step {}: {}'.format(time_step, v_max_list))

            v_max[idx] = min(v_max_list) if v_max_list else math.inf
            s_max[idx] = min(s_max_list) if s_max_list else s_max[idx]
            s_min[idx] = max(s_min_list) if s_min_list else s_min[idx]

        return s_min, s_max, v_min, v_max

    def _constraint_not_break_abruptly(self, prop, apply_globally=True):
        for predicate in prop.children:
            if "abrupt" not in getattr(predicate, "base_name", ""):
                continue
            a_abrupt = predicate.evaluator.config.get("a_abrupt")
            if a_abrupt is None:
                continue
            qp_veh_config = self.config.vehicle.qp_veh_config
            # The monitor uses a strict sign for brakes_abruptly.  A
            # solution exactly at a_abrupt has zero robustness and is not
            # compliant, so retain the same small physical-unit margin as the
            # SMT/manual constraint implementation.
            strict_margin = 1.0e-2
            acceleration_lower = max(
                qp_veh_config.a_lon_min,
                float(a_abrupt) + strict_margin,
            )
            if apply_globally:
                qp_veh_config.a_lon_min = acceleration_lower
            return acceleration_lower
        return None

    def _extract_intersection_constraints_manually(
        self,
        all_states: List[CustomState],
        lanelet_clcs: CurvilinearCoordinateSystem,
        trajectory_clcs: CurvilinearCoordinateSystem,
        cl_trajectory_before: List[np.ndarray],
        ref_path: np.ndarray,
    ):
        if not any(
            rule in self.config.repair.rules
            for rule in ("R_IN1", "R_IN3", "R_IN3_hand_draft", "R_IN4", "R_IN5")
        ):
            raise NotImplementedError(
                "Intersection VP constraints currently support R_IN1, R_IN3, "
                "R_IN3_hand_draft, R_IN4 and R_IN5 only."
            )

        start_idx = int(self._tc - all_states[0].time_step)
        horizon = len(all_states) - start_idx - 1
        if horizon <= 0:
            raise RuntimeError("No horizon available after tc for IN-series VP repair.")

        lane_start = cl_trajectory_before[0][0]
        lane_end = cl_trajectory_before[-1][0]
        # Semantic lower bounds are installed directly in trajectory progress.
        # Keep the base lane-coordinate lower side unbounded so a round trip
        # through two CLCSs cannot move it above the first reachable state.
        s_min = np.full(horizon, -math.inf)
        s_max = np.ones(horizon) * max(lane_start, lane_end)
        if getattr(self, "_vp_repair_mode", "deceleration") in {
            "acceleration",
            "bridge",
        }:
            # The recorded violating trajectory may stop inside the conflict
            # area, and round-tripping its endpoint through the lane CLCS can
            # alias to an earlier branch.  Acceleration and bridge modes use
            # trajectory-coordinate caps below instead.
            s_max[:] = math.inf
        v_min = np.zeros(horizon)
        v_max = np.ones(horizon) * math.inf

        ct_s_min = trajectory_clcs.convert_to_curvilinear_coords(
            float(ref_path[0][0]),
            float(ref_path[0][1]),
        )[0]
        ct_s_max = trajectory_clcs.convert_to_curvilinear_coords(
            float(ref_path[-1][0]),
            float(ref_path[-1][1]),
        )[0]
        if getattr(self, "_vp_repair_mode", "deceleration") in {
            "acceleration",
            "bridge",
        }:
            ct_s_max = float(trajectory_clcs.length())
        trajectory_s_min_cap = np.zeros(horizon)
        trajectory_s_max_cap = np.ones(horizon) * ct_s_max
        first_plan_state = all_states[min(start_idx + 1, len(all_states) - 1)]
        first_plan_s_trajectory = trajectory_clcs.convert_to_curvilinear_coords(
            float(first_plan_state.position[0]),
            float(first_plan_state.position[1]),
        )[0]

        wheelbase = self._get_planner_wheelbase()
        final_time_step = all_states[-1].time_step
        if self._once_time_mode() == "legacy":
            constraint_propositions = self._sel_prop
            temporal_steps = self._temporal_constraint_steps(all_states)
        else:
            constraint_propositions = self._constraint_propositions()
            temporal_steps = self._temporal_constraint_steps(
                all_states, propositions=constraint_propositions
            )
        self._last_extraction_debug = []
        bridge_boxes = None
        bridge_reference_s = None
        bridge_conflict_branches = {}
        if getattr(self, "_vp_repair_mode", "deceleration") == "bridge":
            bridge_boxes = self._get_bridge_reachability_boxes(
                all_states,
                trajectory_clcs,
                float(self.config.scenario.dt),
            )
            bridge_reference_s = np.asarray(
                [
                    trajectory_clcs.convert_to_curvilinear_coords(
                        float(state.position[0]), float(state.position[1])
                    )[0]
                    for state in all_states
                ],
                dtype=float,
            )
        selected_constraint_kinds = {
            proposition_constraint_kind(prop) for prop in constraint_propositions
        }
        in1_trajectory_stop_cap = None
        if VPConstraintKind.STOP_LINE_UPPER in selected_constraint_kinds:
            in1_trajectory_stop_cap = self._constraint_stop_line_on_trajectory(
                self.rule_monitor.world,
                self.rule_monitor.world.vehicle_by_id(self.config.repair.ego_id),
                ref_path,
                trajectory_clcs,
            )
        conflict_trajectory_interval = None
        if any(
            rule in self.config.repair.rules
            for rule in ("R_IN3", "R_IN3_hand_draft", "R_IN4", "R_IN5")
        ):
            conflict_trajectory_interval = (
                self._get_intersection_conflict_trajectory_interval(
                    lanelet_clcs=lanelet_clcs,
                    trajectory_clcs=trajectory_clcs,
                    ref_path=ref_path,
                    wheelbase=wheelbase,
                )
            )

        self._validate_intersection_candidate_support(
            temporal_steps=temporal_steps,
            conflict_trajectory_interval=conflict_trajectory_interval,
        )

        for prop in constraint_propositions:
            prop_debug_recorded = False
            for time_step in range(int(self._tc) + 1, final_time_step + 1):
                if not temporal_steps[id(prop)].contains(time_step):
                    continue
                idx = time_step - int(self._tc) - 1
                constraint_kind = proposition_constraint_kind(prop)
                if constraint_kind == VPConstraintKind.STOP_LINE_UPPER:
                    forced_window = (
                        getattr(prop, "vp_once_interval", None)
                        if getattr(prop, "vp_once_obligation", False)
                        else None
                    )
                    if forced_window is not None:
                        lower_bound, upper_bound = (
                            self._semantic_stop_line_bounds(
                                proposition=prop,
                                start_s=float(first_plan_s_trajectory),
                                require_true=True,
                            )
                        )
                        trajectory_s_min_cap[idx] = max(
                            trajectory_s_min_cap[idx], lower_bound
                        )
                        trajectory_s_max_cap[idx] = min(
                            trajectory_s_max_cap[idx], upper_bound
                        )
                        if not prop_debug_recorded:
                            self._last_extraction_debug.append(
                                {
                                    "proposition": prop.name,
                                    "kind": "stop_line_true_region",
                                    "lower_bound_trajectory_clcs": lower_bound,
                                    "upper_bound_trajectory_clcs": upper_bound,
                                }
                            )
                            prop_debug_recorded = True
                        continue
                    upper_bound = self._constraint_stop_line(
                        self.rule_monitor.world,
                        self.rule_monitor.world.vehicle_by_id(self.config.repair.ego_id),
                        wheelbase,
                        lanelet_clcs,
                    )
                    s_max[idx] = min(s_max[idx], upper_bound)
                    if in1_trajectory_stop_cap is not None:
                        trajectory_s_max_cap[idx] = min(
                            trajectory_s_max_cap[idx],
                            in1_trajectory_stop_cap,
                        )
                    if not prop_debug_recorded:
                        self._last_extraction_debug.append(
                            {
                                "proposition": prop.name,
                                "kind": "stop_line_upper",
                                "upper_bound_lane_clcs": float(upper_bound),
                                "upper_bound_trajectory_clcs": (
                                    None
                                    if in1_trajectory_stop_cap is None
                                    else float(in1_trajectory_stop_cap)
                                ),
                            }
                        )
                        prop_debug_recorded = True
                    continue
                if constraint_kind == VPConstraintKind.STOP_LINE_BEFORE_REGION:
                    _, upper_bound = self._semantic_stop_line_bounds(
                        proposition=prop,
                        start_s=float(first_plan_s_trajectory),
                        require_true=False,
                    )
                    trajectory_s_max_cap[idx] = min(
                        trajectory_s_max_cap[idx], upper_bound
                    )
                    if not prop_debug_recorded:
                        self._last_extraction_debug.append(
                            {
                                "proposition": prop.name,
                                "kind": "stop_line_before_region",
                                "upper_bound_trajectory_clcs": upper_bound,
                            }
                        )
                        prop_debug_recorded = True
                    continue
                if constraint_kind == VPConstraintKind.STANDSTILL_VELOCITY:
                    upper_bound = self._constraint_standstill_velocity(prop)
                    v_max[idx] = min(v_max[idx], upper_bound)
                    if not prop_debug_recorded:
                        self._last_extraction_debug.append(
                            {
                                "proposition": prop.name,
                                "kind": "standstill_velocity_upper",
                                "upper_bound": float(upper_bound),
                            }
                        )
                        prop_debug_recorded = True
                    continue

                if constraint_kind in {
                    VPConstraintKind.OUTSIDE_CAUSES_BRAKING,
                    VPConstraintKind.OUTSIDE_INTERSECTION,
                }:
                    branch, boundary, region_source = (
                        self._apply_negative_semantic_region_constraint(
                            proposition=prop,
                            constraint_kind=constraint_kind,
                            time_step=time_step,
                            start_s=float(first_plan_s_trajectory),
                            trajectory_s_min_cap=trajectory_s_min_cap,
                            trajectory_s_max_cap=trajectory_s_max_cap,
                            index=idx,
                            reachable_s=(
                                None
                                if bridge_boxes is None
                                else (
                                    float(
                                        bridge_boxes.intersection_lower[
                                            time_step
                                            - int(all_states[0].time_step),
                                            0,
                                        ]
                                    ),
                                    float(
                                        bridge_boxes.intersection_upper[
                                            time_step
                                            - int(all_states[0].time_step),
                                            0,
                                        ]
                                    ),
                                )
                            ),
                            reference_s=(
                                None
                                if bridge_reference_s is None
                                else float(
                                    bridge_reference_s[
                                        time_step - int(all_states[0].time_step)
                                    ]
                                )
                            ),
                            terminal_s=(
                                None
                                if bridge_reference_s is None
                                else float(bridge_reference_s[-1])
                            ),
                        )
                    )
                    if not prop_debug_recorded:
                        self._last_extraction_debug.append(
                            {
                                "proposition": prop.name,
                                "kind": str(constraint_kind.value),
                                "start_s": float(first_plan_s_trajectory),
                                "boundary": boundary,
                                "repair_mode": getattr(
                                    self, "_vp_repair_mode", "deceleration"
                                ),
                                "branch": branch,
                                "region_source": region_source,
                            }
                        )
                        prop_debug_recorded = True
                    continue

                if (
                    supported_constraint_kinds(self.config.repair.rules)
                    and constraint_kind != VPConstraintKind.OUTSIDE_EGO_CONFLICT
                ):
                    # This rule has an explicit capability registry, but the
                    # selected proposition has no executable VP action.
                    continue

                if "in_intersection_conflict_area__0_1" in prop.name:
                    prop_assignment = -1 if prop.alphabet.startswith("~") else 1
                    if prop_assignment > 0:
                        continue
                    if conflict_trajectory_interval is None:
                        if self._reject_unsupported_vp_candidates():
                            raise UnsupportedVPCandidateError(
                                "Conflict geometry is unavailable for VP SAT candidate: "
                                f"{prop.name} ({prop.alphabet})."
                            )
                        continue

                    before_upper, after_lower, interval_mode = (
                        conflict_trajectory_interval
                    )
                    start_s = float(first_plan_s_trajectory)
                    repair_mode = getattr(
                        self, "_vp_repair_mode", "deceleration"
                    )
                    if repair_mode == "bridge":
                        branch = bridge_conflict_branches.get(id(prop))
                        if branch is None:
                            active_step = temporal_steps[id(prop)].start
                            active_index = int(
                                active_step - all_states[0].time_step
                            )
                            reachable_lower = float(
                                bridge_boxes.intersection_lower[
                                    active_index, 0
                                ]
                            )
                            reachable_upper = float(
                                bridge_boxes.intersection_upper[
                                    active_index, 0
                                ]
                            )
                            reference_s = float(
                                bridge_reference_s[active_index]
                            )
                            terminal_reference_s = float(
                                bridge_reference_s[-1]
                            )
                            before_feasible = reachable_lower <= before_upper
                            after_feasible = reachable_upper >= after_lower
                            if (
                                terminal_reference_s >= after_lower
                                and after_feasible
                            ):
                                # The fixed suffix is already beyond the
                                # conflict region.  Select its spatial branch
                                # so the bridge does not have to leave and then
                                # re-enter the terminal side.
                                branch = "bridge_after_conflict_lower"
                            elif (
                                terminal_reference_s <= before_upper
                                and before_feasible
                            ):
                                branch = "bridge_before_conflict_upper"
                            elif after_feasible and not before_feasible:
                                branch = "bridge_after_conflict_lower"
                            elif before_feasible and not after_feasible:
                                branch = "bridge_before_conflict_upper"
                            elif before_feasible and after_feasible:
                                distance_before = max(
                                    0.0, reference_s - float(before_upper)
                                )
                                distance_after = max(
                                    0.0, float(after_lower) - reference_s
                                )
                                branch = (
                                    "bridge_before_conflict_upper"
                                    if distance_before <= distance_after
                                    else "bridge_after_conflict_lower"
                                )
                            else:
                                # Preserve an explicit contradiction for this
                                # SAT candidate.  The LP will reject it.
                                branch = "bridge_conflict_unreachable"
                            bridge_conflict_branches[id(prop)] = branch
                        if branch == "bridge_after_conflict_lower":
                            trajectory_s_min_cap[idx] = max(
                                trajectory_s_min_cap[idx], after_lower
                            )
                        else:
                            trajectory_s_max_cap[idx] = min(
                                trajectory_s_max_cap[idx], before_upper
                            )
                    elif repair_mode == "acceleration":
                        semantic_builder = getattr(
                            self, "_semantic_in_region_builder", None
                        )
                        if semantic_builder is None:
                            try:
                                semantic_builder, _ = (
                                    self._ensure_semantic_in_region_builder()
                                )
                            except (RuntimeError, TypeError, ValueError):
                                # Preserve the legacy geometric bound when the
                                # definition-driven monitor region cannot be
                                # constructed for this scenario.
                                semantic_builder = None
                        if semantic_builder is not None:
                            semantic_region = semantic_builder.ego_conflict_region()
                            if semantic_region.complete and semantic_region.outer_true:
                                # ``outer_true`` covers every path position at
                                # which the monitor's Boolean conflict predicate
                                # may still hold.  Its final endpoint is thus a
                                # certified acceleration-side exit boundary on
                                # the processed trajectory path itself.
                                semantic_after_lower = max(
                                    interval.upper
                                    for interval in semantic_region.outer_true
                                )
                                if semantic_after_lower > after_lower:
                                    after_lower = float(semantic_after_lower)
                                    interval_mode = (
                                        f"{interval_mode}_semantic_outer"
                                    )
                        # The temporal operator has already selected the exact
                        # frames at which this negative conflict predicate must
                        # hold.  The acceleration branch chooses the spatial
                        # disjunct after the conflict region at every one of
                        # those frames; it must not postpone the requirement to
                        # an exit step guessed from an acceleration profile.
                        if start_s >= after_lower:
                            branch = "acceleration_already_after_conflict"
                        else:
                            branch = "acceleration_after_conflict_lower"
                            trajectory_s_min_cap[idx] = max(
                                trajectory_s_min_cap[idx], after_lower
                            )
                    elif interval_mode == "legacy_in4":
                        branch = "legacy_conflict_rear_upper"
                        if (
                            not os.environ.get(
                                "CRREPAIR_VP_DISABLE_CONFLICT_CAP_CLAMP"
                            )
                            and before_upper < ct_s_min
                        ):
                            before_upper = max(start_s, before_upper)
                        trajectory_s_max_cap[idx] = min(
                            trajectory_s_max_cap[idx], before_upper
                        )
                    elif interval_mode == "legacy_interval":
                        if (
                            not os.environ.get(
                                "CRREPAIR_VP_DISABLE_CONFLICT_CAP_CLAMP"
                            )
                            and before_upper < ct_s_min
                        ):
                            before_upper = max(start_s, before_upper)
                        if start_s <= before_upper:
                            branch = "legacy_before_conflict_upper"
                            trajectory_s_max_cap[idx] = min(
                                trajectory_s_max_cap[idx], before_upper
                            )
                        elif start_s >= after_lower:
                            branch = "legacy_after_conflict_lower"
                            trajectory_s_min_cap[idx] = max(
                                trajectory_s_min_cap[idx], after_lower
                            )
                        elif start_s - before_upper <= after_lower - start_s:
                            branch = "legacy_inside_choose_before_upper"
                            trajectory_s_max_cap[idx] = min(
                                trajectory_s_max_cap[idx], before_upper
                            )
                        else:
                            branch = "legacy_inside_choose_after_lower"
                            trajectory_s_min_cap[idx] = max(
                                trajectory_s_min_cap[idx], after_lower
                            )
                    elif start_s <= before_upper:
                        branch = "before_conflict_upper"
                        trajectory_s_max_cap[idx] = min(
                            trajectory_s_max_cap[idx], before_upper
                        )
                    elif start_s >= after_lower:
                        # The first plannable state is already beyond the
                        # monitored interval; braking cannot make it re-enter.
                        branch = "already_after_conflict"
                    else:
                        # A deceleration-only repair cannot move an ego that is
                        # already inside the monitored conflict interval back
                        # to its entrance.  Preserve the contradiction so this
                        # SAT assignment is rejected instead of producing an
                        # unrelated trajectory.
                        branch = "inside_conflict_unreachable_before"
                        trajectory_s_max_cap[idx] = min(
                            trajectory_s_max_cap[idx], before_upper
                        )
                    if not prop_debug_recorded:
                        self._last_extraction_debug.append(
                            {
                                "proposition": prop.name,
                                "kind": "monitor_conflict_interval",
                                "start_s": start_s,
                                "before_upper": float(before_upper),
                                "after_lower": float(after_lower),
                                "interval_mode": interval_mode,
                                "repair_mode": repair_mode,
                                "branch": branch,
                            }
                        )
                        prop_debug_recorded = True
                else:
                    if self._reject_unsupported_vp_candidates():
                        raise UnsupportedVPCandidateError(
                            "Unsupported IN predicate has no VP constraint: "
                            f"{prop.name} ({prop.alphabet})."
                        )
                    # Plain DPLL is the unguided baseline.  An unsupported
                    # extra literal in its complete SAT model must not discard
                    # a simultaneously selected, executable VP constraint.
                    # The repaired trajectory is still accepted only after
                    # the complete STL monitor check below the optimizer.
                    continue
        
        return s_min, s_max, v_min, v_max, trajectory_s_min_cap, trajectory_s_max_cap

    @staticmethod
    def _proposition_predicate_evaluator(proposition, predicate_name):
        """Return the atomic evaluator which owns a registered VP action."""
        for predicate in getattr(proposition, "children", ()):
            candidates = (
                getattr(predicate, "base_name", None),
                getattr(predicate, "name", None),
                getattr(
                    getattr(predicate, "evaluator", None),
                    "predicate_name",
                    None,
                ),
            )
            if any(
                candidate is not None
                and predicate_base_name(candidate) == predicate_name
                for candidate in candidates
            ):
                return getattr(predicate, "evaluator", None)
        return None

    def _apply_negative_semantic_region_constraint(
        self,
        *,
        proposition,
        constraint_kind,
        time_step,
        start_s,
        trajectory_s_min_cap,
        trajectory_s_max_cap,
        index,
        reachable_s=None,
        reference_s=None,
        terminal_s=None,
    ):
        """Keep the ego outside a certified predicate-true ``s`` region.

        ``outer_true`` is an over-approximation of every path position where
        the monitor predicate may be true.  Constraining the LP strictly before
        or after that set therefore guarantees the selected negative literal.
        """
        predicate_names = {
            VPConstraintKind.OUTSIDE_CAUSES_BRAKING:
                "causes_braking_intersection",
            VPConstraintKind.OUTSIDE_INTERSECTION:
                "on_lanelet_with_type_intersection",
        }
        predicate_name = predicate_names[constraint_kind]
        evaluator = self._proposition_predicate_evaluator(
            proposition, predicate_name
        )
        if evaluator is None:
            raise UnsupportedVPCandidateError(
                f"{predicate_name} proposition has no predicate evaluator: "
                f"{proposition.name}."
            )

        try:
            builder, _ = self._ensure_semantic_in_region_builder()
            if constraint_kind == VPConstraintKind.OUTSIDE_INTERSECTION:
                region = builder.region_for(
                    evaluator, str(proposition.name), int(time_step)
                )
            else:
                estimate = builder.estimate_frame(
                    evaluator,
                    str(proposition.name),
                    int(time_step),
                    reachable=(
                        (float(start_s), float(start_s))
                        if reachable_s is None
                        else tuple(float(value) for value in reachable_s)
                    ),
                )
                region = estimate.region
        except Exception as exc:
            raise UnsupportedVPCandidateError(
                f"Cannot construct {predicate_name} VP region at "
                f"time_step={time_step}: {exc}"
            ) from exc

        if region is None or not region.complete:
            source = None if region is None else region.source
            raise UnsupportedVPCandidateError(
                f"Incomplete {predicate_name} VP region at "
                f"time_step={time_step}: {source}."
            )
        intervals = tuple(region.outer_true)
        if not intervals:
            return "fixed_false_no_constraint", None, region.source

        margin = 1.0e-6
        repair_mode = getattr(self, "_vp_repair_mode", "deceleration")
        if repair_mode == "bridge":
            before_boundary = min(float(item.lower) for item in intervals) - margin
            after_boundary = max(float(item.upper) for item in intervals) + margin
            reachable_lower, reachable_upper = (
                (float(start_s), float(start_s))
                if reachable_s is None
                else tuple(float(value) for value in reachable_s)
            )
            before_feasible = reachable_lower <= before_boundary
            after_feasible = reachable_upper >= after_boundary

            if terminal_s is not None and terminal_s >= after_boundary and after_feasible:
                branch = "bridge_after_region"
            elif terminal_s is not None and terminal_s <= before_boundary and before_feasible:
                branch = "bridge_before_region"
            elif after_feasible and not before_feasible:
                branch = "bridge_after_region"
            elif before_feasible and not after_feasible:
                branch = "bridge_before_region"
            elif before_feasible and after_feasible:
                nominal_s = float(start_s if reference_s is None else reference_s)
                branch = (
                    "bridge_before_region"
                    if max(0.0, nominal_s - before_boundary)
                    <= max(0.0, after_boundary - nominal_s)
                    else "bridge_after_region"
                )
            else:
                trajectory_s_min_cap[index] = max(
                    trajectory_s_min_cap[index], after_boundary
                )
                trajectory_s_max_cap[index] = min(
                    trajectory_s_max_cap[index], before_boundary
                )
                return "bridge_region_unreachable", None, region.source

            if branch == "bridge_after_region":
                trajectory_s_min_cap[index] = max(
                    trajectory_s_min_cap[index], after_boundary
                )
                return branch, after_boundary, region.source
            trajectory_s_max_cap[index] = min(
                trajectory_s_max_cap[index], before_boundary
            )
            return branch, before_boundary, region.source

        if repair_mode == "acceleration":
            boundary = max(float(item.upper) for item in intervals) + margin
            if float(start_s) >= boundary:
                return "already_after_region", boundary, region.source
            trajectory_s_min_cap[index] = max(
                trajectory_s_min_cap[index], boundary
            )
            return "after_region_lower", boundary, region.source

        future_intervals = [
            item for item in intervals if float(item.upper) >= float(start_s)
        ]
        if not future_intervals:
            return "already_after_region", None, region.source
        boundary = min(float(item.lower) for item in future_intervals) - margin
        trajectory_s_max_cap[index] = min(
            trajectory_s_max_cap[index], boundary
        )
        return "before_region_upper", boundary, region.source

    def _get_intersection_conflict_trajectory_interval(
        self,
        lanelet_clcs,
        trajectory_clcs,
        ref_path,
        wheelbase=None,
    ):
        """Return the shared entry/exit interval used by estimation and LP."""
        geometry_mode = bool(
            getattr(self, "_use_monitor_conflict_geometry", False)
        )
        cache = getattr(self, "_conflict_trajectory_interval_cache", None)
        if cache is None:
            cache = {}
            self._conflict_trajectory_interval_cache = cache
        if geometry_mode in cache:
            return cache[geometry_mode]

        world = self.rule_monitor.world
        ego = world.vehicle_by_id(self.config.repair.ego_id)
        target = world.vehicle_by_id(self.rule_monitor.other_id)
        if wheelbase is None:
            wheelbase = self._get_planner_wheelbase()

        conflict_interval = None
        # The predicate is the monitor's shape-lanelet test; its sampled
        # interval is the primary geometry (9.20).  The legacy / mapped
        # intervals remain fallbacks when it is unavailable.
        sampled = self._sampled_monitor_conflict_interval_on_trajectory(
            world=world,
            ego_vehicle=ego,
            target_vehicle=target,
            ref_path=ref_path,
            trajectory_clcs=trajectory_clcs,
        )
        if sampled is not None:
            conflict_interval = (sampled[0], sampled[1], "monitor_sampled")
        elif geometry_mode:
            monitor_interval = self._monitor_conflict_interval_on_trajectory(
                world=world,
                ego_vehicle=ego,
                target_vehicle=target,
                ref_path=ref_path,
                lanelet_clcs=lanelet_clcs,
                trajectory_clcs=trajectory_clcs,
            )
            if monitor_interval is not None:
                conflict_interval = (
                    monitor_interval[0],
                    monitor_interval[1],
                    "monitor",
                )
        else:
            conflict_interval = self._legacy_conflict_interval_on_trajectory(
                world=world,
                ego_vehicle=ego,
                target_vehicle=target,
                trajectory_clcs=trajectory_clcs,
                wheelbase=wheelbase,
            )
            # Geometry representation is not part of the repair action.  Use
            # the monitor-aligned construction if the legacy interval cannot
            # represent this otherwise controllable predicate.
            if conflict_interval is None:
                monitor_interval = self._monitor_conflict_interval_fallback(
                    world=world,
                    ego_vehicle=ego,
                    target_vehicle=target,
                    ref_path=ref_path,
                    lanelet_clcs=lanelet_clcs,
                    trajectory_clcs=trajectory_clcs,
                )
                if monitor_interval is not None:
                    conflict_interval = (
                        monitor_interval[0],
                        monitor_interval[1],
                        "monitor",
                    )

        if (
            conflict_interval is not None
            and getattr(self, "_vp_repair_mode", "deceleration")
            == "acceleration"
        ):
            # The reference path is sampled at 0.1 m and monitor overlap uses
            # a strict polygon boundary.  Requiring one additional sample past
            # the mapped rear-clearance boundary prevents a numerically
            # boundary-touching LP solution from remaining non-compliant.
            conflict_interval = (
                conflict_interval[0],
                conflict_interval[1] + 0.1,
                conflict_interval[2],
            )

        cache[geometry_mode] = conflict_interval
        return conflict_interval

    def _monitor_conflict_interval_fallback(self, **kwargs):
        """Evaluate monitor geometry under its required geometry-mode flag."""
        previous_geometry_mode = getattr(
            self, "_use_monitor_conflict_geometry", False
        )
        self._use_monitor_conflict_geometry = True
        try:
            return self._monitor_conflict_interval_on_trajectory(**kwargs)
        finally:
            self._use_monitor_conflict_geometry = previous_geometry_mode

    def _validate_intersection_candidate_support(
        self,
        temporal_steps,
        conflict_trajectory_interval,
    ):
        """Reject selected SAT literals that cannot produce a VP constraint.

        Fixed predicates are filtered by singleton SAT domains.  This validation is
        the final guard for genuinely unsupported selected literals, so the LP
        is never solved with a silently missing constraint.
        """
        if not self._reject_unsupported_vp_candidates():
            return
        registered_kinds = supported_constraint_kinds(self.config.repair.rules)
        for prop in self._constraint_propositions():
            interval = temporal_steps[id(prop)]
            if interval.count == 0:
                continue
            constraint_kind = proposition_constraint_kind(prop)
            if (
                set(self.config.repair.rules) == {"R_IN1"}
                and constraint_kind is None
            ):
                # Retain the original IN1 guard and legacy stop-line aliases
                # used by external tests/configurations.  All genuinely fixed
                # non-stop-line facts must be rejected instead of silently
                # reaching an unconstrained LP.
                if "stop_line" in str(prop.name):
                    continue
                self._last_extraction_debug.append(
                    {
                        "proposition": prop.name,
                        "kind": "unsupported_in1_non_stop_line",
                    }
                )
                raise UnsupportedVPCandidateError(
                    "IN1 SAT candidate selects a non-stop-line predicate "
                    f"without a VP constraint: {prop.name} ({prop.alphabet})."
                )
            if (
                constraint_kind is None
                and "in_intersection_conflict_area__0_1" in str(prop.name)
                and not str(prop.alphabet).startswith("~")
            ):
                # Preserve the established intersection behavior for a
                # positive conflict literal carried as an extra member of a
                # complete SAT model.  VP does not actively drive into a
                # conflict region; another selected, executable literal must
                # provide the trajectory constraint and the final STL monitor
                # remains the acceptance criterion.
                continue
            if registered_kinds and constraint_kind not in registered_kinds:
                self._last_extraction_debug.append(
                    {
                        "proposition": prop.name,
                        "kind": "unsupported_registered_vp_predicate",
                    }
                )
                raise UnsupportedVPCandidateError(
                    "SAT candidate requires a predicate with no registered VP "
                    f"constraint: {prop.name} ({prop.alphabet})."
                )
            if (
                constraint_kind == VPConstraintKind.OUTSIDE_EGO_CONFLICT
                and conflict_trajectory_interval is None
            ):
                self._last_extraction_debug.append(
                    {
                        "proposition": prop.name,
                        "kind": "conflict_geometry_unavailable",
                    }
                )
                raise UnsupportedVPCandidateError(
                    "Conflict geometry is unavailable for VP SAT candidate: "
                    f"{prop.name} ({prop.alphabet})."
                )

    @staticmethod
    def _constraint_standstill_velocity(prop):
        """Return a non-strict LP upper bound for positive standstill."""
        for predicate in getattr(prop, "children", ()):
            candidates = (
                getattr(predicate, "base_name", None),
                getattr(predicate, "name", None),
                getattr(getattr(predicate, "evaluator", None), "predicate_name", None),
            )
            if not any(
                candidate is not None
                and predicate_base_name(candidate) == "in_standstill"
                for candidate in candidates
            ):
                continue
            config = getattr(getattr(predicate, "evaluator", None), "config", {})
            epsilon = float(config.get("standstill_error"))
            numerical_margin = min(1.0e-6, max(1.0e-9, epsilon * 1.0e-3))
            return max(0.0, epsilon - numerical_margin)
        raise UnsupportedVPCandidateError(
            f"Standstill proposition has no predicate evaluator: {prop.name}."
        )

    def _semantic_stop_line_bounds(
        self,
        proposition,
        start_s: float,
        require_true: bool,
    ):
        """Return certified trajectory-CLCS bounds for a stop-line literal.

        Positive once-time obligations use an inner true interval.  A positive
        ``previous(not(stop_line_in_front))`` repair action uses the boundary
        immediately before the next outer true interval, so the negated atom
        is guaranteed without changing route or lateral behavior.
        """
        evaluator = None
        for child in getattr(proposition, "children", ()):
            candidate = getattr(child, "evaluator", None)
            names = (
                getattr(child, "base_name", None),
                getattr(child, "name", None),
                getattr(candidate, "predicate_name", None),
            )
            if any(
                name is not None
                and predicate_base_name(name) == "stop_line_in_front"
                for name in names
            ):
                evaluator = candidate
                break
        if evaluator is None:
            raise UnsupportedVPCandidateError(
                "Stop-line proposition has no predicate evaluator: "
                f"{proposition.name}."
            )

        builder, _ = self._ensure_semantic_in_region_builder()
        region = builder.region_for(evaluator, proposition.name)
        intervals = region.inner_true if require_true else region.outer_true
        if (not require_true and not region.complete) or not intervals:
            raise UnsupportedVPCandidateError(
                "Monitor-aligned stop-line region is unavailable for "
                f"{proposition.name}."
            )

        # Prefer an interval which contains the first modifiable state, then
        # the nearest interval ahead.  Deceleration cannot move to an interval
        # which is already strictly behind the vehicle.
        candidates = [item for item in intervals if item.upper >= start_s - 1e-9]
        if not candidates:
            if require_true:
                raise UnsupportedVPCandidateError(
                    "All certified stop-line true intervals are behind the vehicle."
                )
            # Remaining after every true interval already guarantees the
            # negated predicate on a monotone fixed path.
            return -math.inf, math.inf
        interval = min(
            candidates,
            key=lambda item: (
                0.0 if item.lower <= start_s <= item.upper else item.lower - start_s,
                item.lower,
            ),
        )
        if require_true:
            return float(interval.lower), float(interval.upper)
        strict_margin = max(1e-6, float(builder.uncertainty) * 1e-3)
        return -math.inf, float(interval.lower) - strict_margin

    def _constraint_in_same_lane(
        self,
        world: World,
        lanelet_clcs: CurvilinearCoordinateSystem,
        time_step,
        other_id,
        ego_id,
        t_c,
        t_f,
    ):
        other_vehicle = world.vehicle_by_id(other_id)
        ego_vehicle = world.vehicle_by_id(ego_id)
        if not self._vehicle_has_valid_time_step(other_vehicle, time_step):
            return None, None

        steps = []
        ego_lane = set()
        other_lane_at_time = other_vehicle.get_lane(time_step)
        if other_lane_at_time is None:
            return None, None
        other_lane = {other_lane_at_time}
        for t in range(t_c, t_f + 1):
            try:
                ego_lane.add(ego_vehicle.get_lane(t))
            except Exception:
                continue
            common_lanelets = other_lane & ego_lane
            if common_lanelets:
                steps.append(t)

        if not steps:
            return None, None

        start = steps[0]
        end = steps[-1]
        start_cart_pos = ego_vehicle.states_cr[start].position
        end_cart_pos = ego_vehicle.states_cr[end].position
        start_cl_pos = lanelet_clcs.convert_to_curvilinear_coords(start_cart_pos[0], start_cart_pos[1])
        end_cl_pos = lanelet_clcs.convert_to_curvilinear_coords(end_cart_pos[0], end_cart_pos[1])
        return start_cl_pos[0], end_cl_pos[0]

    def _constraint_not_in_same_lane(
        self,
        proposition,
        lanelet_clcs: CurvilinearCoordinateSystem,
        time_step: int,
        other_id: int,
    ):
        """Return a certified pre-entry bound for ``not in_same_lane``.

        Velocity planning preserves the ego route and changes only monotone
        longitudinal progress.  The monitor-aligned outer true intervals
        therefore split that path into regions where sharing a lane with the
        target is possible and regions where it is guaranteed impossible.
        Deceleration realizes the negative literal by remaining before the
        first possible same-lane interval which is still ahead of the fixed
        current state.  An empty outer cover means the literal is already
        guaranteed and contributes no position bound.
        """
        if getattr(self, "_vp_repair_mode", "deceleration") not in {
            "deceleration",
            "bridge",
        }:
            raise UnsupportedVPCandidateError(
                "Negative in-same-lane acceleration constraint has no "
                f"monotone pre-entry branch: {proposition.name}."
            )

        try:
            builder, _ = self._ensure_semantic_in_region_builder()
            region = builder.same_lane_monitor_region(
                int(other_id), int(time_step)
            )
        except Exception as exc:
            raise UnsupportedVPCandidateError(
                "Monitor-aligned negative in-same-lane geometry is "
                f"unavailable for {proposition.name}."
            ) from exc
        if not region.complete:
            raise UnsupportedVPCandidateError(
                "Negative in-same-lane outer region is incomplete for "
                f"{proposition.name}."
            )
        if not region.outer_true:
            return -math.inf, math.inf

        reachable = builder.reachable_by_time.get(int(time_step))
        if reachable is None:
            raise UnsupportedVPCandidateError(
                "Negative in-same-lane reachable interval is unavailable at "
                f"time step {time_step}."
            )
        reachable_lower, reachable_upper = map(float, reachable)
        candidates = [
            interval
            for interval in region.outer_true
            if interval.upper >= reachable_lower - 1e-9
            and interval.lower <= reachable_upper + 1e-9
        ]
        if not candidates:
            return -math.inf, math.inf
        interval = min(candidates, key=lambda item: item.lower)

        # Remaining before an interval which already contains the fixed
        # current progress would require moving backwards, which VP forbids.
        trajectory_upper = float(interval.lower)
        strict_margin = max(1e-6, float(builder.uncertainty) * 1e-3)
        trajectory_upper -= strict_margin
        try:
            boundary_point = builder.trajectory_clcs.convert_to_cartesian_coords(
                trajectory_upper, 0.0
            )
            lanelet_upper = lanelet_clcs.convert_to_curvilinear_coords(
                float(boundary_point[0]), float(boundary_point[1])
            )[0]
        except Exception as exc:
            raise UnsupportedVPCandidateError(
                "Negative in-same-lane boundary cannot be mapped to the "
                f"planning CLCS at time step {time_step}."
            ) from exc
        return -math.inf, float(lanelet_upper)

    def _constraint_stop_line(
        self,
        world: World,
        ego_vehicle,
        wheelbase: float,
        lanelet_clcs: CurvilinearCoordinateSystem,
    ) -> float:
        upper_bound = np.inf
        for lanelet_id in ego_vehicle.lanelets_dir:
            lanelet = world.road_network.lanelet_network.find_lanelet_by_id(lanelet_id)
            if lanelet.stop_line is not None:
                stop_line_s = min(
                    lanelet_clcs.convert_to_curvilinear_coords(*lanelet.stop_line.start)[0],
                    lanelet_clcs.convert_to_curvilinear_coords(*lanelet.stop_line.end)[0],
                )
                upper_bound = min(
                    upper_bound,
                    stop_line_s
                    - ego_vehicle.circle_radius
                    - ego_vehicle.shape.length / 3
                    - wheelbase / 2,
                )
        return upper_bound

    def _constraint_stop_line_on_trajectory(
        self,
        world: World,
        ego_vehicle,
        ref_path: np.ndarray,
        trajectory_clcs: CurvilinearCoordinateSystem,
        clearance: float = 0.05,
    ):
        """Map the monitor stop line into the finite repair-path coordinates.

        The lane CLCS and the finite trajectory CLCS use different longitudinal
        origins and domains.  Converting a lane-CLCS stop coordinate through a
        Cartesian point can therefore fall outside the trajectory projection
        domain.  A monotone longitudinal mapping along the shared reference
        path also handles a stop line just beyond the recorded trajectory.
        """
        lanelet_clcs = ego_vehicle.ref_path_lane.clcs
        points = np.asarray(ref_path, dtype=float)
        lane_values = _project_points_to_s(lanelet_clcs, points)
        trajectory_values = _project_points_to_s(trajectory_clcs, points)
        lane_progress = []
        trajectory_progress = []
        for lane_s, trajectory_s in zip(lane_values, trajectory_values):
            if not (np.isfinite(lane_s) and np.isfinite(trajectory_s)):
                continue
            if lane_progress and lane_s <= lane_progress[-1] + 1e-9:
                continue
            lane_progress.append(float(lane_s))
            trajectory_progress.append(float(trajectory_s))
        if len(lane_progress) < 2:
            return None

        def map_progress(lane_s):
            if lane_s < lane_progress[0]:
                scale = (
                    (trajectory_progress[1] - trajectory_progress[0])
                    / (lane_progress[1] - lane_progress[0])
                )
                return trajectory_progress[0] + scale * (lane_s - lane_progress[0])
            if lane_s > lane_progress[-1]:
                scale = (
                    (trajectory_progress[-1] - trajectory_progress[-2])
                    / (lane_progress[-1] - lane_progress[-2])
                )
                return trajectory_progress[-1] + scale * (lane_s - lane_progress[-1])
            return float(np.interp(lane_s, lane_progress, trajectory_progress))

        candidate_caps = []
        lanelet_ids = set(ego_vehicle.ref_path_lane.contained_lanelets)
        for lanelet_id in lanelet_ids:
            lanelet = world.road_network.lanelet_network.find_lanelet_by_id(
                lanelet_id
            )
            if lanelet.stop_line is None:
                continue
            stop_lane_s = min(
                lanelet_clcs.convert_to_curvilinear_coords(
                    *lanelet.stop_line.start
                )[0],
                lanelet_clcs.convert_to_curvilinear_coords(
                    *lanelet.stop_line.end
                )[0],
            )
            candidate_caps.append(float(map_progress(stop_lane_s)))

        if not candidate_caps:
            return None

        first_time = min(ego_vehicle.states_cr)
        state = ego_vehicle.states_cr[first_time]
        center_s = lanelet_clcs.convert_to_curvilinear_coords(
            float(state.position[0]), float(state.position[1])
        )[0]
        front_s = ego_vehicle.front_s(first_time, ego_vehicle.ref_path_lane)
        front_extent = (
            max(0.0, float(front_s) - float(center_s))
            if front_s is not None
            else ego_vehicle.shape.length / 2
        )
        stop_line_cap = min(candidate_caps) - front_extent - clearance

        # A stop-line cap alone still lets the LP choose a much later stop.
        # IN1 can be made vacuously compliant by never crossing, so also cap
        # progress at the position reached by braking from the initial frame.
        # This uses the same discrete integration as the dedicated feasibility
        # audit and remains within the configured longitudinal acceleration.
        initial_s = trajectory_clcs.convert_to_curvilinear_coords(
            float(state.position[0]), float(state.position[1])
        )[0]
        speed = max(0.0, float(getattr(state, "velocity", 0.0)))
        acceleration_min = min(
            0.0, float(self.config.vehicle.qp_veh_config.a_lon_min)
        )
        dt = float(world.dt)
        braking_distance = 0.0
        while speed > 1e-9:
            next_speed = max(0.0, speed + acceleration_min * dt)
            braking_distance += 0.5 * (speed + next_speed) * dt
            if next_speed >= speed:
                break
            speed = next_speed
        immediate_brake_cap = float(initial_s) + braking_distance
        result_cap = min(stop_line_cap, immediate_brake_cap)

        if os.environ.get("CRREPAIR_VP_PREDICATE_DEBUG"):
            print(
                "* \t<VPRepairer>: trajectory stop-line candidates: "
                f"{candidate_caps}, front_extent={front_extent}, "
                f"clearance={clearance}, stop_line_cap={stop_line_cap}, "
                f"immediate_brake_cap={immediate_brake_cap}"
            )
        return result_cap

    def _get_planner_wheelbase(self):
        qp_veh_config = self.config.vehicle.qp_veh_config
        return getattr(qp_veh_config, "wheelbase")

    @staticmethod
    def _vehicle_has_valid_time_step(vehicle, time_step: int) -> bool:
        if vehicle is None:
            return False

        start_time = getattr(vehicle, "start_time", None)
        if start_time is None:
            initial_state = getattr(vehicle, "initial_state", None)
            start_time = getattr(initial_state, "time_step", None)

        end_time = getattr(vehicle, "end_time", None)
        if end_time is None:
            prediction = getattr(vehicle, "prediction", None)
            end_time = getattr(prediction, "final_time_step", None)

        lanelet_assignment = getattr(vehicle, "lanelet_assignment", None)
        has_lanelet_assignment = lanelet_assignment is not None

        if start_time is None or end_time is None:
            return False

        if time_step < start_time or time_step > end_time:
            return False

        if hasattr(vehicle, "is_valid"):
            try:
                if not vehicle.is_valid(time_step):
                    return False
            except Exception:
                state_at_time = getattr(vehicle, "state_at_time", None)
                if state_at_time is None or state_at_time(time_step) is None:
                    return False
        else:
            state_at_time = getattr(vehicle, "state_at_time", None)
            if state_at_time is not None and state_at_time(time_step) is None:
                return False

        if has_lanelet_assignment and time_step not in lanelet_assignment:
            return False

        return (
            True
        )

    def _constraint_keep_safe_distance(
        self,
        world: World,
        lanelet_clcs: CurvilinearCoordinateSystem,
        time_step,
        lead_id,
        follow_id,
        follow_velocity,
        delta_s=0.1,
    ):
        def calculate_safe_distance(v_follow, v_lead, a_min_lead, a_min_follow, t_react_follow):
            return (
                (v_lead ** 2) / (-2 * np.abs(a_min_lead))
                - (v_follow ** 2) / (-2 * np.abs(a_min_follow))
                + v_follow * t_react_follow
            )

        def occupancy_s_extrema(vehicle):
            state = vehicle.states_cr[time_step]
            occupancy = vehicle.shape.rotate_translate_local(
                state.position, state.orientation
            )
            projected = []
            for vertex in np.asarray(occupancy.vertices[:-1], dtype=float):
                try:
                    projected.append(
                        float(
                            lanelet_clcs.convert_to_curvilinear_coords(
                                float(vertex[0]), float(vertex[1])
                            )[0]
                        )
                    )
                except Exception:
                    return None
            if len(projected) != len(occupancy.vertices[:-1]):
                return None
            return min(projected), max(projected)

        geometry_cache = getattr(
            self, "_rg1_safe_distance_geometry_cache", None
        )
        if geometry_cache is None:
            geometry_cache = {}
            self._rg1_safe_distance_geometry_cache = geometry_cache
        clcs_key = id(lanelet_clcs)

        follow_key = ("follow", clcs_key, int(follow_id), int(time_step))
        follow_data = geometry_cache.get(follow_key)
        if follow_data is None:
            vehicle_follow = world.vehicle_by_id(follow_id)
            follow_front_s = vehicle_follow.front_s(time_step)
            try:
                follow_center_s = lanelet_clcs.convert_to_curvilinear_coords(
                    float(vehicle_follow.states_cr[time_step].position[0]),
                    float(vehicle_follow.states_cr[time_step].position[1]),
                )[0]
            except Exception:
                return math.inf, math.inf
            if follow_front_s is not None:
                front_extent = max(
                    0.0, float(follow_front_s) - float(follow_center_s)
                )
            else:
                follow_extrema = occupancy_s_extrema(vehicle_follow)
                if follow_extrema is None:
                    return math.inf, math.inf
                front_extent = max(
                    0.0, follow_extrema[1] - float(follow_center_s)
                )
            follow_data = (
                float(front_extent),
                float(vehicle_follow.vehicle_param.get("a_min")),
                float(vehicle_follow.vehicle_param.get("t_react")),
            )
            geometry_cache[follow_key] = follow_data

        lead_key = ("lead", clcs_key, int(lead_id), int(time_step))
        lead_data = geometry_cache.get(lead_key)
        if lead_data is None:
            vehicle_lead = world.vehicle_by_id(lead_id)
            if not self._vehicle_has_valid_time_step(vehicle_lead, time_step):
                return math.inf, math.inf
            if vehicle_lead.get_lane(time_step) is None:
                return math.inf, math.inf
            lead_rear_s = vehicle_lead.rear_s(time_step)
            if lead_rear_s is None:
                lead_extrema = occupancy_s_extrema(vehicle_lead)
                if lead_extrema is None:
                    return math.inf, math.inf
                lead_rear_s = lead_extrema[0]
            lead_data = (
                float(lead_rear_s),
                float(vehicle_lead.states_cr[time_step].velocity),
                float(vehicle_lead.vehicle_param.get("a_min")),
            )
            geometry_cache[lead_key] = lead_data

        front_extent, a_min_follow, t_react_follow = follow_data
        lead_rear_s, lead_velocity, a_min_lead = lead_data
        safe_distance = calculate_safe_distance(
            follow_velocity,
            lead_velocity,
            a_min_lead,
            a_min_follow,
            t_react_follow,
        )

        # Prefer the exact longitudinal quantities used by the monitor.  Its
        # RG1 robustness directly subtracts these scalars even when the two
        # vehicles are represented by different route-lane objects.
        s = float(lead_rear_s) - safe_distance - front_extent - delta_s
        return s, follow_velocity

    def _rg1_safe_distance_lead_ids(self, time_step):
        """Return only the target vehicle of the current RG1 obligation.

        Whether the selected safe-distance proposition needs an LP row at
        ``time_step`` is decided exclusively by
        :meth:`_temporal_constraint_steps`.  That method evaluates the full
        Boolean rule with the SAT-selected proposition left unknown and drops
        the frame only when the other reachable predicate estimates already
        prove the rule true.  Re-estimating the antecedent here would create a
        second, potentially inconsistent constraint mask.
        """
        if list(getattr(self.config.repair, "rules", ())) != ["R_G1"]:
            return None
        target_id = getattr(self.rule_monitor, "other_id", None)
        try:
            target_id = int(target_id)
            target = self.rule_monitor.world.vehicle_by_id(target_id)
        except (AttributeError, KeyError, TypeError, ValueError):
            return ()
        if not self._vehicle_has_valid_time_step(target, int(time_step)):
            return ()
        return (target_id,)

    def _rg1_safe_distance_lead_ids_legacy(self, time_step):
        """Return the target lead when this repair obligation may be active.

        One VP repair call addresses the concrete counterexample selected by
        the monitor, namely ``rule_monitor.other_id``.  Other quantified
        vehicles belong to separate repair obligations; including every
        unknown vehicle in this LP makes a single repair spuriously solve the
        whole quantified scene at once.

        ``None`` is reserved for non-RG1 formulas.  An empty tuple means that
        no lead activates the RG1 antecedent at this frame.
        """
        if list(getattr(self.config.repair, "rules", ())) != ["R_G1"]:
            return None

        repair_mode = getattr(self, "_vp_repair_mode", "deceleration")
        if repair_mode == "bridge":
            return self._rg1_reachable_safe_distance_lead_ids(time_step)

        cache = getattr(self, "_rg1_safe_distance_lead_cache", None)
        monitor = self.rule_monitor
        cache_key = (id(monitor), monitor.other_id, repair_mode)
        if cache is None or cache.get("key") != cache_key:
            try:
                rule_index = monitor._rules.index("R_G1")
                proposition_maps = monitor.all_props_all_ids_all[rule_index]
                by_kind = {}
                for name, values_by_vehicle in proposition_maps.items():
                    if "in_front_of" in name:
                        by_kind["front"] = values_by_vehicle
                    elif "in_same_lane" in name:
                        by_kind["same"] = values_by_vehicle
                    elif "cut_in" in name:
                        by_kind["cutin"] = values_by_vehicle

                front_by_vehicle = by_kind["front"]
                same_by_vehicle = by_kind["same"]
                cutin_by_vehicle = by_kind.get("cutin", {})
                active_by_index = {}
                target_id = monitor.other_id
                candidate_ids = (
                    {target_id}
                    if target_id in front_by_vehicle
                    and target_id in same_by_vehicle
                    else set()
                )
                for candidate_id in candidate_ids:
                    front = front_by_vehicle[candidate_id]
                    same = same_by_vehicle[candidate_id]
                    cutin = cutin_by_vehicle.get(candidate_id, ())
                    for index in range(min(len(front), len(same))):
                        cutin_value = cutin[index] if index < len(cutin) else -1.0
                        if (
                            float(front[index]) > 0.0
                            and float(same[index]) > 0.0
                            and float(cutin_value) <= 0.0
                        ):
                            active_by_index.setdefault(index, []).append(candidate_id)

                last_index = max(
                    (len(values) for values in same_by_vehicle.values()),
                    default=0,
                )
                # Deceleration can only delay the ego's longitudinal passage
                # through a lane/front relation boundary.  Consequently an
                # antecedent that was active on the recorded trajectory may
                # remain active at later frames.
                active_prefix = set()
                active_with_closure = {}
                for index in range(last_index):
                    active_prefix.update(active_by_index.get(index, ()))
                    active_with_closure[index] = tuple(sorted(active_prefix))
                cache = {
                    "key": cache_key,
                    "active_by_index": active_with_closure,
                }
            except (AttributeError, IndexError, KeyError, TypeError, ValueError):
                cache = {
                    "key": cache_key,
                    "active_by_index": None,
                }
            self._rg1_safe_distance_lead_cache = cache

        if cache["active_by_index"] is None:
            return None
        relative_step = int(time_step - monitor.start_time_step)
        return cache["active_by_index"].get(relative_step, ())

    def _rg1_reachable_safe_distance_lead_ids(self, time_step):
        """Return the target lead if its RG1 antecedent may hold in the box.

        Constraint extraction must not reuse the antecedent truth values of
        the recorded ego trajectory: changing longitudinal progress can move
        ``in_front_of`` and ``in_same_lane`` boundaries.  A target is retained
        unless semantic reachability proves at least one of those two
        antecedent atoms false over the complete forward/backward box.

        The cut-in grace disjunct is deliberately not used to remove a target
        yet.  Proving its past-time ``once`` expression true for every
        reachable trajectory requires history-conditioned propagation.  The
        conservative choice is therefore to enforce safe distance whenever
        front-and-same-lane may hold for the selected ``other_id``.
        """
        cache = getattr(self, "_rg1_reachable_lead_cache", None)
        monitor = self.rule_monitor
        cache_key = (
            id(monitor),
            id(getattr(self, "_semantic_in_region_builder", None)),
            getattr(monitor, "other_id", None),
            int(time_step),
        )
        if cache is not None and cache_key in cache:
            return cache[cache_key]
        if cache is None:
            cache = self._rg1_reachable_lead_cache = {}

        ego_id = int(self.ego_vehicle.obstacle_id)
        world = monitor.world
        evaluators = {}
        for proposition in getattr(monitor, "proposition_nodes", ()) or ():
            if getattr(proposition, "source_rule", None) != "R_G1":
                continue
            for predicate in getattr(proposition, "children", ()) or ():
                evaluator = getattr(predicate, "evaluator", None)
                candidates = (
                    getattr(predicate, "base_name", None),
                    getattr(predicate, "name", None),
                    getattr(evaluator, "predicate_name", None),
                )
                for candidate in candidates:
                    if candidate is None:
                        continue
                    base_name = predicate_base_name(candidate)
                    if base_name in {"in_front_of", "in_same_lane"}:
                        evaluators.setdefault(base_name, evaluator)

        try:
            builder, _ = self._ensure_semantic_in_region_builder()
        except Exception:
            builder = None

        possible_leads = []
        diagnostics = []
        reachable_interval = (
            None
            if builder is None
            else getattr(builder, "reachable_by_time", {}).get(int(time_step))
        )
        target_id = getattr(monitor, "other_id", None)
        try:
            target_vehicle = world.vehicle_by_id(int(target_id))
        except (AttributeError, KeyError, TypeError, ValueError):
            target_vehicle = None
        vehicles = () if target_vehicle is None else (target_vehicle,)
        for vehicle in vehicles:
            candidate_id = int(vehicle.id)
            if not self._vehicle_has_valid_time_step(vehicle, int(time_step)):
                continue

            front_domain = UNKNOWN_DOMAIN
            same_domain = UNKNOWN_DOMAIN
            front_region = None
            same_region = None
            front_source = "unavailable"
            same_source = "unavailable"
            if (
                builder is not None
                and evaluators.get("in_front_of") is not None
                and evaluators.get("in_same_lane") is not None
            ):
                try:
                    front_estimate = builder.estimate_frame(
                        evaluators["in_front_of"],
                        "in_front_of__0_1",
                        int(time_step),
                        vehicle_ids=(ego_id, candidate_id),
                    )
                    same_estimate = builder.estimate_frame(
                        evaluators["in_same_lane"],
                        "in_same_lane__0_1",
                        int(time_step),
                        vehicle_ids=(ego_id, candidate_id),
                    )
                    front_domain = front_estimate.domain
                    same_domain = same_estimate.domain
                    # Some predicate estimators (and lightweight test
                    # doubles) only provide a Boolean domain.  The region is
                    # an optional refinement used to preserve the shared
                    # dependence on ego progress; absence of it must not
                    # discard an otherwise valid domain estimate.
                    front_region = getattr(front_estimate, "region", None)
                    same_region = getattr(same_estimate, "region", None)
                    front_source = getattr(front_estimate, "source", "unknown")
                    same_source = getattr(same_estimate, "source", "unknown")
                except Exception:
                    front_domain = UNKNOWN_DOMAIN
                    same_domain = UNKNOWN_DOMAIN

            may_activate = 1 in front_domain and 1 in same_domain
            # Marginal predicate domains discard their shared dependence on
            # ego progress.  Intersect the certified true regions so that
            # ``front may be true`` and ``same lane may be true`` only retain
            # a lead when both can hold at the *same* reachable position.
            if (
                may_activate
                and reachable_interval is not None
                and front_region is not None
                and same_region is not None
                and front_region.complete
                and same_region.complete
            ):
                reachable_lower, reachable_upper = map(
                    float, reachable_interval
                )
                may_activate = any(
                    max(
                        float(front_interval.lower),
                        float(same_interval.lower),
                        reachable_lower,
                    )
                    <= min(
                        float(front_interval.upper),
                        float(same_interval.upper),
                        reachable_upper,
                    )
                    for front_interval in front_region.outer_true
                    for same_interval in same_region.outer_true
                )
            if may_activate:
                possible_leads.append(candidate_id)
            diagnostics.append(
                {
                    "time_step": int(time_step),
                    "lead_id": candidate_id,
                    "front_domain": tuple(sorted(front_domain)),
                    "same_lane_domain": tuple(sorted(same_domain)),
                    "front_source": front_source,
                    "same_lane_source": same_source,
                    "front_region_complete": bool(
                        front_region is not None and front_region.complete
                    ),
                    "same_lane_region_complete": bool(
                        same_region is not None and same_region.complete
                    ),
                    "may_activate": bool(may_activate),
                }
            )

        result = tuple(sorted(possible_leads))
        cache[cache_key] = result
        leads_by_time = getattr(
            self, "_last_rg1_reachable_leads_by_time", None
        )
        if leads_by_time is None:
            leads_by_time = self._last_rg1_reachable_leads_by_time = {}
        leads_by_time[int(time_step)] = result
        debug = getattr(self, "_last_rg1_reachable_lead_debug", None)
        if debug is None:
            debug = self._last_rg1_reachable_lead_debug = []
        debug.extend(diagnostics)
        return result

    def _convert_lanelet_constraints_to_trajectory_constraints(
        self,
        s_min,
        s_max,
        v_min,
        v_max,
        all_states,
        ref_path,
        lanelet_clcs,
        trajectory_clcs,
        cl_trajectory_before,
        trajectory_s_min_cap=None,
        trajectory_s_max_cap=None,
        apply_curvature_limits=True,
    ):
        estimated_s_min = []
        estimated_s_max = []
        estimated_v_min = []
        estimated_v_max = []

        # Reprojecting an endpoint can fail exactly on the CLCS domain edge.
        ct_s_min = 0.0
        ct_s_max = float(trajectory_clcs.length())

        for i in range(len(s_min)):
            d = cl_trajectory_before[i][1]
            min_is_unbounded = not np.isfinite(s_min[i])
            try:
                if min_is_unbounded:
                    raise ValueError("s_min is unbounded")
                min_lane_to_cart = lanelet_clcs.convert_to_cartesian_coords(
                    float(s_min[i]), float(d)
                )
            except Exception:
                min_lane_to_cart = (float(ref_path[0][0]), float(ref_path[0][1]))
            try:
                if not np.isfinite(s_max[i]):
                    raise ValueError("s_max outside projection domain")
                max_lane_to_cart = lanelet_clcs.convert_to_cartesian_coords(
                    float(s_max[i]), float(d)
                )
            except Exception:
                max_lane_to_cart = (float(ref_path[-1][0]), float(ref_path[-1][1]))

            if min_is_unbounded:
                min_cart_to_traj = 0.0
            else:
                try:
                    min_cart_to_traj = trajectory_clcs.convert_to_curvilinear_coords(
                        float(min_lane_to_cart[0]),
                        float(min_lane_to_cart[1]),
                    )[0]
                except Exception:
                    min_cart_to_traj = ct_s_min
            try:
                max_cart_to_traj = trajectory_clcs.convert_to_curvilinear_coords(
                    float(max_lane_to_cart[0]),
                    float(max_lane_to_cart[1]),
                )[0]
            except Exception:
                max_cart_to_traj = ct_s_max
            if (
                getattr(self, "_vp_repair_mode", "deceleration")
                in {"acceleration", "bridge"}
                and not np.isfinite(s_max[i])
            ):
                max_cart_to_traj = ct_s_max

            s_min_traj = min_cart_to_traj
            if trajectory_s_min_cap is not None:
                s_min_traj = max(s_min_traj, trajectory_s_min_cap[i])
            estimated_s_min.append(s_min_traj)
            s_max_traj = max_cart_to_traj
            if trajectory_s_max_cap is not None:
                s_max_traj = min(s_max_traj, trajectory_s_max_cap[i])
            estimated_s_max.append(s_max_traj)
            estimated_v_max.append(v_max[i])
            estimated_v_min.append(v_min[i])

        lane_progress_samples = np.asarray(
            [coordinates[0] for coordinates in cl_trajectory_before], dtype=float
        )
        trajectory_progress_samples = _project_points_to_s(
            trajectory_clcs,
            np.asarray([state.position for state in all_states], dtype=float)[:, :2],
        )
        valid_progress = np.isfinite(lane_progress_samples) & np.isfinite(
            trajectory_progress_samples
        )
        lane_progress_samples = lane_progress_samples[valid_progress]
        trajectory_progress_samples = trajectory_progress_samples[valid_progress]
        progress_order = np.argsort(lane_progress_samples)
        lane_progress_samples = lane_progress_samples[progress_order]
        trajectory_progress_samples = trajectory_progress_samples[progress_order]
        if len(lane_progress_samples):
            progress_keep = np.r_[True, np.diff(lane_progress_samples) > 1.0e-8]
            lane_progress_samples = lane_progress_samples[progress_keep]
            trajectory_progress_samples = trajectory_progress_samples[progress_keep]

        coupled_constraints = []
        start_idx = int(self._tc - all_states[0].time_step)
        for index, lane_constraints in getattr(
            self, "_rg1_safe_distance_lane_constraints", {}
        ).items():
            state_index = min(start_idx + int(index) + 1, len(all_states) - 1)
            lateral_offset = float(cl_trajectory_before[state_index][1])
            for lane_cap, velocity_upper, velocity_coefficient in lane_constraints:
                cap_trajectory = None
                if (
                    len(lane_progress_samples) >= 2
                    and lane_progress_samples[0] <= float(lane_cap)
                    <= lane_progress_samples[-1]
                ):
                    cap_trajectory = float(
                        np.interp(
                            float(lane_cap),
                            lane_progress_samples,
                            trajectory_progress_samples,
                        )
                    )
                if cap_trajectory is None:
                    try:
                        cap_cartesian = lanelet_clcs.convert_to_cartesian_coords(
                            float(lane_cap), lateral_offset
                        )
                    except Exception:
                        try:
                            cap_cartesian = lanelet_clcs.convert_to_cartesian_coords(
                                float(lane_cap), 0.0
                            )
                        except Exception:
                            continue
                    try:
                        cap_trajectory = trajectory_clcs.convert_to_curvilinear_coords(
                            float(cap_cartesian[0]), float(cap_cartesian[1])
                        )[0]
                    except Exception:
                        continue
                coupled_constraints.append(
                    (
                        int(index),
                        float(velocity_coefficient),
                        float(cap_trajectory)
                        + float(velocity_coefficient) * float(velocity_upper),
                    )
                )
        self._vp_coupled_sv_upper_constraints = tuple(coupled_constraints)

        if getattr(self, "_vp_repair_mode", "deceleration") == "acceleration":
            # All temporal/proposition requirements for one frame have already
            # been consolidated into these arrays by repeated max(lower) and
            # min(upper) updates.  Detect an empty merged interval before doing
            # curvature work or constructing the LP; adding separate rows for
            # the original requirements would be redundant.
            merged_s_min = np.asarray(estimated_s_min, dtype=float)
            merged_s_max = np.asarray(estimated_s_max, dtype=float)
            infeasible_frames = np.flatnonzero(merged_s_min > merged_s_max)
            if len(infeasible_frames):
                first = int(infeasible_frames[0])
                raise AccelerationExitStepInfeasibleError(
                    "Merged acceleration position constraints are infeasible at "
                    f"time_step={int(self._tc) + first + 1}: "
                    f"smin={merged_s_min[first]}, smax={merged_s_max[first]}"
                )
            estimated_s_min = merged_s_min.tolist()
            estimated_s_max = merged_s_max.tolist()

        if apply_curvature_limits:
            source_points = np.asarray(
                [state.position for state in all_states], dtype=float
            )[:, :2]
            source_steps = np.linalg.norm(np.diff(source_points, axis=0), axis=1)
            source_steps = source_steps[
                np.isfinite(source_steps) & (source_steps > 1.0e-6)
            ]
            source_step = (
                float(np.median(source_steps)) if len(source_steps) else 0.0
            )
            # Roughly eight recorded intervals suppress position-quantization
            # heading spikes while retaining road curvature on the physical
            # scale traversed during a short planning response.
            self._curvature_smoothing_distance = max(
                2.0, min(40.0, 8.0 * source_step)
            )
            curvature_s_min = estimated_s_min
            curvature_s_max = estimated_s_max
            repair_mode = getattr(self, "_vp_repair_mode", "deceleration")
            if repair_mode == "acceleration":
                reachable_s_min, reachable_s_max = (
                    self._longitudinal_reachable_s_intervals(
                        all_states,
                        trajectory_clcs,
                        len(estimated_s_min),
                    )
                )
                curvature_s_min = np.maximum(
                    np.asarray(estimated_s_min, dtype=float),
                    reachable_s_min,
                )
                curvature_s_max = np.minimum(
                    np.asarray(estimated_s_max, dtype=float),
                    reachable_s_max,
                )
                # An empty intersection is already position-infeasible for the
                # LP.  Query curvature at its required lower boundary rather
                # than swapping endpoints and scanning an unrelated segment.
                curvature_s_max = np.maximum(curvature_s_min, curvature_s_max)
                self._last_curvature_reachable_intervals = [
                    (float(lower), float(upper))
                    for lower, upper in zip(curvature_s_min, curvature_s_max)
                ]
            elif repair_mode == "deceleration":
                reachable_s_min, reachable_s_max = (
                    self._longitudinal_reachable_s_intervals(
                        all_states,
                        trajectory_clcs,
                        len(estimated_s_min),
                    )
                )
                current_s, _, _ = self._get_velocity_planning_current_conditions(
                    all_states, trajectory_clcs
                )
                original_s = np.asarray(
                    self._build_reference_longitudinal_positions(
                        all_states, trajectory_clcs
                    ),
                    dtype=float,
                )
                if current_s is not None:
                    original_s = np.maximum.accumulate(
                        np.maximum(original_s, float(current_s))
                    )
                reachable_s_max = np.minimum(reachable_s_max, original_s)
                curvature_s_min = np.maximum(
                    np.asarray(estimated_s_min, dtype=float), reachable_s_min
                )
                curvature_s_max = np.minimum(
                    np.asarray(estimated_s_max, dtype=float), reachable_s_max
                )
                curvature_s_max = np.maximum(curvature_s_min, curvature_s_max)
                self._last_curvature_reachable_intervals = [
                    (float(lower), float(upper))
                    for lower, upper in zip(curvature_s_min, curvature_s_max)
                ]
            if repair_mode == "acceleration":
                curvature_v_max = self._acceleration_curvature_velocity_limits(
                    trajectory_clcs,
                    curvature_s_min,
                    curvature_s_max,
                    self.config.vehicle.qp_veh_config.a_lat_max,
                )
            else:
                curvature_v_max = self._curvature_velocity_limits(
                    trajectory_clcs,
                    curvature_s_min,
                    curvature_s_max,
                    self.config.vehicle.qp_veh_config.a_lat_max,
                    smoothing_distance=float(
                        getattr(self, "_curvature_smoothing_distance", 2.0)
                    ),
                )
            estimated_v_max = np.minimum(
                np.asarray(estimated_v_max, dtype=float),
                curvature_v_max,
            ).tolist()

        return estimated_s_min, estimated_s_max, estimated_v_min, estimated_v_max

    def _longitudinal_reachable_state_intervals(
        self,
        all_states,
        trajectory_clcs,
        horizon,
    ):
        """Return sound extremal ``(s, v)`` rollouts for longitudinal VP."""
        current_s, current_v, current_a = (
            self._get_velocity_planning_current_conditions(
                all_states,
                trajectory_clcs,
            )
        )
        if current_s is None or horizon <= 0:
            return (
                np.zeros(horizon),
                np.full(horizon, float(trajectory_clcs.length())),
                np.zeros(horizon),
                np.full(horizon, float(self.config.vehicle.qp_veh_config.v_lon_max)),
            )

        dt = float(self.config.scenario.dt)
        amin, amax, jmin, jmax = self._get_longitudinal_planning_limits()
        v_max = float(self.config.vehicle.qp_veh_config.v_lon_max)
        path_max = float(trajectory_clcs.length())

        lower_s = upper_s = float(current_s)
        lower_v = upper_v = max(0.0, float(current_v))
        lower_a = upper_a = float(np.clip(current_a, amin, amax))
        reachable_lower = []
        reachable_upper = []
        reachable_lower_v = []
        reachable_upper_v = []
        for _ in range(horizon):
            next_lower_a = max(float(amin), lower_a + float(jmin) * dt)
            next_upper_a = min(float(amax), upper_a + float(jmax) * dt)
            next_lower_v = max(0.0, lower_v + next_lower_a * dt)
            next_upper_v = min(v_max, upper_v + next_upper_a * dt)
            lower_s = max(
                float(current_s),
                lower_s + 0.5 * (lower_v + next_lower_v) * dt,
            )
            upper_s = min(
                path_max,
                upper_s + 0.5 * (upper_v + next_upper_v) * dt,
            )
            reachable_lower.append(lower_s)
            reachable_upper.append(upper_s)
            reachable_lower_v.append(next_lower_v)
            reachable_upper_v.append(next_upper_v)
            lower_v, upper_v = next_lower_v, next_upper_v
            lower_a, upper_a = next_lower_a, next_upper_a
        return (
            np.asarray(reachable_lower, dtype=float),
            np.asarray(reachable_upper, dtype=float),
            np.asarray(reachable_lower_v, dtype=float),
            np.asarray(reachable_upper_v, dtype=float),
        )

    def _longitudinal_reachable_s_intervals(
        self,
        all_states,
        trajectory_clcs,
        horizon,
    ):
        """Return the position projection of the longitudinal VP envelope."""
        lower_s, upper_s, _, _ = self._longitudinal_reachable_state_intervals(
            all_states,
            trajectory_clcs,
            horizon,
        )
        return lower_s, upper_s

    @staticmethod
    def _smoothed_curvature_profile(
        trajectory_clcs,
        smoothing_distance=2.0,
    ):
        """Estimate path curvature from a de-jittered heading profile.

        The planning CLCS is deliberately left unchanged.  Its reference path
        is already sampled at roughly 0.1 m, so smoothing the unwrapped heading
        and differentiating it with respect to longitudinal progress is enough
        to suppress localization-induced vertex spikes without another CLCS or
        Cartesian/curvilinear remapping pass.
        """

        def values(attribute):
            value = getattr(trajectory_clcs, attribute)
            return np.asarray(value() if callable(value) else value, dtype=float).reshape(-1)

        positions = values("ref_pos")
        headings = values("ref_theta")
        if len(positions) != len(headings) or len(positions) < 5:
            raise ValueError("Trajectory CLCS has no usable heading profile.")
        finite = np.isfinite(positions) & np.isfinite(headings)
        positions = positions[finite]
        headings = headings[finite]
        order = np.argsort(positions)
        positions = positions[order]
        headings = headings[order]
        keep = np.r_[True, np.diff(positions) > 1e-9]
        positions = positions[keep]
        headings = headings[keep]
        if len(positions) < 5:
            raise ValueError("Trajectory CLCS heading samples are degenerate.")

        step = float(np.median(np.diff(positions)))
        window_length = max(5, int(round(float(smoothing_distance) / step)))
        if window_length % 2 == 0:
            window_length += 1
        maximum_window = len(positions) if len(positions) % 2 else len(positions) - 1
        window_length = min(window_length, maximum_window)
        smoothed_heading = savgol_filter(
            np.unwrap(headings),
            window_length=window_length,
            polyorder=min(3, window_length - 2),
            mode="interp",
        )
        curvature = np.abs(np.gradient(smoothed_heading, positions))
        if not np.all(np.isfinite(curvature)):
            raise ValueError("Smoothed trajectory curvature is non-finite.")
        return positions, curvature

    def _acceleration_curvature_velocity_limits(
        self,
        trajectory_clcs,
        s_min,
        s_max,
        a_lat_max,
        curvature_epsilon=1e-9,
    ):
        """Acceleration-only cached curvature range queries.

        The smoothed path profile is invariant across SAT candidates.  A
        sparse-table range maximum preserves the exact sample maximum used by
        :meth:`_curvature_velocity_limits` while replacing a full Boolean mask
        and scan for every planning frame with two ``searchsorted`` calls and
        an O(1) maximum query.
        """
        if len(s_min) != len(s_max):
            raise ValueError(
                f"s_min and s_max must have equal lengths: {len(s_min)} != {len(s_max)}"
            )
        if not np.isfinite(a_lat_max) or a_lat_max <= 0:
            raise ValueError(f"a_lat_max must be positive and finite, got {a_lat_max!r}")
        path_length = float(trajectory_clcs.length())
        if not np.isfinite(path_length) or path_length <= 0:
            raise ValueError(f"Invalid trajectory CLCS length: {path_length!r}")

        cache = getattr(self, "_acceleration_curvature_cache", None)
        if cache is None:
            cache = {}
            self._acceleration_curvature_cache = cache
        smoothing_distance = float(
            getattr(self, "_curvature_smoothing_distance", 2.0)
        )
        key = (id(trajectory_clcs), smoothing_distance)
        profile_data = cache.get(key)
        if profile_data is None:
            try:
                positions, profile = self._smoothed_curvature_profile(
                    trajectory_clcs, smoothing_distance=smoothing_distance
                )
            except (AttributeError, TypeError, ValueError):
                # Preserve the CLCS-native fallback used by the original
                # implementation for unusual/mock coordinate systems.
                return self._curvature_velocity_limits(
                    trajectory_clcs,
                    s_min,
                    s_max,
                    a_lat_max,
                    curvature_epsilon=curvature_epsilon,
                )
            levels = [np.asarray(profile, dtype=float)]
            span = 2
            while span <= len(profile):
                half = span // 2
                previous = levels[-1]
                levels.append(
                    np.maximum(previous[:-half], previous[half:])
                )
                span *= 2
            profile_data = (positions, profile, levels)
            cache.clear()
            cache[key] = profile_data
        positions, profile, levels = profile_data

        def sampled_maximum(lower, upper):
            left = int(np.searchsorted(positions, lower, side="left"))
            right = int(np.searchsorted(positions, upper, side="right"))
            if left >= right:
                return -math.inf
            count = right - left
            level = count.bit_length() - 1
            width = 1 << level
            return max(
                float(levels[level][left]),
                float(levels[level][right - width]),
            )

        limits = np.full(len(s_min), math.inf, dtype=float)
        for t, (lower, upper) in enumerate(zip(s_min, s_max)):
            lower = float(lower)
            upper = float(upper)
            if not np.isfinite(lower) or not np.isfinite(upper):
                lower, upper = 0.0, path_length
            else:
                lower, upper = min(lower, upper), max(lower, upper)
                lower = min(max(lower, 0.0), path_length)
                upper = min(max(upper, 0.0), path_length)
            boundary_values = np.interp(
                (lower, upper), positions, profile
            )
            max_curvature = max(
                float(np.max(boundary_values)),
                sampled_maximum(lower, upper),
            )
            if max_curvature > curvature_epsilon:
                limits[t] = math.sqrt(float(a_lat_max) / max_curvature)
        return limits

    @staticmethod
    def _curvature_velocity_limits(
        trajectory_clcs,
        s_min,
        s_max,
        a_lat_max,
        curvature_epsilon=1e-9,
        smoothing_distance=2.0,
    ):
        """Compute the conservative curvature speed limit for each time step.

        The maximum absolute curvature over each feasible longitudinal interval
        is used so that ``v <= sqrt(a_lat_max / kappa_max)`` remains linear.
        """
        if len(s_min) != len(s_max):
            raise ValueError(
                f"s_min and s_max must have equal lengths: {len(s_min)} != {len(s_max)}"
            )
        if not np.isfinite(a_lat_max) or a_lat_max <= 0:
            raise ValueError(f"a_lat_max must be positive and finite, got {a_lat_max!r}")

        path_length = float(trajectory_clcs.length())
        if not np.isfinite(path_length) or path_length <= 0:
            raise ValueError(f"Invalid trajectory CLCS length: {path_length!r}")
        try:
            curvature_positions, curvature_profile = VPConstraintExtraction._smoothed_curvature_profile(
                trajectory_clcs,
                smoothing_distance=float(smoothing_distance),
            )
        except (AttributeError, TypeError, ValueError):
            curvature_positions = curvature_profile = None
        limits = np.full(len(s_min), math.inf, dtype=float)
        for t, (lower, upper) in enumerate(zip(s_min, s_max)):
            lower = float(lower)
            upper = float(upper)
            if not np.isfinite(lower) or not np.isfinite(upper):
                lower, upper = 0.0, path_length
            else:
                lower, upper = min(lower, upper), max(lower, upper)
                lower = min(max(lower, 0.0), path_length)
                upper = min(max(upper, 0.0), path_length)

            if curvature_positions is None:
                curvature_min, curvature_max = trajectory_clcs.curvature_range(
                    lower, upper
                )
                if not np.isfinite(curvature_min) or not np.isfinite(curvature_max):
                    raise ValueError(
                        "Trajectory CLCS returned a non-finite curvature range at "
                        f"t={t}: ({curvature_min}, {curvature_max})"
                    )
                max_curvature = max(
                    abs(float(curvature_min)), abs(float(curvature_max))
                )
            else:
                inside = (
                    (curvature_positions >= lower)
                    & (curvature_positions <= upper)
                )
                boundary_values = np.interp(
                    (lower, upper),
                    curvature_positions,
                    curvature_profile,
                )
                max_curvature = float(np.max(boundary_values))
                if np.any(inside):
                    max_curvature = max(
                        max_curvature,
                        float(np.max(curvature_profile[inside])),
                    )

            if max_curvature > curvature_epsilon:
                limits[t] = math.sqrt(float(a_lat_max) / max_curvature)
        return limits

    def _find_conflict_points(
        self,
        curved_line: LineString,
        conflict_polygon: Union[Polygon, LineString],
    ):
        conflict_line_points = []
        intersection = curved_line.intersection(conflict_polygon)
        if intersection.geom_type == "Point":
            conflict_line_points.append([intersection.x, intersection.y])
        elif intersection.geom_type in ("LineString", "LinearRing"):
            for point in intersection.coords:
                conflict_line_points.append(np.array(point))
        elif intersection.geom_type in ("MultiPoint", "MultiLineString"):
            for geom in intersection.geoms:
                for point in geom.coords:
                    conflict_line_points.append(point)
        if len(conflict_line_points) == 0:
            return None
        return [conflict_line_points[0], conflict_line_points[-1]]

    def _create_conflict_area_parameter(
        self,
        ego_vehicle,
        target_vehicle,
        world: World,
        clcs=None,
        cart: bool = False,
    ):
        road_network = world.road_network
        conflict_lanelets_shape = []
        for lanelet_id in target_vehicle.ref_path_lane.contained_lanelets:
            lanelet = road_network.lanelet_network.find_lanelet_by_id(lanelet_id)
            if LaneletType.INTERSECTION in lanelet.lanelet_type:
                conflict_lanelets_shape.append(lanelet.polygon.shapely_object)
        if not conflict_lanelets_shape:
            return np.array([np.inf, -np.inf])

        if not getattr(self, "_use_monitor_conflict_geometry", False):
            conflict_area_shape = shapely.unary_union(conflict_lanelets_shape)
            conflict_linestring = shapely.offset_curve(
                conflict_area_shape, ego_vehicle.circle_radius
            )
            traj_xy = [
                (
                    ego_vehicle.states_cr[t].position[0],
                    ego_vehicle.states_cr[t].position[1],
                )
                for t in ego_vehicle.states_cr
            ]
            points = self._find_conflict_points(
                LineString(traj_xy), conflict_linestring
            )
            if points is None:
                return np.array([np.inf, -np.inf])
            if cart:
                return points
            coordinate_system = clcs or ego_vehicle.ref_path_lane.clcs
            progress = sorted(
                coordinate_system.convert_to_curvilinear_coords(
                    float(point[0]), float(point[1])
                )[0]
                for point in points
            )
            return progress[0], progress[-1]

        # Match PredInIntersectionConflictArea's fallback geometry: intersect
        # the complete ego lane-direction centerline with every intersection
        # polygon on the target reference path.  The previous implementation
        # intersected the finite recorded ego trajectory with
        # ``offset_curve(Polygon)``.  For these polygons Shapely produces an
        # open offset line, so the result was commonly zero or one point; that
        # single point was then incorrectly used as both conflict endpoints.
        line_center = LineString(ego_vehicle.lanelets_dir_center_vertices)
        candidates = []
        for conflict_shape in conflict_lanelets_shape:
            points = self._find_conflict_points(line_center, conflict_shape)
            if points is None:
                continue
            for point in points:
                try:
                    progress = ego_vehicle.ref_path_lane.clcs.convert_to_curvilinear_coords(
                        float(point[0]), float(point[1])
                    )[0]
                except Exception:
                    progress = line_center.project(
                        shapely.Point(float(point[0]), float(point[1]))
                    )
                candidates.append((float(progress), np.asarray(point, dtype=float)))
        if not candidates:
            return np.array([np.inf, -np.inf])
        candidates.sort(key=lambda item: item[0])
        conflict_circle_center_center = [candidates[0][1], candidates[-1][1]]
        if cart:
            return conflict_circle_center_center

        if clcs is not None:
            s_circle_center_center = [
                clcs.convert_to_curvilinear_coords(*conflict_circle_center_center[0])[0],
                clcs.convert_to_curvilinear_coords(*conflict_circle_center_center[1])[0],
            ]
        else:
            s_circle_center_center = [
                ego_vehicle.ref_path_lane.clcs.convert_to_curvilinear_coords(
                    *conflict_circle_center_center[0]
                )[0],
                ego_vehicle.ref_path_lane.clcs.convert_to_curvilinear_coords(
                    *conflict_circle_center_center[1]
                )[0],
            ]
        s_circle_center_center = np.sort(s_circle_center_center)
        return s_circle_center_center[0], s_circle_center_center[1]

    def _sampled_monitor_conflict_interval_on_trajectory(
        self,
        world: World,
        ego_vehicle,
        target_vehicle,
        ref_path: np.ndarray,
        trajectory_clcs: CurvilinearCoordinateSystem,
        refinement_tolerance: float = 1.0e-3,
        safety_margin=None,
    ):
        """Return a tight conflict interval from monitor-shape occupancy.

        ``safety_margin`` defaults to the current monitor-geometry refinement
        level so a boundary-touching candidate can be tightened lazily.

        This is a lazy fallback for a selected negative conflict literal.  It
        reuses the existing 0.1 m VP reference path, places the actual
        oriented ego rectangle on it, and finds the first and last samples
        assigned to target-route conflict lanelets.  Only the two transition
        cells are bisected, so no CLCS reconstruction or dense-path scan is
        needed.
        """
        if safety_margin is None:
            safety_margin = float(
                getattr(self, "_monitor_conflict_safety_margin", 1.0e-4)
            )
        try:
            incoming_ego = ego_vehicle.incoming_intersection
            incoming_target = target_vehicle.incoming_intersection
            adjacent = world.road_network.adjacent_lanelets(
                incoming_ego.incoming_lanelets
            )
            if adjacent.intersection(incoming_target.incoming_lanelets):
                return None

            network = world.road_network.lanelet_network
            ego_direction_ids = set(int(item) for item in ego_vehicle.lanelets_dir)
            conflict_shapes = []
            for lanelet_id in target_vehicle.ref_path_lane.contained_lanelets:
                lanelet_id = int(lanelet_id)
                if lanelet_id in ego_direction_ids:
                    continue
                lanelet = network.find_lanelet_by_id(lanelet_id)
                if LaneletType.INTERSECTION in lanelet.lanelet_type:
                    # The monitor assigns lanelets with ``find_lanelet_by_shape``,
                    # which tests the buffered polygons of its STRtree.
                    buffered = getattr(network, "_buffered_polygons", None) or {}
                    conflict_shapes.append(buffered.get(lanelet_id, lanelet.polygon.shapely_object))
            if not conflict_shapes:
                return None
            conflict_polygon = shapely.unary_union(conflict_shapes)

            points = np.asarray(ref_path, dtype=float)[:, :2]
            progress = np.asarray(
                _project_points_to_s(trajectory_clcs, points), dtype=float
            )
            finite = np.isfinite(progress)
            points = points[finite]
            progress = progress[finite]
            order = np.argsort(progress)
            points = points[order]
            progress = progress[order]
            keep = np.concatenate(([True], np.diff(progress) > 1.0e-8))
            points = points[keep]
            progress = progress[keep]
            if len(points) < 2:
                return None

            tangents = np.empty_like(points)
            tangents[0] = points[1] - points[0]
            tangents[-1] = points[-1] - points[-2]
            if len(points) > 2:
                tangents[1:-1] = points[2:] - points[:-2]
            orientations = np.arctan2(tangents[:, 1], tangents[:, 0])
            local_vertices = np.asarray(
                ego_vehicle.shape.vertices[:-1], dtype=float
            )
            cosine = np.cos(orientations)[:, None]
            sine = np.sin(orientations)[:, None]
            local_x = local_vertices[:, 0][None, :]
            local_y = local_vertices[:, 1][None, :]
            vertices = np.empty(
                (len(points), len(local_vertices), 2), dtype=float
            )
            vertices[:, :, 0] = (
                local_x * cosine - local_y * sine + points[:, 0, None]
            )
            vertices[:, :, 1] = (
                local_x * sine + local_y * cosine + points[:, 1, None]
            )
            occupancies = shapely.polygons(vertices)
            intersects = np.asarray(
                shapely.intersects(occupancies, conflict_polygon), dtype=bool
            )
            hit_indices = np.flatnonzero(intersects)
            if len(hit_indices) == 0:
                return None
        except Exception:
            return None

        def intersects_at(s_value):
            position = np.asarray(
                trajectory_clcs.convert_to_cartesian_coords(float(s_value), 0.0),
                dtype=float,
            )
            orientation = self._orientation_from_trajectory_clcs(
                trajectory_clcs, float(s_value)
            )
            occupancy = ego_vehicle.shape.rotate_translate_local(
                position, orientation
            ).shapely_object
            return bool(shapely.intersects(occupancy, conflict_polygon))

        # A conflict run touching an end of the path cannot be left (entered
        # from before) on this path: the shape still occupies the conflict
        # lanelets there.  Return an unreachable bound instead of the path end
        # (a candidate parked at the path end was taken as "after the region"
        # although the monitor still reports the conflict area).
        unreachable = 1.0e3
        first_hit = int(hit_indices[0])
        if first_hit == 0:
            before_upper = float(progress[0]) - unreachable
        else:
            lower = float(progress[first_hit - 1])
            upper = float(progress[first_hit])
            while upper - lower > refinement_tolerance:
                midpoint = 0.5 * (lower + upper)
                if intersects_at(midpoint):
                    upper = midpoint
                else:
                    lower = midpoint
            before_upper = lower - safety_margin

        last_hit = int(hit_indices[-1])
        if last_hit == len(progress) - 1:
            after_lower = float(progress[-1]) + unreachable
        else:
            lower = float(progress[last_hit])
            upper = float(progress[last_hit + 1])
            while upper - lower > refinement_tolerance:
                midpoint = 0.5 * (lower + upper)
                if intersects_at(midpoint):
                    lower = midpoint
                else:
                    upper = midpoint
            after_lower = upper + safety_margin

        return before_upper, after_lower

    def _monitor_conflict_interval_on_trajectory(
        self,
        world: World,
        ego_vehicle,
        target_vehicle,
        ref_path: np.ndarray,
        lanelet_clcs: CurvilinearCoordinateSystem,
        trajectory_clcs: CurvilinearCoordinateSystem,
        clearance: float = 0.05,
    ):
        """Return monitor-aligned ego-center bounds in trajectory coordinates.

        Conflict endpoints are defined on the ego reference-lane CLCS, while
        the LP uses a finite trajectory CLCS.  Direct Cartesian conversion of
        an endpoint before/after that finite path raises a projection-domain
        error.  A monotone longitudinal mapping through the shared repair path
        keeps those out-of-horizon endpoints meaningful.
        """
        sampled_interval = self._sampled_monitor_conflict_interval_on_trajectory(
            world=world,
            ego_vehicle=ego_vehicle,
            target_vehicle=target_vehicle,
            ref_path=ref_path,
            trajectory_clcs=trajectory_clcs,
        )
        if sampled_interval is not None:
            return sampled_interval

        center_start, center_end = self._create_conflict_area_parameter(
            ego_vehicle,
            target_vehicle,
            world,
            clcs=lanelet_clcs,
            cart=False,
        )
        if not np.isfinite([center_start, center_end]).all():
            return None

        points = np.asarray(ref_path, dtype=float)
        lane_values = _project_points_to_s(lanelet_clcs, points)
        trajectory_values = _project_points_to_s(trajectory_clcs, points)
        raw_progress = [
            (float(lane_s), float(trajectory_s))
            for lane_s, trajectory_s in zip(lane_values, trajectory_values)
            if np.isfinite(lane_s) and np.isfinite(trajectory_s)
        ]
        if len(raw_progress) < 2:
            return None

        # The route used to extend a stopped trajectory and the lane CLCS used
        # by the monitor can describe the same path in opposite orientations.
        # Infer that direction before discarding non-monotone samples.
        lane_deltas = np.diff([item[0] for item in raw_progress])
        lane_deltas = lane_deltas[np.abs(lane_deltas) > 1e-9]
        if len(lane_deltas) == 0:
            return None
        lane_direction = 1.0 if float(np.median(lane_deltas)) >= 0.0 else -1.0
        monotone_progress = []
        for lane_s, trajectory_s in raw_progress:
            if monotone_progress:
                progress_delta = lane_direction * (
                    lane_s - monotone_progress[-1][0]
                )
                if progress_delta <= 1e-9:
                    continue
            monotone_progress.append((lane_s, trajectory_s))
        if lane_direction < 0.0:
            monotone_progress.reverse()

        lane_progress = [item[0] for item in monotone_progress]
        trajectory_progress = [item[1] for item in monotone_progress]
        if len(lane_progress) < 2:
            return None

        def map_progress(lane_s):
            if lane_s < lane_progress[0]:
                scale = (
                    (trajectory_progress[1] - trajectory_progress[0])
                    / (lane_progress[1] - lane_progress[0])
                )
                return trajectory_progress[0] + scale * (lane_s - lane_progress[0])
            if lane_s > lane_progress[-1]:
                scale = (
                    (trajectory_progress[-1] - trajectory_progress[-2])
                    / (lane_progress[-1] - lane_progress[-2])
                )
                return trajectory_progress[-1] + scale * (lane_s - lane_progress[-1])
            return float(np.interp(lane_s, lane_progress, trajectory_progress))

        center_start_ct, center_end_ct = sorted(
            (map_progress(center_start), map_progress(center_end))
        )
        first_time = min(ego_vehicle.states_cr)
        center_s = lanelet_clcs.convert_to_curvilinear_coords(
            *ego_vehicle.states_cr[first_time].position
        )[0]
        front_s = ego_vehicle.front_s(first_time, ego_vehicle.ref_path_lane)
        rear_s = ego_vehicle.rear_s(first_time, ego_vehicle.ref_path_lane)
        front_extent = max(0.0, float(front_s) - float(center_s))
        rear_extent = max(0.0, float(center_s) - float(rear_s))
        initial_trajectory_s = trajectory_clcs.convert_to_curvilinear_coords(
            *ego_vehicle.states_cr[first_time].position
        )[0]
        speed = max(
            0.0, float(getattr(ego_vehicle.states_cr[first_time], "velocity", 0.0))
        )
        acceleration_min = min(
            0.0, float(self.config.vehicle.qp_veh_config.a_lon_min)
        )
        dt = float(world.dt)
        braking_distance = 0.0
        while speed > 1e-9:
            next_speed = max(0.0, speed + acceleration_min * dt)
            braking_distance += 0.5 * (speed + next_speed) * dt
            if next_speed >= speed:
                break
            speed = next_speed
        immediate_brake_cap = float(initial_trajectory_s) + braking_distance
        return (
            min(
                float(center_start_ct - front_extent - clearance),
                immediate_brake_cap,
            ),
            float(center_end_ct + rear_extent + clearance),
        )

    def _legacy_conflict_interval_on_trajectory(
        self,
        world: World,
        ego_vehicle,
        target_vehicle,
        trajectory_clcs: CurvilinearCoordinateSystem,
        wheelbase: float,
    ):
        """Reproduce the original VP interval for first-pass compatibility."""
        points = self._create_conflict_area_parameter(
            ego_vehicle, target_vehicle, world, cart=True
        )
        if (
            len(points) != 2
            or not np.isfinite(np.asarray(points, dtype=float)).all()
        ):
            return None
        try:
            progress = [
                float(trajectory_clcs.convert_to_curvilinear_coords(
                    float(point[0]), float(point[1])
                )[0])
                for point in points
            ]
        except Exception:
            return None
        extent = wheelbase / 2 + self.ego_vehicle.obstacle_shape.length / 3
        if "R_IN4" in self.config.repair.rules:
            return float(progress[1] - extent), float(progress[1]), "legacy_in4"
        lower, upper = sorted(progress)
        return float(lower - extent), float(upper), "legacy_interval"

    def _constraint_in_intersection_conflict_area(
        self,
        time_step: int,
        prop_assignment: float,
        lanelet_clcs: CurvilinearCoordinateSystem = None,
        cart: bool = False,
    ):
        if prop_assignment > 0:
            print(
                f"* \t<VPRepairer>: time step {time_step}: conflict area constraint is not added"
            )
            return math.inf, -math.inf

        world = self.rule_monitor.world
        ego_vehicle = world.vehicle_by_id(self.config.repair.ego_id)
        target_vehicle = world.vehicle_by_id(self.rule_monitor.other_id)
        wheelbase = self._get_planner_wheelbase()
        s_circle_center_front, s_circle_center_rear = self._create_conflict_area_parameter(
            ego_vehicle,
            target_vehicle,
            world,
            lanelet_clcs,
            cart,
        )
        if cart:
            return s_circle_center_front, s_circle_center_rear

        front_constr = (
            s_circle_center_front - ego_vehicle.shape.length / 3 - wheelbase / 2
        )
        rear_constr = s_circle_center_rear
        return front_constr, rear_constr

   
