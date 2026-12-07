import math
import os
import time
import traceback

import numpy as np
from z3 import sat

from commonroad.scenario.obstacle import DynamicObstacle
from commonroad.scenario.trajectory import Trajectory

from crrepairer.repairer.base import TrajectoryRepair
from crrepairer.smt.monitor_wrapper import STLRuleMonitor
from crrepairer.smt.sat_solver.sat_solver import SATSolver
from crrepairer.utils.configuration import RepairerConfiguration
from crrepairer.repairer.vp.constraints import (
    AccelerationExitStepInfeasibleError,
    UnsupportedVPCandidateError,
    VPConstraintExtraction,
)
from crrepairer.repairer.vp.domain import VPPredicateEstimation
from crrepairer.repairer.vp.optimization import VPOptimization
from crrepairer.repairer.vp.trajectory_context import VPTrajectoryContext
from crrepairer.repairer.vp.utils import VPUtils


class VPTrajectoryRepairer(
    VPPredicateEstimation,  # Estimates predicate domains for DomainDPLL SAT pruning.
    VPOptimization,  # Solves the VP linear program and builds repaired trajectories.
    VPConstraintExtraction,  # Converts selected propositions into VP bounds.
    VPTrajectoryContext,  # Provides ego trajectory, CLCS, and planner context helpers.
    VPUtils,  # Holds shared repair utilities such as proposition selection and tv re-checking.
    TrajectoryRepair,  # Common repair base class storing the current trajectory.
):
    """
    Trajectory repairer that uses SAT to select violated propositions and velocity planning
    to repair the trajectory from tv onward without searching tc.
    """

    def __init__(
        self,
        rule_monitor: STLRuleMonitor,
        ego_vehicle: DynamicObstacle,
        config: RepairerConfiguration,
    ):
        super().__init__(ego_vehicle.prediction.trajectory)
        self.rule_monitor = rule_monitor
        self._model = None
        # CommonRoad scenarios need not start at absolute time step zero (the
        # updated inD converter can produce ego trajectories beginning at 1 or
        # 2).  VP repairs from the first available ego state, so its fixed
        # cutoff must use that state rather than an out-of-range global zero.
        self._tc = int(getattr(ego_vehicle.initial_state, "time_step", 0))
        self._tv = -math.inf
        self.sat_solver = SATSolver(self.rule_monitor, config)
        self.config = config
        self.ego_vehicle = ego_vehicle
        self._sel_prop = None
        self._prop_full = None
        self.sat_reasoning_time = 0
        self.nr_iter = 0
        self.domain_dict_time = 0.0
        self.domain_dict = {}
        self._domain_dict_initialized = False
        self.runtime_breakdown = {}
        self.domain_dict_breakdown = {}
        self._domain_predicate_timing = {}
        self._repair_literals = []
        self._constraint_repair_literals = []
        self._vp_admissible_polarities = {}
        self._constraint_repair_analysis_complete = False
        self.candidate_tvs = []
        self.candidate_diagnostics = []
        self._use_monitor_conflict_geometry = False
        self._monitor_conflict_safety_margin = 1.0e-4
        self._vp_repair_mode = "deceleration"
        self.successful_repair_mode = None
        self.phase_iterations = {"deceleration": 0, "acceleration": 0}
        self.domain_dict_breakdown_by_mode = {}
        self._conflict_trajectory_interval_cache = {}
        self._semantic_fixed_domain_cache = {}
        self._semantic_certified_domains = {}
        self._temporal_constraint_steps_cache = {}
        self._complete_formula_active_anchor_cache = {}
        self._temporal_expression_expansion_cache = {}
        self._anchor_proposition_domain_cache = {}
        self._predicate_frame_domain_cache = {}
        self._nominal_proposition_boolean_cache = {}
        self._nominal_proposition_bitmask_cache = {}
        self._reference_longitudinal_positions_cache = {}
        self._rg1_safe_distance_geometry_cache = {}
        self._in_reachability_context_cache = None
        self._bridge_reachability_cache = None
        self._acceleration_lp_template_cache = {}
        self._acceleration_curvature_cache = {}
        self._once_time_plans = {}
        self._once_time_choice = {}
        self.once_time_attempts = 0
        self.once_group_ever_activated = False
        self.once_time_candidate_counts = []
        self._active_sat_once_intervals = {}
        self._vp_step_acceleration_lower_constraints = {}
        self._sat_once_time_plans = {}
        self.sat_once_intervals_tried = []

    @property
    def tv(self):
        return self._tv

    @property
    def core_runtime(self):
        """Runtime of the proposed repair method, excluding monitor validation."""
        return sum(
            elapsed
            for stage, elapsed in self.runtime_breakdown.items()
            if stage != "compliance_check"
        )

    @property
    def tc(self):
        return self._tc

    @property
    def target_vehicle(self):
        return self.config.scenario.obstacle_by_id(self.rule_monitor.other_id)

    @property
    def model(self):
        """
        SAT models.
        """
        return self._model

    def _supports_acceleration_fallback(self):
        repair_config = getattr(
            getattr(self, "config", None), "repair", None
        )
        if repair_config is None:
            return False
        if bool(getattr(repair_config, "bridge_mode", False)):
            return False
        # Both SAT backends use the same deceleration-then-acceleration VP
        # phases.  Plain DPLL still remains the unguided baseline: it does not
        # receive predicate domains or unsupported-candidate pre-rejection.
        return any(
            rule in repair_config.rules
            for rule in (
                "R_G2",
                "R_IN3",
                "R_IN3_hand_draft",
                "R_IN4",
                "R_IN5",
            )
        )

    def _begin_vp_repair_phase(self, repair_mode):
        """Start one independent SAT/domain search for a VP branch."""
        self._vp_repair_mode = repair_mode
        # Each phase owns its trajectory geometry and reachability caches.
        # RG2 acceleration can extend the recorded trajectory just like IN.
        self._shared_trajectory_clcs = None
        self._conflict_trajectory_interval_cache = {}
        self._acceleration_lp_template_cache = {}
        self._acceleration_curvature_cache = {}
        self._model = None
        self._sel_prop = None
        self._prop_full = None
        self._use_monitor_conflict_geometry = False
        self._monitor_conflict_safety_margin = 1.0e-4
        self.domain_dict = {}
        self._domain_dict_initialized = False
        self.domain_dict_breakdown = {}
        self._domain_predicate_timing = {}
        self._repair_literals = []
        self._constraint_repair_literals = []
        self._vp_admissible_polarities = {}
        self._constraint_repair_analysis_complete = False
        self._in_reachability_context_cache = None
        self._bridge_reachability_cache = None
        self._semantic_in_region_builder = None
        self._semantic_certified_domains = {}
        self._complete_formula_active_anchor_cache = {}
        # Reachable proposition domains are phase-specific: acceleration and
        # deceleration use different reachable intervals.  Parsed temporal
        # expressions and nominal monitor values remain valid for the whole
        # repair call and are therefore intentionally retained.
        self._anchor_proposition_domain_cache = {}
        self._predicate_frame_domain_cache = {}
        self._once_time_plans = {}
        self._once_time_choice = {}
        self._active_sat_once_intervals = {}
        self._vp_step_acceleration_lower_constraints = {}
        self._sat_once_time_plans = {}
        self.sat_once_intervals_tried = []
        # Failed deceleration models are valid candidates for the alternative
        # exit branch, so the acceleration phase must start from the original
        # CNF rather than the formula containing deceleration blocking clauses.
        self.sat_solver = SATSolver(self.rule_monitor, self.config)
        if self.sat_solver.solver_mode == "domain_dpll":
            self.ensure_domain_dict_initialized()
        once_time_estimate_start = time.time()
        self._install_sat_once_time_expansion()
        self.sat_solver.sort_domain_repair_literals()
        # Temporal expansion may add (and optionally reorder) executable SAT
        # once-time selectors.  Keep the repairer's copy synchronized with
        # that expanded guidance.
        self._repair_literals = list(self.sat_solver._repair_literals)
        once_time_estimate_elapsed = time.time() - once_time_estimate_start
        if self.sat_solver.solver_mode == "domain_dpll":
            # DomainDPLL uses predicate estimates to remove unreachable time
            # alternatives, so this preprocessing belongs to predicate-value
            # estimation.
            self.domain_dict_time += once_time_estimate_elapsed
            if getattr(self, "runtime_breakdown", None) is not None:
                self.runtime_breakdown["domain_dict"] += once_time_estimate_elapsed
        else:
            # Plain DPLL expands every legal temporal alternative without
            # predicate estimation.  Charge that Boolean preprocessing to SAT
            # rather than reporting a fictitious predicate-estimation cost.
            self.sat_reasoning_time += once_time_estimate_elapsed
            if getattr(self, "runtime_breakdown", None) is not None:
                self.runtime_breakdown["sat"] += once_time_estimate_elapsed
        return not (
            self._supports_acceleration_fallback()
            and self.sat_solver.solver_mode == "domain_dpll"
            and self._constraint_repair_analysis_complete
            and not self._constraint_repair_literals
        )

    def repair(self, check_flag=True, *args, **kwargs):
        # A repairer can be reused.  Each call starts optimistically with the
        # inexpensive trajectory CLCS and switches to preprocessing only if
        # the current scenario demonstrates that it needs the stable path.
        self._force_trajectory_clcs_preprocess = False
        self._shared_trajectory_clcs = None
        self._conflict_trajectory_interval_cache = {}
        self._semantic_fixed_domain_cache = {}
        self._semantic_certified_domains = {}
        self._temporal_constraint_steps_cache = {}
        self._complete_formula_active_anchor_cache = {}
        self._temporal_expression_expansion_cache = {}
        self._anchor_proposition_domain_cache = {}
        self._predicate_frame_domain_cache = {}
        self._nominal_proposition_boolean_cache = {}
        self._nominal_proposition_bitmask_cache = {}
        self._reference_longitudinal_positions_cache = {}
        self._in_reachability_context_cache = None
        self._bridge_reachability_cache = None
        self._acceleration_lp_template_cache = {}
        self._acceleration_curvature_cache = {}
        self._once_time_plans = {}
        self._once_time_choice = {}
        self.once_time_attempts = 0
        self.once_group_ever_activated = False
        self.once_time_candidate_counts = []
        self._active_sat_once_intervals = {}
        self._sat_once_time_plans = {}
        self.sat_once_intervals_tried = []
        self._tv = self.rule_monitor.tv_time_step
        if self._tv in (-math.inf, math.inf):
            return None

        nr = 1
        start_time = time.time()
        self.nr_iter = 0
        self.sat_reasoning_time = 0.0
        self.domain_dict_time = 0.0
        self.domain_dict_breakdown_by_mode = {}
        bridge_mode = bool(
            getattr(
                getattr(getattr(self, "config", None), "repair", None),
                "bridge_mode",
                False,
            )
        )
        initial_repair_mode = "bridge" if bridge_mode else "deceleration"
        self.phase_iterations = (
            {"bridge": 0}
            if bridge_mode
            else {"deceleration": 0, "acceleration": 0}
        )
        self.successful_repair_mode = None
        self.runtime_breakdown = {
            "domain_dict": 0.0,
            "sat": 0.0,
            "clcs": 0.0,
            "constraint_extraction": 0.0,
            "constraint_conversion": 0.0,
            "lp": 0.0,
            "trajectory_build": 0.0,
            "compliance_check": 0.0,
        }
        self.candidate_tvs = []
        self.candidate_diagnostics = []
        # Some focused unit/extension shims inject an already constructed SAT
        # solver without a full RepairerConfiguration.  Preserve that public
        # testing seam while normal executions always initialize a phase.
        phase_available = (
            self._begin_vp_repair_phase(initial_repair_mode)
            if hasattr(self, "config")
            else True
        )
        if not hasattr(self, "config"):
            self._vp_repair_mode = initial_repair_mode
            self._sel_prop = list(getattr(self, "_sel_prop", None) or ())
        if not phase_available:
            if bridge_mode:
                self.nr_iter += 1
                self.phase_iterations["bridge"] += 1
                print(
                    "* \t<VPRepairer>: bridge predicate estimate found "
                    "no reachable constraint-backed literal"
                )
                return None
            # Even though domain analysis can reject this phase before a SAT
            # model is enumerated, it is still one logical repair attempt in
            # the deceleration-then-acceleration algorithm.
            self.nr_iter += 1
            self.phase_iterations["deceleration"] += 1
            print(
                "* \t<VPRepairer>: deceleration predicate estimate found "
                "no reachable constraint-backed literal"
            )
            acceleration_available = (
                self._supports_acceleration_fallback()
                and self._begin_vp_repair_phase("acceleration")
            )
            if not acceleration_available:
                if self._supports_acceleration_fallback():
                    self.nr_iter += 1
                    self.phase_iterations["acceleration"] += 1
                print(
                    "* \t<VPRepairer>: acceleration predicate estimate found "
                    "no reachable constraint-backed literal"
                )
                return None
            print(
                "* \t<VPRepairer>: starting acceleration exit fallback "
                "without SAT-enumerating an uncontrollable deceleration phase"
            )
        print("******** Velocity-Planning Trajectory Repairing starts! ********")
        reuse_sat_model = False
        while True:
            if not reuse_sat_model:
                sat_start_time = time.time()
                solve_result = self.sat_solver.solve()
                if solve_result != sat:
                    self.runtime_breakdown["sat"] += time.time() - sat_start_time
                    if (
                        self._vp_repair_mode == "deceleration"
                        and self._supports_acceleration_fallback()
                    ):
                        print(
                            "* \t<VPRepairer>: deceleration search exhausted; "
                            "starting acceleration exit fallback"
                        )
                        if self._begin_vp_repair_phase("acceleration"):
                            continue
                        print(
                            "* \t<VPRepairer>: acceleration predicate estimate "
                            "found no reachable conflict-exit literal"
                        )
                    break

                self.nr_iter += 1
                self.phase_iterations[self._vp_repair_mode] += 1
                print("* {}. iteration...".format(nr))
                if self.rule_monitor.proposition_nodes is None:
                    self.runtime_breakdown["sat"] += time.time() - sat_start_time
                    return None

                select_proposition, self._model = self.sat_solver.model()
                print(f"selected proposition: {select_proposition}")
                sat_elapsed = time.time() - sat_start_time
                self.sat_reasoning_time += sat_elapsed
                self.runtime_breakdown["sat"] += sat_elapsed
                print("* \t<SATSolver>: SAT reasoning time: {:.3f}s".format(self.sat_reasoning_time))

                # A new Boolean model starts a new local once-time disjunction.
                # Choices are retained only while retrying the same model.
                self._once_time_plans = {}
                self._once_time_choice = {}
                self._active_sat_once_intervals = {}
                self._assign_proposition(
                    select_proposition,
                    list(self._model),
                )
                selected_once_times = [
                    prop
                    for prop in self._sel_prop
                    if getattr(prop, "vp_once_time_auxiliary", False)
                    and not str(prop.alphabet).startswith("~")
                ]
                if selected_once_times:
                    self.once_group_ever_activated = True
                    self.once_time_attempts += 1
                    self.sat_once_intervals_tried.extend(
                        tuple(prop.vp_once_interval)
                        for prop in selected_once_times
                    )
            else:
                # CLCS preprocessing and monitor-aligned geometry are
                # continuous fallbacks for the same Boolean candidate.
                reuse_sat_model = False
            try:
                repaired_traj = self._repair_with_velocity_planning()
            except AccelerationExitStepInfeasibleError as exc:
                print(
                    "* \t<VPRepairer>: "
                    f"{self._vp_repair_mode} LP is infeasible for "
                    f"this temporal SAT model: {exc}"
                )
                if os.environ.get("CRREPAIR_VP_FEASIBILITY_DEBUG"):
                    print(
                        "* \t<VPRepairer>: RG1 reachable leads by time = "
                        f"{getattr(self, '_last_rg1_reachable_leads_by_time', {})}"
                    )
                    rg1_lead_debug = getattr(
                        self, "_last_rg1_reachable_lead_debug", ()
                    )
                    print(
                        "* \t<VPRepairer>: RG1 reachable lead estimator sample = "
                        f"{[row for row in rg1_lead_debug if row.get('time_step') in {1, 6, 31}]}"
                    )
                self.candidate_diagnostics.append(
                    {
                        "status": "planning_failed",
                        "repair_mode": self._vp_repair_mode,
                        "selected": [prop.name for prop in self._sel_prop],
                        "error": str(exc),
                    }
                )
                repaired_traj = None
            except UnsupportedVPCandidateError as exc:
                print(f"* \t<VPRepairer>: rejecting unsupported SAT model: {exc}")
                self.candidate_diagnostics.append(
                    {
                        "status": "unsupported_candidate",
                        "repair_mode": self._vp_repair_mode,
                        "selected": [prop.name for prop in self._sel_prop],
                        "error": str(exc),
                    }
                )
                repaired_traj = None
            except Exception as exc:
                print(f"* \t<VPRepairer>: VP repair failed for current SAT model: {exc}")
                if os.environ.get("CRREPAIR_VP_PREDICATE_DEBUG"):
                    traceback.print_exc()
                self.candidate_diagnostics.append(
                    {
                        "status": "planning_failed",
                        "repair_mode": self._vp_repair_mode,
                        "selected": [prop.name for prop in self._sel_prop],
                        "error": str(exc),
                    }
                )
                repaired_traj = None
                selected_negative_conflict = any(
                    "in_intersection_conflict_area" in prop.name
                    and prop.alphabet.startswith("~")
                    for prop in (getattr(self, "_sel_prop", None) or [])
                )
                if (
                    selected_negative_conflict
                    and not self._use_monitor_conflict_geometry
                ):
                    self._use_monitor_conflict_geometry = True
                    print(
                        "* \t<VPRepairer>: retrying the infeasible SAT model "
                        "with monitor-aligned conflict geometry"
                    )
                    reuse_sat_model = True
                    nr += 1
                    continue
                if self._advance_once_time_choice():
                    print(
                        "* \t<VPRepairer>: retrying the same SAT model with "
                        "the next estimate-pruned once end time"
                    )
                    reuse_sat_model = True
                    nr += 1
                    continue
                if self._retry_with_preprocessed_trajectory_clcs():
                    print(
                        "* \t<VPRepairer>: retrying the same SAT model with "
                        "preprocessed trajectory CLCS"
                    )
                    reuse_sat_model = True
                    nr += 1
                    continue
            if repaired_traj is not None:
                candidate_tv = math.inf
                candidate_other_id = None
                if check_flag:
                    compliance_start_time = time.time()
                    try:
                        candidate_tv, candidate_other_id = self.calc_tv_updated(
                            repaired_traj.state_list,
                            self._tc,
                        )
                    except Exception as exc:
                        print(
                            "* \t<VPRepairer>: compliance check failed for current "
                            f"SAT model: {exc}"
                        )
                        candidate_tv = -math.inf
                    finally:
                        self.runtime_breakdown["compliance_check"] += (
                            time.time() - compliance_start_time
                        )
                    self.candidate_tvs.append(candidate_tv)
                    ego_vehicle = getattr(self, "ego_vehicle", None)
                    prediction = getattr(ego_vehicle, "prediction", None)
                    original_trajectory = getattr(prediction, "trajectory", None)
                    original_by_time = {
                        state.time_step: state
                        for state in getattr(original_trajectory, "state_list", [])
                    }
                    velocity_deltas = []
                    position_deltas = []
                    changed_time_steps = []
                    selected_props = getattr(self, "_sel_prop", None) or []
                    for state in repaired_traj.state_list:
                        original = original_by_time.get(state.time_step)
                        if original is None:
                            continue
                        velocity_delta = abs(
                            float(getattr(state, "velocity", 0.0))
                            - float(getattr(original, "velocity", 0.0))
                        )
                        position_delta = float(
                            np.linalg.norm(
                                np.asarray(state.position, dtype=float)
                                - np.asarray(original.position, dtype=float)
                            )
                        )
                        velocity_deltas.append(velocity_delta)
                        position_deltas.append(position_delta)
                        if velocity_delta > 1e-6 or position_delta > 1e-6:
                            changed_time_steps.append(int(state.time_step))
                    self.candidate_diagnostics.append(
                        {
                            "status": "checked",
                            "repair_mode": self._vp_repair_mode,
                            "selected": [prop.name for prop in selected_props],
                            "selected_assignments": [
                                {
                                    "name": prop.name,
                                    "literal": prop.alphabet,
                                    "initial_ttv_value": prop.ttv_value,
                                    "desired_positive": not prop.alphabet.startswith("~"),
                                }
                                for prop in selected_props
                            ],
                            "updated_tv": candidate_tv,
                            "max_velocity_delta": max(velocity_deltas, default=0.0),
                            "max_position_delta": max(position_deltas, default=0.0),
                            "first_changed_time_step": (
                                min(changed_time_steps) if changed_time_steps else None
                            ),
                            **(
                                {
                                    "predicate_debug": self._last_candidate_predicate_debug
                                }
                                if getattr(self, "_last_candidate_predicate_debug", None)
                                else {}
                            ),
                            **(
                                {"constraint_debug": self._last_constraint_debug}
                                if getattr(self, "_last_constraint_debug", None)
                                else {}
                            ),
                        }
                    )

                if not check_flag or (
                    math.isinf(candidate_tv) and candidate_tv > 0
                ):
                    self.successful_repair_mode = self._vp_repair_mode
                    core_total_time = self.core_runtime
                    print(f"----- Computation Time: {time.time() - start_time:.3f}s -----")
                    print(f"*****  Successfully Repaired in {self.nr_iter} iteration(s)! •ᴗ•  *****")
                    print(
                        "----- Core Time details ----- "
                        f"\n***** Domain Dict: {self.runtime_breakdown['domain_dict']:.6f}s"
                        f"\n***** SAT: {self.runtime_breakdown['sat']:.6f}s"
                        f"\n***** Trajectory CLCS: {self.runtime_breakdown['clcs']:.6f}s"
                        f"\n***** Constraint Extraction: {self.runtime_breakdown['constraint_extraction']:.6f}s"
                        f"\n***** Constraint Conversion: {self.runtime_breakdown['constraint_conversion']:.6f}s"
                        f"\n***** LP: {self.runtime_breakdown['lp']:.6f}s"
                        f"\n***** Trajectory Build: {self.runtime_breakdown['trajectory_build']:.6f}s"
                        f"\n***** Monitor Validation (excluded): {self.runtime_breakdown['compliance_check']:.6f}s"
                        f"\n***** Successful VP Mode: {self.successful_repair_mode}"
                        f"\n***** Phase Iterations: {self.phase_iterations}"
                        f"\n***** Repair Method Total: {core_total_time:.6f}s"
                    )
                    return repaired_traj

                print(
                    "* \t<VPRepairer>: candidate remains non-compliant "
                    f"(updated TV={candidate_tv}); trying another SAT model"
                )
                if os.environ.get("CRREPAIR_VP_FEASIBILITY_DEBUG"):
                    print(
                        "* \t<VPRepairer>: candidate violating vehicle = "
                        f"{candidate_other_id}; originally selected vehicle = "
                        f"{self.rule_monitor.other_id}"
                    )
                    print(
                        "* \t<VPRepairer>: candidate predicate diagnostic = "
                        f"{getattr(self, '_last_candidate_predicate_debug', {})}"
                    )

                if self._advance_once_time_choice():
                    print(
                        "* \t<VPRepairer>: retrying the same SAT model with "
                        "the next estimate-pruned once end time"
                    )
                    reuse_sat_model = True
                    nr += 1
                    continue

                if self._retry_with_preprocessed_trajectory_clcs():
                    print(
                        "* \t<VPRepairer>: retrying the same SAT model with "
                        "preprocessed trajectory CLCS"
                    )
                    reuse_sat_model = True
                    nr += 1
                    continue

                selected_negative_conflict = any(
                    "in_intersection_conflict_area" in prop.name
                    and prop.alphabet.startswith("~")
                    for prop in (getattr(self, "_sel_prop", None) or [])
                )
                if (
                    selected_negative_conflict
                    and not self._use_monitor_conflict_geometry
                ):
                    self._use_monitor_conflict_geometry = True
                    print(
                        "* \t<VPRepairer>: retrying the same SAT model with "
                        "monitor-aligned conflict geometry"
                    )
                    reuse_sat_model = True
                    nr += 1
                    continue

                if (
                    selected_negative_conflict
                    and self._use_monitor_conflict_geometry
                    and self._monitor_conflict_safety_margin < 5.0e-2
                ):
                    self._monitor_conflict_safety_margin = 5.0e-2
                    self._conflict_trajectory_interval_cache = {}
                    print(
                        "* \t<VPRepairer>: retrying the same SAT model with "
                        "lanelet-assignment conflict clearance"
                    )
                    reuse_sat_model = True
                    nr += 1
                    continue

            self._use_monitor_conflict_geometry = False
            self._monitor_conflict_safety_margin = 1.0e-4
            # A once-time selector denotes the conjunction of its per-leaf
            # temporal obligations.  Preserve any ordinary literals selected
            # in the same partial model: failure of (z_w & a) does not prove
            # that (z_w & ~a) is infeasible.  Time-local obligation atoms
            # need not appear separately because the selected z_w implies
            # every q_w_i in the CNF;
            # inactive selectors are likewise irrelevant to this candidate.
            active_once_time_literals = [
                str(prop.alphabet)
                for prop in (getattr(self, "_sel_prop", None) or [])
                if getattr(prop, "vp_once_time_auxiliary", False)
                and not str(prop.alphabet).startswith("~")
            ]
            ordinary_model_literals = [
                str(prop.alphabet)
                for prop in (getattr(self, "_sel_prop", None) or [])
                if prop is not None
                and not getattr(prop, "vp_once_time_auxiliary", False)
                and not getattr(prop, "vp_once_obligation", False)
                and not getattr(prop, "vp_once_parent_auxiliary", False)
            ]
            once_time_candidate_literals = list(
                dict.fromkeys(
                    active_once_time_literals + ordinary_model_literals
                )
            )
            blocking_literals = (
                once_time_candidate_literals
                if active_once_time_literals
                else None
            )
            try:
                self.sat_solver.update_formula(
                    blocking_literals=blocking_literals
                )
            except TypeError as exc:
                # Backward-compatible seam for minimal/custom SAT solver
                # adapters which expose the original no-argument method.
                if "blocking_literals" not in str(exc):
                    raise
                self.sat_solver.update_formula()
            nr += 1

        print(f"*******   Repairing Failed ಠ_ಠ with {nr} iteration(s)  *******")
        return None

    def _repair_with_velocity_planning(self) -> Trajectory:
        all_states = self._get_states_with_initial()
        repair_mode = getattr(self, "_vp_repair_mode", "deceleration")
        lanelet_clcs, dt = self._get_lanelet_clcs_and_dt()
        clcs_start_time = time.time()
        trajectory_clcs, ref_path = self._get_shared_trajectory_clcs(all_states)
        self.runtime_breakdown["clcs"] += time.time() - clcs_start_time
        cl_trajectory_before = self._convert_states_to_clcs(all_states, lanelet_clcs)

        initial_s = initial_v = initial_a = None
        initial_s, initial_v, initial_a = (
            self._get_velocity_planning_current_conditions(
                all_states,
                trajectory_clcs,
            )
        )
        if initial_s is None:
            raise AccelerationExitStepInfeasibleError(
                "Velocity planning has no fixed current state."
            )

        constraint_extraction_start_time = time.time()
        trajectory_s_min_cap = None
        trajectory_s_max_cap = None
        if self.config.repair.constraint_mode == 2:
            s_min, s_max, v_min, v_max = self._extract_constraints_from_corridor()
        elif self.config.repair.constraint_mode == 1:
            if any(rule in self.config.repair.rules for rule in ("R_IN1", "R_IN3", "R_IN3_hand_draft", "R_IN4", "R_IN5")):
                (
                    s_min,
                    s_max,
                    v_min,
                    v_max,
                    trajectory_s_min_cap,
                    trajectory_s_max_cap,
                ) = (
                    self._extract_intersection_constraints_manually(
                        all_states,
                        lanelet_clcs,
                        trajectory_clcs,
                        cl_trajectory_before,
                        ref_path,
                    )
                )
            elif any(rule in self.config.repair.rules for rule in ("R_G1", "R_G3", "R_G2")):
                s_min, s_max, v_min, v_max = self._extract_interstate_constraints_manually(
                    all_states,
                    lanelet_clcs,
                    trajectory_clcs,
                )
            else:
                raise ValueError(
                    f"Unsupported rules for constraint extraction: {self.config.repair.rules}"
                )
        else:
            raise ValueError(
                f"Unsupported constraint_mode: {self.config.repair.constraint_mode}"
            )
        self.runtime_breakdown["constraint_extraction"] += time.time() - constraint_extraction_start_time
        if (
            repair_mode == "bridge"
            and os.environ.get("CRREPAIR_VP_PREDICATE_DEBUG")
        ):
            print(
                "* \t<VPRepairer>: bridge extraction actions = "
                f"{getattr(self, '_last_extraction_debug', [])}"
            )

        constraint_conversion_start_time = time.time()
        est_s_min, est_s_max, est_v_min, est_v_max = (
            self._convert_lanelet_constraints_to_trajectory_constraints(
                s_min,
                s_max,
                v_min,
                v_max,
                all_states,
                ref_path,
                lanelet_clcs,
                trajectory_clcs,
                cl_trajectory_before,
                trajectory_s_min_cap=trajectory_s_min_cap,
                trajectory_s_max_cap=trajectory_s_max_cap,
                # The first bridge prototype uses the same simple
                # longitudinal (s, v, a) system for reachability and LP
                # feasibility.  A curvature-dependent velocity envelope is
                # state/path dependent and would make the box predecessor and
                # optimizer use different dynamics.
                apply_curvature_limits=(repair_mode != "bridge"),
            )
        )
        self.runtime_breakdown["constraint_conversion"] += time.time() - constraint_conversion_start_time

        # Both repair modes minimize their change relative to the recorded ego
        # trajectory.  Temporal proposition steps determine every conflict
        # bound directly; acceleration has no separate reference-profile sweep.
        s_hat = self._build_reference_longitudinal_positions(
            all_states, trajectory_clcs
        )
        future_states = [
            state for state in all_states if int(state.time_step) > int(self._tc)
        ]
        v_hat = np.asarray(
            [max(0.0, float(state.velocity)) for state in future_states],
            dtype=float,
        )
        if len(v_hat) != len(s_hat):
            raise RuntimeError(
                "Recorded position and velocity references have different horizons: "
                f"len(s_hat)={len(s_hat)}, len(v_hat)={len(v_hat)}."
            )
        # Cartesian positions and reported longitudinal velocities in recorded
        # data can differ slightly from the discrete trapezoidal VP dynamics.
        # Build the dynamically consistent position trace induced by the
        # recorded velocities.  Relax only the inconsistent side of the
        # directional bound: deceleration keeps the larger upper reference,
        # while acceleration keeps the smaller lower reference.  The repaired
        # trajectory remains strictly one-sided relative to this feasible
        # longitudinal representation of the recorded motion.
        if initial_s is not None and initial_v is not None and len(s_hat):
            integrated_s_hat = np.empty(len(s_hat), dtype=float)
            previous_s = float(initial_s)
            previous_v = max(0.0, float(initial_v))
            for index, recorded_v in enumerate(v_hat):
                current_v = max(0.0, float(recorded_v))
                previous_s += 0.5 * (previous_v + current_v) * dt
                integrated_s_hat[index] = previous_s
                previous_v = current_v
            if repair_mode == "deceleration":
                s_hat = np.maximum(
                    np.asarray(s_hat, dtype=float), integrated_s_hat
                )
            elif repair_mode == "acceleration":
                s_hat = np.minimum(
                    np.asarray(s_hat, dtype=float), integrated_s_hat
                )
        if repair_mode == "deceleration" and initial_s is not None:
            # A stopped recorded vehicle can jitter a few millimetres
            # backwards after projection.  Such a sample must not become an
            # upper bound below the fixed current state.  The physical VP
            # trajectory remains monotone because velocity is non-negative.
            s_hat = np.maximum.accumulate(
                np.maximum(np.asarray(s_hat, dtype=float), float(initial_s))
            )
            # A recorded trajectory may itself brake harder than the configured
            # longitudinal dynamics permit.  Once the state at tc is fixed,
            # no physically feasible repair can remain below such a reference.
            # Raise only those impossible samples to the minimum dynamically
            # reachable progress; the ordinary recorded reference remains the
            # upper envelope everywhere else.
            reachable_s_min, _ = self._longitudinal_reachable_s_intervals(
                all_states, trajectory_clcs, len(s_hat)
            )
            s_hat = np.maximum(s_hat, reachable_s_min)
        amin, amax, jmin, jmax = self._get_longitudinal_planning_limits()
        if repair_mode == "acceleration":
            smoothing_jerk_limit = max(
                0.0,
                float(
                    self.config.repair.acceleration_smoothing_jerk_limit
                ),
            )
            if smoothing_jerk_limit > 0.0:
                jmin = max(float(jmin), -smoothing_jerk_limit)
                jmax = min(float(jmax), smoothing_jerk_limit)
            est_v_max = np.minimum(
                np.asarray(est_v_max, dtype=float),
                float(self.config.vehicle.qp_veh_config.v_lon_max),
            ).tolist()

        terminal_a = None
        if repair_mode == "bridge":
            boxes = self._get_bridge_reachability_boxes(
                all_states, trajectory_clcs, dt
            )
            first_index = int(self._tc - all_states[0].time_step) + 1
            bridge_lower = boxes.intersection_lower[first_index:]
            bridge_upper = boxes.intersection_upper[first_index:]
            if len(bridge_lower) != len(s_hat):
                raise RuntimeError(
                    "Bridge reachable-set horizon does not match the LP "
                    f"horizon: {len(bridge_lower)} != {len(s_hat)}."
                )
            empty = np.flatnonzero(np.any(bridge_lower > bridge_upper, axis=1))
            if len(empty):
                absolute_steps = [
                    int(self._tc) + 1 + int(index) for index in empty
                ]
                raise RuntimeError(
                    "Bridge forward/backward reachable boxes have empty "
                    f"intersections at time steps {absolute_steps}."
                )

            est_s_min = np.maximum(
                np.asarray(est_s_min, dtype=float), bridge_lower[:, 0]
            )
            est_s_max = np.minimum(
                np.asarray(est_s_max, dtype=float), bridge_upper[:, 0]
            )
            est_v_min = np.maximum(
                np.asarray(est_v_min, dtype=float), bridge_lower[:, 1]
            )
            est_v_max = np.minimum(
                np.asarray(est_v_max, dtype=float), bridge_upper[:, 1]
            )

            if len(s_hat):
                terminal_s = float(s_hat[-1])
                terminal_v = float(v_hat[-1])
                terminal_s_tolerance = max(
                    0.0,
                    float(
                        getattr(
                            self.config.repair,
                            "bridge_terminal_position_tolerance",
                            0.0,
                        )
                    ),
                )
                terminal_v_tolerance = max(
                    0.0,
                    float(
                        getattr(
                            self.config.repair,
                            "bridge_terminal_velocity_tolerance",
                            0.0,
                        )
                    ),
                )
                tolerance = 1.0e-7
                if not (
                    bridge_lower[-1, 0] - tolerance
                    <= terminal_s
                    <= bridge_upper[-1, 0] + tolerance
                    and bridge_lower[-1, 1] - tolerance
                    <= terminal_v
                    <= bridge_upper[-1, 1] + tolerance
                ):
                    raise RuntimeError(
                        "The fixed bridge terminal state violates the "
                        "forward/backward reachable-set bounds: "
                        f"terminal_s={terminal_s}, "
                        f"terminal_v={terminal_v}, "
                        "bridge_s="
                        f"[{bridge_lower[-1, 0]}, {bridge_upper[-1, 0]}], "
                        "bridge_v="
                        f"[{bridge_lower[-1, 1]}, {bridge_upper[-1, 1]}]."
                    )
                # Keep the endpoint in a small configured neighbourhood of the
                # recorded position and speed.  With zero tolerances this is
                # exactly the original hard endpoint behavior.
                est_s_min[-1] = max(
                    float(est_s_min[-1]),
                    terminal_s - terminal_s_tolerance,
                )
                est_s_max[-1] = min(
                    float(est_s_max[-1]),
                    terminal_s + terminal_s_tolerance,
                )
                est_v_min[-1] = max(
                    float(est_v_min[-1]),
                    terminal_v - terminal_v_tolerance,
                )
                est_v_max[-1] = min(
                    float(est_v_max[-1]),
                    terminal_v + terminal_v_tolerance,
                )
                if (
                    est_s_min[-1] > est_s_max[-1]
                    or est_v_min[-1] > est_v_max[-1]
                ):
                    raise RuntimeError(
                        "The configured bridge terminal tolerance has an "
                        "empty intersection with the reachable/corridor "
                        "bounds."
                    )
                if bool(
                    getattr(
                        self.config.repair,
                        "bridge_fix_terminal_acceleration",
                        True,
                    )
                ):
                    terminal_a = float(self._bridge_terminal_acceleration)
        s0, v0 = self._get_velocity_planning_initial_conditions(
            all_states,
            trajectory_clcs,
        )
        if initial_s is not None or not (
            self.config.repair.rules == ["R_G3"]
            and self._initial_conditions_within_bounds(
                s0,
                v0,
                est_s_min,
                est_s_max,
                est_v_min,
                est_v_max,
            )
        ):
            s0, v0 = None, None

        lp_start_time = time.time()

        solve_kwargs = dict(
            dt=dt,
            s_hat=s_hat,
            v_hat=v_hat,
            vmin=np.asarray(est_v_min),
            vmax=np.asarray(est_v_max),
            smin=np.asarray(est_s_min),
            smax=np.asarray(est_s_max),
            amin=amin,
            amax=amax,
            jmin=jmin,
            jmax=jmax,
            time_offset=int(self._tc) + 1,
            s0=s0,
            v0=v0,
            repair_mode=repair_mode,
            initial_s=initial_s,
            initial_v=initial_v,
            initial_a=initial_a,
            terminal_a=terminal_a,
        )
        try:
            sol = self._solve_velocity_planning_lp(**solve_kwargs)
        except Exception as exc:
            # A failed (infeasible) solve is LP work too: record it before
            # re-raising, otherwise failing repairs look cheaper than they are.
            self.runtime_breakdown["lp"] += time.time() - lp_start_time
            if (
                repair_mode in {"acceleration", "bridge"}
                and os.environ.get("CRREPAIR_VP_PREDICATE_DEBUG")
            ):
                print(
                    f"* \t<VPRepairer>: {repair_mode} LP input diagnostics: "
                    f"initial_s={initial_s}, initial_v={initial_v}, "
                    f"initial_a={initial_a}, amin={amin}, amax={amax}, "
                    f"jmin={jmin}, jmax={jmax}, "
                    f"smin={np.asarray(est_s_min).round(6).tolist()}, "
                    f"smax={np.asarray(est_s_max).round(6).tolist()}, "
                    f"vmin={np.asarray(est_v_min).round(6).tolist()}, "
                    f"vmax={np.asarray(est_v_max).round(6).tolist()}, "
                    f"safe_distance_linearization="
                    f"{getattr(self, '_last_rg1_safe_distance_linearization_debug', [])}, "
                    f"temporal={getattr(self, '_last_temporal_expansion_debug', [])}, "
                    f"implication_anchors="
                    f"{getattr(self, '_last_implication_anchor_debug', {})}"
                    f", solver_error={exc}"
                )
            if repair_mode in {"acceleration", "bridge"}:
                raise AccelerationExitStepInfeasibleError(
                    f"{repair_mode.capitalize()} LP is infeasible for the "
                    "selected temporal constraints."
                )
            raise

        self.runtime_breakdown["lp"] += time.time() - lp_start_time
        if os.environ.get("CRREPAIR_VP_PREDICATE_DEBUG"):
            self._last_constraint_debug = {
                "repair_mode": repair_mode,
                "extraction": getattr(self, "_last_extraction_debug", []),
                "s_hat": np.asarray(s_hat, dtype=float).round(9).tolist(),
                "s_min": np.asarray(est_s_min, dtype=float).round(9).tolist(),
                "s_max": np.asarray(est_s_max, dtype=float).round(9).tolist(),
                "solution_s": np.asarray(sol["s"], dtype=float).round(9).tolist(),
                "solution_v": np.asarray(sol["v"], dtype=float).round(9).tolist(),
            }

        trajectory_build_start_time = time.time()
        repaired_trajectory = self._build_repaired_trajectory(
            all_states,
            trajectory_clcs,
            sol["s"],
            sol["v"],
            dt,
        )
        self.runtime_breakdown["trajectory_build"] += time.time() - trajectory_build_start_time
        return repaired_trajectory
