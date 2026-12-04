"""Rejoin repair without the second (smoothing) LP, as a runtime patch.

The LP of the original code (``VPOptimization._solve_velocity_planning_lp_uncached``)
has, in the bridge and acceleration modes, two stages: (1) minimize the L1
position deviation from the original trajectory; (2) keeping that deviation
within a tolerance of its optimum, minimize the absolute velocity changes and
second differences (acceleration and jerk smoothing).  Stage 2 needs one
auxiliary variable per step for each of the two smoothing terms and a second
LP solve.

``install()`` recompiles the function from its own source so that, in the
bridge mode with ``repairer.bridge_lp_smoothing = False``, the smoothing
auxiliaries and their rows are not created and stage 2 is skipped: the
repair returns the stage-1 solution (an L1-optimal, possibly bang-bang
profile).  Every other mode (the one-sided repair) and ``bridge_lp_smoothing =
True`` (the default) are unchanged.  The original file is not modified.
"""

import inspect
import textwrap

# (old, new) on the original, indented source; each must occur exactly once.
_REPLACEMENTS = (
    (
        "n_delta_acceleration = T if use_reference_deviation else 0\n",
        "n_delta_acceleration = T if use_reference_deviation and _lp_smoothing(self, repair_mode) else 0\n",
    ),
    (
        "n_delta_jerk = max(0, T - 1) if use_reference_deviation else 0\n",
        "n_delta_jerk = max(0, T - 1) if use_reference_deviation and _lp_smoothing(self, repair_mode) else 0\n",
    ),
    (
        "            for t in range(T):\n"
        "                if t == 0:\n"
        "                    if initial_v is None:\n"
        "                        continue\n"
        "                    previous_velocity = float(initial_v)\n",
        "            for t in (range(T) if n_delta_acceleration else ()):\n"
        "                if t == 0:\n"
        "                    if initial_v is None:\n"
        "                        continue\n"
        "                    previous_velocity = float(initial_v)\n",
    ),
    (
        "            if T >= 2 and initial_v is not None:\n"
        "                initial_acceleration = float(initial_a or 0.0)\n",
        "            if n_delta_jerk and T >= 2 and initial_v is not None:\n"
        "                initial_acceleration = float(initial_a or 0.0)\n",
    ),
    (
        "            for t in range(T - 2):\n"
        "                row = np.zeros(n_x)\n"
        "                row[v_idx(t)] = 1.0\n"
        "                row[v_idx(t + 1)] = -2.0\n"
        "                row[v_idx(t + 2)] = 1.0\n"
        "                row[delta_jerk_idx(t + 1)] = -1.0\n",
        "            for t in (range(T - 2) if n_delta_jerk else ()):\n"
        "                row = np.zeros(n_x)\n"
        "                row[v_idx(t)] = 1.0\n"
        "                row[v_idx(t + 1)] = -2.0\n"
        "                row[v_idx(t + 2)] = 1.0\n"
        "                row[delta_jerk_idx(t + 1)] = -1.0\n",
    ),
)


def _lp_smoothing(repairer, repair_mode):
    """Whether this LP keeps the smoothing stage."""
    return repair_mode != "bridge" or bool(getattr(repairer, "bridge_lp_smoothing", True))


def install():
    """Patch the LP so that ``bridge_lp_smoothing = False`` skips smoothing."""
    from crrepairer.repairer.vp import optimization

    cls = optimization.VPOptimization
    original = cls._solve_velocity_planning_lp_uncached
    if getattr(original, "_no_smoothing_patch", False):
        return
    source = inspect.getsource(original)
    for old, new in _REPLACEMENTS:
        if source.count(old) != 1:
            raise RuntimeError(f"lp_no_smoothing: expected one occurrence of {old[:60]!r}")
        source = source.replace(old, new)
    namespace = dict(vars(optimization))
    namespace["_lp_smoothing"] = _lp_smoothing
    exec(compile(textwrap.dedent(source), inspect.getsourcefile(original), "exec"), namespace)
    patched = namespace[original.__name__]
    patched._no_smoothing_patch = True
    patched.__doc__ = (original.__doc__ or "") + "\n\n(bridge_lp_smoothing: connectback_demo/lp_no_smoothing.py)"
    cls._solve_velocity_planning_lp_uncached = patched
