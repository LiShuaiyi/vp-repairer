"""LP objective variants for rejoin at T (``run_rejoin_scan.py --objective``).

The bridge LP keeps its constraints; only the objective changes, so LP
feasibility is the same as with the original objective (except ``residual``,
which shifts the dynamics rows by the nominal's own integration error).  The
original LP is built by ``_solve_velocity_planning_lp_uncached`` with its
objective inside the function, so this module intercepts its ``linprog`` calls
instead of duplicating the several hundred lines of constraints.

Variant options:

* ``weights``: per-step weight of the deviation (normalized to mean 1).
* ``velocity_weight``: adds ``|v_k - v_nom_k|`` to the primary objective.
* ``smoothing``: ``"absolute"`` is the original second stage (own acceleration
  and jerk), ``"nominal"`` penalizes the difference to the nominal's, ``None``
  skips the second stage.
* ``residual``: adds the nominal's integration residual to the dynamics between
  LP states, so zero deviation can be maintained once reached.  The row from the
  fixed state at tc stays unchanged: shifting it moves the first state out of
  the reachability tube, which was built without residuals, and can make the LP
  infeasible.
* ``tolerance``: (absolute, relative) slack of the primary objective in the
  second stage; the original is (3.0, 0.35).
"""

from types import SimpleNamespace

import numpy as np

import crrepairer.repairer.vp.optimization as optimization


def linear_weights(T):
    return np.arange(1, T + 1, dtype=float)


def quadratic_weights(T):
    return np.arange(1, T + 1, dtype=float) ** 2


def geometric_weights(T, ratio=1.1):
    return ratio ** np.arange(T, dtype=float)


VARIANTS = {
    # Same objective as the original through the interception (consistency check).
    "wrapper_check": {},
    "no_smooth": {"smoothing": None},
    "nominal_smooth": {"smoothing": "nominal"},
    "residual_velocity": {"smoothing": "nominal", "residual": True, "velocity_weight": 1.0},
    "weight_linear": {"smoothing": "nominal", "residual": True, "velocity_weight": 1.0,
                      "weights": linear_weights},
    "weight_quadratic": {"smoothing": "nominal", "residual": True, "velocity_weight": 1.0,
                         "weights": quadratic_weights},
    "weight_geometric": {"smoothing": "nominal", "residual": True, "velocity_weight": 1.0,
                         "weights": geometric_weights},
    "weight_geometric_tight": {"smoothing": "nominal", "residual": True, "velocity_weight": 1.0,
                               "weights": geometric_weights, "tolerance": (0.3, 0.05)},
    "weight_geometric_tight_no_residual": {"smoothing": "nominal", "velocity_weight": 1.0,
                                           "weights": geometric_weights, "tolerance": (0.3, 0.05)},
}


def solve_objective_variant(lp, variant, T, s_hat, v_hat):
    """Solve the two LP stages of ``variant`` on the original LP data ``lp``."""
    A_ub = np.asarray(lp["A_ub"], dtype=float)
    b_ub = np.asarray(lp["b_ub"], dtype=float).copy()
    A_eq = np.asarray(lp["A_eq"], dtype=float)
    b_eq = np.asarray(lp["b_eq"], dtype=float).copy()
    bounds = list(lp["bounds"])
    n_x = A_ub.shape[1]
    nominal = np.concatenate((s_hat, v_hat))
    delta_s, delta_a, delta_j = 2 * T, 3 * T, 4 * T

    if variant.get("residual"):
        # The T - 1 dynamics rows come first in A_eq (see the LP construction).
        b_eq[:T - 1] = A_eq[:T - 1, :2 * T] @ nominal
    if variant.get("smoothing", "absolute") == "nominal":
        rows = np.flatnonzero(np.any(A_ub[:, delta_a:n_x] < 0.0, axis=1))
        b_ub[rows] = A_ub[rows, :2 * T] @ nominal

    weights_fn = variant.get("weights")
    weights = np.ones(T) if weights_fn is None else np.asarray(weights_fn(T), dtype=float)
    weights = weights * T / weights.sum()
    velocity_weight = float(variant.get("velocity_weight", 0.0))
    extra = T if velocity_weight else 0
    n_all = n_x + extra
    objective = np.zeros(n_all)
    objective[delta_s:delta_s + T] = weights
    if extra:
        objective[n_x:] = velocity_weight * weights
        rows = np.zeros((2 * T, n_all))
        for t in range(T):
            rows[2 * t, T + t] = 1.0
            rows[2 * t, n_x + t] = -1.0
            rows[2 * t + 1, T + t] = -1.0
            rows[2 * t + 1, n_x + t] = -1.0
        A_ub = np.vstack((np.hstack((A_ub, np.zeros((A_ub.shape[0], extra)))), rows))
        b_ub = np.concatenate((b_ub, np.ravel(np.column_stack((v_hat, -v_hat)))))
        A_eq = np.hstack((A_eq, np.zeros((A_eq.shape[0], extra))))
        bounds = bounds + [(0.0, None)] * extra

    result = _ORIGINAL_LINPROG(c=objective, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                               bounds=bounds, method="highs")
    if not result.success:
        return result
    x = result.x
    if variant.get("smoothing", "absolute") is not None:
        absolute, relative = variant.get("tolerance", (3.0, 0.35))
        limit = float(result.fun) + max(absolute, relative * max(1.0, abs(float(result.fun))))
        second = np.zeros(n_all)
        second[delta_a:delta_j] = 1.0
        second[delta_j:n_x] = float(lp["jerk_weight"])
        second_result = _ORIGINAL_LINPROG(
            c=second, A_ub=np.vstack((A_ub, objective)), b_ub=np.append(b_ub, limit),
            A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if second_result.success:
            x = second_result.x
    return SimpleNamespace(success=True, message="", fun=float(result.fun), x=x[:n_x])


_ORIGINAL_LINPROG = optimization.linprog


def objective_repairer(base, name):
    """Subclass of the repairer ``base`` solving bridge LPs with variant ``name``."""
    variant = VARIANTS[name]

    class ObjectiveVariantRepairer(base):
        def _solve_velocity_planning_lp_uncached(self, **kwargs):
            if kwargs.get("repair_mode") != "bridge":
                return super()._solve_velocity_planning_lp_uncached(**kwargs)
            s_hat = np.asarray(kwargs["s_hat"], dtype=float)
            v_hat = np.asarray(kwargs["v_hat"], dtype=float)
            jerk_weight = float(self.config.repair.acceleration_smoothing_jerk_weight)
            solved = []

            def intercept(**lp):
                # First call: the primary LP; both stages are solved here.  The
                # original then asks for its own second stage: return the same.
                if not solved:
                    solved.append(solve_objective_variant(
                        {**lp, "jerk_weight": jerk_weight}, variant, len(s_hat),
                        s_hat, v_hat))
                return solved[0]

            optimization.linprog = intercept
            try:
                return super()._solve_velocity_planning_lp_uncached(**kwargs)
            finally:
                optimization.linprog = _ORIGINAL_LINPROG

    return ObjectiveVariantRepairer
