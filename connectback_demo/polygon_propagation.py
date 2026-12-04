"""Exact 2-D (s, v) polygon reachability on top of the interval propagation.

The interval box of ``propagate_intervals`` loses the correlation between
position and speed: a coupled safe-distance row ``s_k + c v_k <= u`` is
tightened with opposite corners (``s`` at its maximum assuming the lowest
speed, ``v`` at its maximum assuming the rearmost position).

Here the reachable set in the (s_k, v_k) plane is a convex polygon:

    F_0 = {(s_0, v_0)}
    F_k = (M F_{k-1}  (+)  {(dt^2/2 a, dt a) : a in [aL_k, aU_k]})  clipped by
          s/v bounds, coupled rows (and the pinned terminal at k = n),

with ``M = [[1, dt], [0, 1]]`` (trapezoidal position update
``s_k = s_{k-1} + dt v_{k-1} + dt^2/2 a_k``).  ``aL_k, aU_k`` are the
converged interval bounds of ``a_k``, which already contain the jerk limits
(and the RG2 acceleration lower bounds); only the jerk coupling *between*
consecutive accelerations is dropped.  Every step is therefore an outer
approximation of the LP's feasible (s_k, v_k) set, and an empty polygon (or a
terminal point outside ``F_n``) proves the LP infeasible.

Soundness margins: every half-plane is relaxed by ``eps`` before clipping, so
floating point rounding can only enlarge the polygon.  No LP is solved.
"""

import math


def limit_memory(gigabytes=6.0):
    """Cap this process's address space so a runaway polytope cannot exhaust RAM.

    Allocations beyond the cap raise ``MemoryError`` (handled by the callers as
    "unknown") instead of triggering the system OOM killer.
    """
    import resource

    limit = int(float(gigabytes) * 1024 ** 3)
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)
    resource.setrlimit(resource.RLIMIT_AS, (limit, hard))


def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def convex_hull(points):
    """Monotone chain; returns CCW hull (may be 1 or 2 points when degenerate)."""
    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def clip(poly, a, b, c, eps):
    """Keep {x : a x0 + b x1 <= c + eps} of a convex polygon (vertex list)."""
    c = c + eps
    if not poly:
        return poly
    if len(poly) == 1:
        p = poly[0]
        return poly if a * p[0] + b * p[1] <= c else []
    out = []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        fp, fq = a * p[0] + b * p[1] - c, a * q[0] + b * q[1] - c
        if fp <= 0:
            out.append(p)
        if (fp < 0 < fq) or (fq < 0 < fp):
            t = fp / (fp - fq)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return convex_hull(out)


INFLATE = 1.0e-6
_CUBE = None


def _inflate(points):
    """Minkowski sum with a cube of half-width ``INFLATE`` (outer approximation)."""
    import numpy as np

    global _CUBE
    if _CUBE is None:
        _CUBE = np.array([[x, y, z] for x in (-INFLATE, INFLATE) for y in (-INFLATE, INFLATE)
                          for z in (-INFLATE, INFLATE)])
    return (points[:, None, :] + _CUBE[None, :, :]).reshape(-1, 3)


def _box_corners(points, pad=INFLATE):
    """Corners of the axis-aligned bounding box (padded): always a superset."""
    import numpy as np

    lo, hi = points.min(axis=0) - pad, points.max(axis=0) + pad
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def _robust_hull(points):
    """``(points', hull)`` with conv(points') ⊇ conv(points) and a valid qhull hull.

    Fallback chain, each step only enlarging the set (so emptiness results
    stay sound): the points themselves; inflated by a tiny cube (flat sets);
    the template outer approximation; the padded bounding box.  The last two
    are only reached on qhull precision failures.
    """
    from scipy.spatial import ConvexHull, QhullError

    candidates = (lambda: points, lambda: _inflate(points),
                  lambda: _inflate(template_outer(points)), lambda: _box_corners(points))
    for make in candidates:
        try:
            pts = make()
            return pts, ConvexHull(pts)
        except (QhullError, ValueError):
            continue
    raise RuntimeError("no hull could be built")  # unreachable: the box is full-dimensional


def _prune(points):
    """Vertices and hull of (an outer approximation of) conv(points) (3-D).

    A flat (lower-dimensional) set is first inflated by a tiny cube so that the
    hull is full-dimensional (see ``_robust_hull``).  This only enlarges the
    set, so emptiness results stay sound, and it keeps the vertex count bounded
    (no all-pairs fallback, which used to exhaust memory on thin sets such as
    the pinned terminal).
    """
    import numpy as np

    points = np.unique(np.round(points, 12), axis=0)
    if len(points) <= 1:
        return points, None
    pts, hull = _robust_hull(points)
    return pts[hull.vertices], hull


def _clip3(points, normal, offset, eps):
    """{x in conv(points) : normal . x <= offset + eps} as a vertex set.

    Vertices of the clipped polytope are inside vertices plus intersections of
    edges with the plane.  Edges are taken from the hull triangulation (facet
    diagonals only add points that lie inside the clipped set); for degenerate
    sets every vertex pair is used.
    """
    import numpy as np

    offset = offset + eps
    f = points @ normal - offset
    if np.all(f <= 0):
        return points
    if np.all(f > 0):
        return points[:0]
    points, hull = _prune(points)
    f = points @ normal - offset
    if hull is None:  # single point
        return points[f <= 0]
    else:
        # hull.simplices index the array the hull was built on; remap them to
        # positions in the pruned vertex array.
        inverse = np.full(len(hull.points), -1, dtype=np.int64)
        inverse[hull.vertices] = np.arange(len(hull.vertices))
        tri = inverse[hull.simplices]
        edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]]), axis=1)
        pairs = np.unique(edges[:, 0] * len(points) + edges[:, 1])
        pairs = np.column_stack([pairs // len(points), pairs % len(points)])
    keep = [points[f <= 0]]
    if len(pairs):
        fi, fj = f[pairs[:, 0]], f[pairs[:, 1]]
        cross = (fi < 0) & (fj > 0) | (fi > 0) & (fj < 0)
        if np.any(cross):
            p, q = points[pairs[cross, 0]], points[pairs[cross, 1]]
            t = (fi[cross] / (fi[cross] - fj[cross]))[:, None]
            keep.append(p + t * (q - p))
    out = np.concatenate(keep) if keep else points[:0]
    return out


def _clip_ordered(poly, a, b, c, eps):
    """Sutherland-Hodgman clip of a CCW convex polygon; the result stays ordered."""
    c = c + eps
    n = len(poly)
    if n == 0:
        return poly
    out = []
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        fp, fq = a * p[0] + b * p[1] - c, a * q[0] + b * q[1] - c
        if fp <= 0:
            out.append(p)
        if (fp < 0 < fq) or (fq < 0 < fp):
            t = fp / (fp - fq)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return [p for i, p in enumerate(out) if i == 0 or p != out[i - 1]]


def _unit_directions():
    """26 directions with entries in {-1, 0, 1} (normalized coordinates)."""
    import itertools

    import numpy as np

    dirs = [d for d in itertools.product((-1.0, 0.0, 1.0), repeat=3) if any(d)]
    return np.array(dirs, dtype=float)


_DIRECTIONS = None


def template_outer(points, extra_normals=(), eps=1.0e-7):
    """Outer approximation of conv(points) by a template polytope (no LP).

    Directions: 26 lattice directions in coordinates normalized by the current
    extent of the set, plus ``extra_normals`` (e.g. the active coupled rows).
    The support value of a V-polytope in a direction is the maximum over its
    vertices, so ``{x : d . x <= h_d + eps}`` contains conv(points) exactly
    when every vertex satisfies it; the vertices of the template polytope are
    then obtained by a half-space intersection around the centroid.  Returns
    the input unchanged if the set is flat or the intersection fails (always
    sound: the result is a superset of conv(points)).
    """
    import numpy as np
    from scipy.spatial import HalfspaceIntersection, QhullError

    global _DIRECTIONS
    if _DIRECTIONS is None:
        _DIRECTIONS = _unit_directions()
    span = points.max(axis=0) - points.min(axis=0)
    if np.any(span <= 1.0e-9):
        return points
    dirs = _DIRECTIONS / span  # normalized-coordinate directions mapped back
    if len(extra_normals):
        dirs = np.vstack([dirs, np.asarray(extra_normals, dtype=float)])
    h = (points @ dirs.T).max(axis=0)
    slack = eps * (1.0 + np.abs(h))
    halfspaces = np.hstack([dirs, -(h + slack)[:, None]])
    centre = points.mean(axis=0)
    try:
        hs = HalfspaceIntersection(halfspaces, centre)
    except (QhullError, ValueError):
        return points
    vertices = hs.intersections
    if not np.all(np.isfinite(vertices)):
        return points
    return vertices


def _full_dim_equations(points):
    """Hull facets ``n . x + off <= 0`` of (an outer approximation of) conv(points).

    Flat sets are inflated (see ``_robust_hull``).  Enlarging the set keeps an
    empty intersection with it a proof of an empty intersection.
    """
    import numpy as np

    pts = np.unique(np.round(points, 12), axis=0)
    if len(pts) == 1:
        pts = _inflate(pts)
    return _robust_hull(pts)[1].equations


def _forward_step(pts, k, dt, jmin, jmax, a_bounds, skip_jerk_steps):
    import numpy as np

    A = np.array([[1.0, dt, 0.5 * dt * dt], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
    B = np.array([0.5 * dt ** 3, dt * dt, dt])
    if k in skip_jerk_steps:
        aL, aU = a_bounds[k]
        base = np.column_stack([pts[:, 0] + dt * pts[:, 1], pts[:, 1], np.zeros(len(pts))])
        d = np.array([0.5 * dt * dt, dt, 1.0])
        return np.concatenate([base + aL * d, base + aU * d])
    moved = pts @ A.T
    return np.concatenate([moved + jmin * B, moved + jmax * B])


def _backward_step(pts, k, dt, jmin, jmax, a_prev_bounds, skip_jerk_steps):
    """Predecessors at k-1 of the states ``pts`` at k (dynamics only)."""
    import numpy as np

    A_inv = np.linalg.inv(np.array([[1.0, dt, 0.5 * dt * dt], [0.0, 1.0, dt], [0.0, 0.0, 1.0]]))
    B = np.array([0.5 * dt ** 3, dt * dt, dt])
    if k in skip_jerk_steps:
        # a_k is free: v_{k-1} = v_k - dt a_k, s_{k-1} = s_k - dt v_{k-1} - dt^2/2 a_k,
        # and a_{k-1} is unconstrained by a_k.
        v_prev = pts[:, 1] - dt * pts[:, 2]
        s_prev = pts[:, 0] - dt * v_prev - 0.5 * dt * dt * pts[:, 2]
        base = np.column_stack([s_prev, v_prev, np.zeros(len(pts))])
        lo, hi = a_prev_bounds
        return np.concatenate([base + [0.0, 0.0, lo], base + [0.0, 0.0, hi]])
    return np.concatenate([(pts - jmin * B) @ A_inv.T, (pts - jmax * B) @ A_inv.T])


def _clip_all(pts, planes, eps):
    import numpy as np

    for normal, offset in planes:
        if not math.isfinite(offset):
            continue
        pts = _clip3(pts, np.asarray(normal, dtype=float), float(offset), eps)
        if len(pts) == 0:
            return pts
    return pts


# Numerical slack for the facets of conv(pts) itself (qhull's facets are exact
# up to rounding; constraint planes get the larger ``eps``).  Relaxing every
# facet by ``eps`` would split each vertex into a cluster and blow up the
# vertex count from step to step.
FACET_SLACK = 1.0e-10


def _clip_prism(pts, sv_planes, a_range, eps):
    """``conv(pts) ∩ {(s, v) ∈ C} ∩ {a ∈ a_range}`` with two qhull calls.

    ``C`` is the polygon given by ``sv_planes`` (rows ``(a, b, c)``:
    ``a s + b v <= c``), i.e. the constraint set is a prism along ``a``.
    1. Facets of ``P = conv(pts)`` (one hull).
    2. Project ``P`` onto (s, v) and clip the projection by ``C`` in 2-D.  An
       empty result proves ``P ∩ prism = ∅`` (projection of an intersection
       with a prism equals the intersection of the projection with its base).
    3. Interior point: the centroid of that 2-D set and the midpoint of the
       fibre of ``P`` over it (intersected with ``a_range``).  No LP.
    4. One half-space intersection for all constraints.
    Every half-space is relaxed by ``eps`` (outer approximation, sound).
    Returns the vertex array, an empty array, or ``None`` when a degenerate
    case requires the plane-by-plane fallback.
    """
    import numpy as np
    from scipy.spatial import ConvexHull, HalfspaceIntersection, QhullError

    aL, aU = a_range
    try:
        pts_h, hull = _robust_hull(np.unique(np.round(pts, 12), axis=0))
    except RuntimeError:
        return None
    eq = hull.equations  # n . x + d <= 0, unit normals
    proj = pts_h[hull.vertices][:, :2]
    try:
        poly = [tuple(p) for p in proj[ConvexHull(proj).vertices]]
    except (QhullError, ValueError):
        return None
    for a, b, c in sv_planes:
        if not math.isfinite(c):
            continue
        poly = _clip_ordered(poly, a, b, c, eps)
        if not poly:
            return np.zeros((0, 3))
    if len(poly) < 3:
        return None
    centre = np.mean(np.asarray(poly), axis=0)
    # Fibre of P over the centre: n_a a <= -d - n_s s - n_v v for every facet.
    rhs = -eq[:, 3] - eq[:, 0] * centre[0] - eq[:, 1] * centre[1]
    na = eq[:, 2]
    up = na > 1.0e-12
    lo = na < -1.0e-12
    flat = ~(up | lo)
    if np.any(rhs[flat] < -1.0e-9):
        return None
    a_hi = min(aU, np.min(rhs[up] / na[up])) if np.any(up) else aU
    a_lo = max(aL, np.max(rhs[lo] / na[lo])) if np.any(lo) else aL
    if not (a_hi - a_lo > 1.0e-9):
        return None
    interior = np.array([centre[0], centre[1], 0.5 * (a_lo + a_hi)])
    halfspaces = [np.hstack([eq[:, :3], (eq[:, 3] - FACET_SLACK)[:, None]])]
    rows = [[a, b, 0.0, -(c + eps)] for a, b, c in sv_planes if math.isfinite(c)]
    if math.isfinite(aU):
        rows.append([0.0, 0.0, 1.0, -(aU + eps)])
    if math.isfinite(aL):
        rows.append([0.0, 0.0, -1.0, aL - eps])
    if rows:
        halfspaces.append(np.asarray(rows, dtype=float))
    try:
        hs = HalfspaceIntersection(np.vstack(halfspaces), interior)
    except (QhullError, ValueError):
        return None
    vertices = hs.intersections
    if not np.all(np.isfinite(vertices)):
        return None
    # Merge the near-duplicate vertices that several constraint planes meeting
    # at (almost) one point produce.  The shift (< 1e-9) is two orders of
    # magnitude below the eps relaxation of every constraint plane.
    return np.unique(np.round(vertices, 9), axis=0)


def _bound_planes(sL, sU, vL, vU, aL, aU):
    return [((1, 0, 0), sU), ((-1, 0, 0), -sL), ((0, 1, 0), vU), ((0, -1, 0), -vL),
            ((0, 0, 1), aU), ((0, 0, -1), -aL)]


def catch_up_deadline(initial, terminal_sv, n, dt, amin, amax, jmin, jmax, vmax, s_bounds, v_bounds,
                      a_lower, coupled, skip_jerk_steps=(2,), eps=1.0e-7, max_vertices=150,
                      time_budget=None):
    """First step after which no rule-compliant state can physically rejoin.

    ``F_k``: states at step k reachable from ``initial`` while satisfying the
    extracted rule constraints at steps 1..k (s/v bounds, coupled rows,
    acceleration lower bounds) and the model limits.  ``B_k``: states at step
    k from which the pinned terminal ``(s_T, v_T)`` is reachable under the
    model limits alone (no rule constraints).  ``F_k ∩ B_k = ∅`` means every
    trajectory that obeys the rule up to k can no longer catch up; it is
    monotone in k, and it holds at k = n iff the problem is infeasible.

    Returns ``{"deadline": first such k or None, "rule_empty": first k with
    F_k = ∅ or None, "templated": number of template outer approximations}``.
    Outer approximations (templates, inflation, eps) only enlarge the sets, so
    a reported deadline is sound; ``None`` may also mean "unknown" when the
    time budget runs out (``"timeout": True``).
    """
    import time as _time

    import numpy as np

    deadline_t = None if time_budget is None else _time.perf_counter() + float(time_budget)
    sT, vT = terminal_sv
    phys = {k: (max(amin, a_lower.get(k, -math.inf)), amax) for k in range(1, n + 1)}
    # Backward sets under the model limits only.
    backward = {n: np.array([[sT, vT, amin], [sT, vT, amax]], dtype=float)}
    templated = 0
    for k in range(n, 1, -1):
        pts = _backward_step(backward[k], k, dt, jmin, jmax, (amin, amax), skip_jerk_steps)
        pts = _clip_all(pts, _bound_planes(-math.inf, math.inf, 0.0, vmax, amin, amax), eps)
        if len(pts) == 0:
            return {"deadline": k - 1, "rule_empty": None, "templated": templated, "timeout": False}
        pts, _ = _prune(pts)
        if len(pts) > max_vertices:
            pts = template_outer(pts, eps=eps)
            templated += 1
        backward[k - 1] = pts
    # Forward sets with the rule constraints, tested against B_k.
    pts = np.array([[float(initial[0]), float(initial[1]), float(initial[2])]])
    for k in range(1, n + 1):
        if deadline_t is not None and _time.perf_counter() > deadline_t:
            return {"deadline": None, "rule_empty": None, "templated": templated, "timeout": True}
        pts = _forward_step(pts, k, dt, jmin, jmax, phys, skip_jerk_steps)
        sL, sU = s_bounds[k]
        vL, vU = v_bounds[k]
        aL, aU = phys[k]
        planes = _bound_planes(sL, sU, max(0.0, vL), min(vmax, vU), aL, aU)
        rows = [((1.0, float(c), 0.0), float(ub)) for c, ub in coupled.get(k, ())]
        pts = _clip_all(pts, planes + rows, eps)
        if len(pts) == 0:
            return {"deadline": k, "rule_empty": k, "templated": templated, "timeout": False}
        pts, _ = _prune(pts)
        if len(pts) > max_vertices:
            pts = template_outer(pts, extra_normals=[r[0] for r in rows], eps=eps)
            templated += 1
        # Intersection with B_k: clip a copy by the facets of B_k.
        facets = _full_dim_equations(backward[k])
        meet = _clip_all(pts, [(eq[:3], -eq[3]) for eq in facets], eps)
        if len(meet) == 0:
            return {"deadline": k, "rule_empty": None, "templated": templated, "timeout": False}
    return {"deadline": None, "rule_empty": None, "templated": templated, "timeout": False}


def polytope_feasible(initial, terminal, n, dt, jmin, jmax, a_bounds, s_bounds, v_bounds, coupled,
                      skip_jerk_steps=(2,), eps=1.0e-7, window=None, max_vertices=None, time_budget=None,
                      template=False, fast=True):
    """Forward (s, v, a) polytope pass with jerk as input (exact LP dynamics).

    ``x_k = A x_{k-1} + B j_k`` with ``j_k in [jmin, jmax]``; at
    ``skip_jerk_steps`` (rows the LP does not contain) ``a_k`` is free within
    its bounds.  Clipped by the box bounds on (s, v, a), the coupled rows and
    the pinned terminal.  Returns ``(feasible, empty_step, max_vertices)``.

    ``window``: start ``window`` steps before the end from the box
    ``s/v/a_bounds`` at that step (an outer bound of the feasible states), so
    only the last steps are propagated exactly.  ``max_vertices``: give up
    (report feasible, i.e. "unknown") when a polytope gets larger.  Both keep
    the result sound.
    """
    import numpy as np

    A = np.array([[1.0, dt, 0.5 * dt * dt], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
    B = np.array([0.5 * dt ** 3, dt * dt, dt])
    pts = np.array([[float(initial[0]), float(initial[1]), float(initial[2])]])
    first = 1
    if window is not None and n - int(window) >= 1:
        k0 = n - int(window)
        corners = [(s, v, a) for s in s_bounds[k0] for v in v_bounds[k0] for a in a_bounds[k0]]
        pts = np.array(corners, dtype=float)
        if not np.all(np.isfinite(pts)):
            return True, None, 0
        first = k0 + 1
    widest = len(pts)
    import time as _time

    deadline = None if time_budget is None else _time.perf_counter() + float(time_budget)
    for k in range(first, n + 1):
        if deadline is not None and _time.perf_counter() > deadline:
            return True, None, -widest  # unknown (time budget): treated as feasible
        aL, aU = a_bounds[k]
        if k in skip_jerk_steps:
            base = np.column_stack([pts[:, 0] + dt * pts[:, 1], pts[:, 1], np.zeros(len(pts))])
            d = np.array([0.5 * dt * dt, dt, 1.0])
            pts = np.concatenate([base + aL * d, base + aU * d])
        else:
            moved = pts @ A.T
            pts = np.concatenate([moved + jmin * B, moved + jmax * B])
        sL, sU = s_bounds[k]
        vL, vU = v_bounds[k]
        if k == n and terminal is not None:
            (tsL, tsU), (tvL, tvU) = terminal[0], terminal[1]
            sL, sU, vL, vU = max(sL, tsL), min(sU, tsU), max(vL, tvL), min(vU, tvU)
        planes = [((1, 0, 0), sU), ((-1, 0, 0), -sL), ((0, 1, 0), vU), ((0, -1, 0), -vL),
                  ((0, 0, 1), aU), ((0, 0, -1), -aL)]
        planes += [((1.0, float(c), 0.0), float(ub)) for c, ub in coupled.get(k, ())]
        clipped = None
        if fast:
            sv = [(float(nrm[0]), float(nrm[1]), float(off)) for nrm, off in planes
                  if nrm[2] == 0 and math.isfinite(off)]
            clipped = _clip_prism(pts, sv, (aL, aU), eps)
        if clipped is None:  # plane-by-plane fallback
            pts, _ = _prune(pts)
            for normal, offset in planes:
                if not math.isfinite(offset):
                    continue
                pts = _clip3(pts, np.asarray(normal, dtype=float), float(offset), eps)
                if len(pts) == 0:
                    return False, k, widest
            pts, _ = _prune(pts)
        else:
            # The half-space intersection already returns exactly the vertices.
            pts = clipped
            if len(pts) == 0:
                return False, k, widest
        widest = max(widest, len(pts))
        if max_vertices is not None and len(pts) > max_vertices:
            if not template:
                return True, None, -widest  # unknown (vertex cap): treated as feasible
            # Sound outer approximation with bounded complexity.
            pts = template_outer(pts, extra_normals=[p[0] for p in planes[6:]], eps=eps)
    return True, None, widest


def polygon_feasible(initial, terminal, n, dt, a_bounds, s_bounds, v_bounds, coupled, eps=1.0e-7,
                     max_vertices=None):
    """Forward (s, v) polygon pass.  Returns ``(feasible, empty_step, max_vertices)``.

    ``a_bounds[k] = (aL, aU)``, ``s_bounds[k]``/``v_bounds[k]`` intervals,
    ``coupled[k]`` rows ``(c, ub)`` meaning ``s_k + c v_k <= ub``;
    ``terminal = ((sL, sU), (vL, vU), _)`` applied at step n (or None).
    """
    poly = [(float(initial[0]), float(initial[1]))]
    h = 0.5 * dt * dt
    widest = 1
    for k in range(1, n + 1):
        aL, aU = a_bounds[k]
        if aL > aU + eps:
            return False, k, widest
        moved = [(s + dt * v, v) for s, v in poly]
        lo = [(s + h * aL, v + dt * aL) for s, v in moved]
        hi = [(s + h * aU, v + dt * aU) for s, v in moved]
        poly = convex_hull(lo + hi)
        sL, sU = s_bounds[k]
        vL, vU = v_bounds[k]
        if k == n and terminal is not None:
            (tsL, tsU), (tvL, tvU) = terminal[0], terminal[1]
            sL, sU, vL, vU = max(sL, tsL), min(sU, tsU), max(vL, tvL), min(vU, tvU)
        for a, b, c in ((1.0, 0.0, sU), (-1.0, 0.0, -sL), (0.0, 1.0, vU), (0.0, -1.0, -vL)):
            if math.isfinite(c):
                poly = clip(poly, a, b, c, eps)
                if not poly:
                    return False, k, widest
        for cc, ub in coupled.get(k, ()):
            poly = clip(poly, 1.0, float(cc), float(ub), eps)
            if not poly:
                return False, k, widest
        widest = max(widest, len(poly))
    return True, None, widest
