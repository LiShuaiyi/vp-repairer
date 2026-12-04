// Interval propagation of the VP LP dynamics: C++ port of
// rejoin_filter.propagate_intervals with the same operations in the same order
// (IEEE double, no FMA contraction: build with -ffp-contract=off), so the
// result is bit-identical to the Python version.
//
// Arrays have n + 1 entries (index 0 = current state).  Coupled rows
// s_k + c v_k <= ub are given as (step, c, ub) triples in the order of the
// Python dict lists; rows with c <= 0 must already be removed.
// Returns 1 (feasible) or 0 (empty at *bad_step).

#include <cmath>
#include <vector>

extern "C" int interval_prop(
    int n, double dt, double amin, double amax, double jmin, double jmax, double vmax,
    double s0, double v0, double a0,
    const double* sb_lo, const double* sb_hi, const double* vb_lo, const double* vb_hi,
    const double* a_low,                       // -inf where absent
    const double* term,                        // 6 values (s lo, s hi, v lo, v hi, a lo, a hi) or null
    const int* term_has,                       // 3 flags or null
    const unsigned char* skip,                 // n + 1 flags: jerk row of step k skipped
    const int* row_step, const double* row_c, const double* row_ub, int nrows,
    int max_sweeps, double tol,
    double* sL, double* sU, double* vL, double* vU, double* aL, double* aU, int* bad_step) {
    const double inf = INFINITY;
    const double h = 0.5 * dt;
    const double jlo = jmin * dt, jhi = jmax * dt;
    const double eps = 1.0e-7;
    for (int k = 0; k <= n; ++k) {
        sL[k] = -inf; sU[k] = inf; vL[k] = -inf; vU[k] = inf; aL[k] = -inf; aU[k] = inf;
    }
    sL[0] = sU[0] = s0;
    vL[0] = vU[0] = v0;
    aL[0] = aU[0] = a0;
    for (int k = 1; k <= n; ++k) {
        sL[k] = sb_lo[k]; sU[k] = sb_hi[k];
        // Python: max(0.0, x) returns x only if x > 0.0; min(vmax, x) returns x only if x < vmax.
        vL[k] = (vb_lo[k] > 0.0) ? vb_lo[k] : 0.0;
        vU[k] = (vb_hi[k] < vmax) ? vb_hi[k] : vmax;
        aL[k] = (a_low[k] > amin) ? a_low[k] : amin;
        aU[k] = amax;
    }
    if (term != nullptr) {
        double* los[3] = {sL, vL, aL};
        double* his[3] = {sU, vU, aU};
        for (int i = 0; i < 3; ++i) {
            if (!term_has[i]) continue;
            const double lo = term[2 * i], hi = term[2 * i + 1];
            if (lo > los[i][n]) los[i][n] = lo;
            if (hi < his[i][n]) his[i][n] = hi;
        }
    }
    // Rows grouped by step, keeping their order.
    std::vector<std::vector<int>> rows(n + 1);
    for (int r = 0; r < nrows; ++r) {
        const int k = row_step[r];
        if (k >= 0 && k <= n) rows[k].push_back(r);
    }
    auto bad = [&](int k) {
        return sL[k] > sU[k] + eps || vL[k] > vU[k] + eps || aL[k] > aU[k] + eps;
    };
    for (int k = 0; k <= n; ++k) {
        if (bad(k)) { *bad_step = k; return 0; }
    }
    double lo, hi;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double delta = 0.0;
        for (int k = 1; k <= n; ++k) {
            const int p = k - 1;
            if (!skip[k]) {
                lo = aL[p] + jlo; hi = aU[p] + jhi;
                if (lo > aL[k]) { if (lo - aL[k] > delta) delta = lo - aL[k]; aL[k] = lo; }
                if (hi < aU[k]) { if (aU[k] - hi > delta) delta = aU[k] - hi; aU[k] = hi; }
            }
            lo = vL[p] + aL[k] * dt; hi = vU[p] + aU[k] * dt;
            if (lo > vL[k]) { if (lo - vL[k] > delta) delta = lo - vL[k]; vL[k] = lo; }
            if (hi < vU[k]) { if (vU[k] - hi > delta) delta = vU[k] - hi; vU[k] = hi; }
            lo = sL[p] + h * (vL[p] + vL[k]); hi = sU[p] + h * (vU[p] + vU[k]);
            if (lo > sL[k]) { if (lo - sL[k] > delta) delta = lo - sL[k]; sL[k] = lo; }
            if (hi < sU[k]) { if (sU[k] - hi > delta) delta = sU[k] - hi; sU[k] = hi; }
            for (int r : rows[k]) {
                const double c = row_c[r], ub = row_ub[r];
                hi = ub - c * vL[k];
                if (hi < sU[k]) { if (sU[k] - hi > delta) delta = sU[k] - hi; sU[k] = hi; }
                hi = (ub - sL[k]) / c;
                if (hi < vU[k]) { if (vU[k] - hi > delta) delta = vU[k] - hi; vU[k] = hi; }
            }
            if (bad(k)) { *bad_step = k; return 0; }
        }
        for (int k = n; k >= 1; --k) {
            const int p = k - 1;
            lo = (vL[k] - vU[p]) / dt; hi = (vU[k] - vL[p]) / dt;
            if (lo > aL[k]) { if (lo - aL[k] > delta) delta = lo - aL[k]; aL[k] = lo; }
            if (hi < aU[k]) { if (aU[k] - hi > delta) delta = aU[k] - hi; aU[k] = hi; }
            lo = vL[k] - aU[k] * dt; hi = vU[k] - aL[k] * dt;
            if (lo > vL[p]) { if (lo - vL[p] > delta) delta = lo - vL[p]; vL[p] = lo; }
            if (hi < vU[p]) { if (vU[p] - hi > delta) delta = vU[p] - hi; vU[p] = hi; }
            lo = sL[k] - h * (vU[p] + vU[k]); hi = sU[k] - h * (vL[p] + vL[k]);
            if (lo > sL[p]) { if (lo - sL[p] > delta) delta = lo - sL[p]; sL[p] = lo; }
            if (hi < sU[p]) { if (sU[p] - hi > delta) delta = sU[p] - hi; sU[p] = hi; }
            if (!skip[k]) {
                lo = aL[k] - jhi; hi = aU[k] - jlo;
                if (lo > aL[p]) { if (lo - aL[p] > delta) delta = lo - aL[p]; aL[p] = lo; }
                if (hi < aU[p]) { if (aU[p] - hi > delta) delta = aU[p] - hi; aU[p] = hi; }
            }
            if (bad(k)) { *bad_step = k; return 0; }
            if (bad(p)) { *bad_step = p; return 0; }
        }
        if (delta <= tol) break;
    }
    *bad_step = -1;
    return 1;
}
