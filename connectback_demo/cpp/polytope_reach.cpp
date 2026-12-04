// Exact (s, v, a) polytope reachability for the rejoin filter (C++ reference).
//
// Same problem as ``polytope_feasible`` in ``polygon_propagation.py``:
//   x_k = A x_{k-1} + B j_k,  j_k in [jmin, jmax]   (k not a skip step)
//   at the skip step (k = 2, the LP has no a_1 -> a_2 jerk row) a_k is free
//   in [aL_k, aU_k];
//   clipped every step by s/v/a bounds, coupled rows s + c v <= u and, at
//   k = n, the pinned terminal.
//
// Algorithm (no convex-hull calls): the polytope is kept as vertices plus
// outward, counter-clockwise face loops.
//   * linear map: applied to the vertices (det A = 1 keeps the orientation);
//   * Minkowski sum with a segment d: faces with n.d >= 0 are translated by
//     d, the others stay, and every silhouette edge (front face | back face)
//     is extruded into a quad;
//   * half-space clipping: Sutherland-Hodgman on every face, with the
//     intersection point of an edge shared by both incident faces; the cut
//     edges are chained into the new cap face.
// Steps 1-2 are lower-dimensional (point -> segment -> planar polygon) and are
// handled explicitly; from step 3 on the set is a polyhedron (a prism first).
//
// Soundness: every constraint plane is relaxed by ``eps`` (outer
// approximation).  Topology failures and polytopes with more than
// ``vertex_cap`` vertices (if > 0) return "unknown" (treated as feasible).

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

extern "C" {
#include "libqhull_r/qhull_ra.h"
}

namespace {

int g_err = 0;       // last failure reason (diagnostics)
int g_err_step = 0;  // step of the last failure

struct V3 {
  double x, y, z;
};
inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(double s, V3 a) { return {s * a.x, s * a.y, s * a.z}; }
inline double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline double norm(V3 a) { return std::sqrt(dot(a, a)); }

struct Poly {
  std::vector<V3> v;
  std::vector<std::vector<int>> faces;  // outward, counter-clockwise
};

V3 newell(const Poly& p, const std::vector<int>& f) {
  V3 n{0, 0, 0};
  for (size_t i = 0; i < f.size(); ++i) {
    const V3& a = p.v[f[i]];
    const V3& b = p.v[f[(i + 1) % f.size()]];
    n.x += (a.y - b.y) * (a.z + b.z);
    n.y += (a.z - b.z) * (a.x + b.x);
    n.z += (a.x - b.x) * (a.y + b.y);
  }
  return n;
}

inline uint64_t key(int a, int b) { return (uint64_t(uint32_t(a)) << 32) | uint32_t(b); }

void compact(Poly& p) {
  std::vector<int> map(p.v.size(), -1);
  std::vector<V3> v;
  v.reserve(p.v.size());
  for (auto& f : p.faces)
    for (int& i : f) {
      if (map[i] < 0) {
        map[i] = int(v.size());
        v.push_back(p.v[i]);
      }
      i = map[i];
    }
  p.v.swap(v);
}

// Merge vertices closer than ``tol`` (grid hashing), then drop repeated
// indices in face loops and faces that collapse below three vertices.  The
// shift (< tol) is far below the eps relaxation of the constraint planes.
void weld(Poly& p, double tol) {
  const size_t nv = p.v.size();
  std::vector<int> order(nv), rep(nv);
  for (size_t i = 0; i < nv; ++i) { order[i] = int(i); rep[i] = int(i); }
  std::sort(order.begin(), order.end(), [&](int a, int b) { return p.v[a].x < p.v[b].x; });
  for (size_t ii = 0; ii < nv; ++ii) {
    int i = order[ii];
    if (rep[i] != i) continue;
    for (size_t jj = ii + 1; jj < nv; ++jj) {
      int j = order[jj];
      if (p.v[j].x - p.v[i].x > tol) break;
      if (rep[j] == j && norm(p.v[j] - p.v[i]) <= tol) rep[j] = i;
    }
  }
  bool any = false;
  for (size_t i = 0; i < nv; ++i) any |= rep[i] != int(i);
  if (!any) return;
  std::vector<std::vector<int>> faces;
  faces.reserve(p.faces.size());
  for (auto& L : p.faces) {
    std::vector<int> out;
    out.reserve(L.size());
    for (int i : L) {
      int r = rep[i];
      if (out.empty() || out.back() != r) out.push_back(r);
    }
    while (out.size() > 1 && out.front() == out.back()) out.pop_back();
    if (out.size() >= 3) faces.push_back(std::move(out));
  }
  p.faces.swap(faces);
  compact(p);
}

// Clean a face loop: drop repeated indices and back-and-forth spikes (x, y, x).
void clean_loop(std::vector<int>& L) {
  bool changed = true;
  while (changed && L.size() >= 3) {
    changed = false;
    for (size_t i = 0; i < L.size() && L.size() >= 3; ++i) {
      size_t j = (i + 1) % L.size(), k = (i + 2) % L.size();
      if (L[i] == L[j]) {
        L.erase(L.begin() + j);
        changed = true;
        break;
      }
      if (L[i] == L[k]) {  // spike i -> j -> i
        size_t a = std::max(j, k), b = std::min(j, k);
        L.erase(L.begin() + a);
        L.erase(L.begin() + b);
        changed = true;
        break;
      }
    }
  }
}

// Merge faces whose area is below ``area_tol`` into the neighbour across
// their longest edge (deleting the shared edge).  Sliver faces have
// numerically meaningless normals; merged, the face normal is dominated by the
// large neighbour, which keeps the front/back classification of the
// Minkowski sum reliable.  The geometric change is of the order of the sliver
// width.  Returns false if the topology becomes inconsistent.
bool merge_slivers(Poly& p, double area_tol) {
  for (int pass = 0; pass < 1000; ++pass) {
    int sliver = -1;
    for (size_t f = 0; f < p.faces.size(); ++f)
      if (0.5 * norm(newell(p, p.faces[f])) < area_tol) { sliver = int(f); break; }
    if (sliver < 0) return true;
    const auto& L = p.faces[sliver];
    size_t best = 0;
    double best_len = -1;
    for (size_t i = 0; i < L.size(); ++i) {
      double len = norm(p.v[L[(i + 1) % L.size()]] - p.v[L[i]]);
      if (len > best_len) { best_len = len; best = i; }
    }
    int u = L[best], w = L[(best + 1) % L.size()];
    int g = -1;
    size_t gpos = 0;
    for (size_t f = 0; f < p.faces.size() && g < 0; ++f) {
      if (int(f) == sliver) continue;
      const auto& M = p.faces[f];
      for (size_t i = 0; i < M.size(); ++i)
        if (M[i] == w && M[(i + 1) % M.size()] == u) { g = int(f); gpos = i; break; }
    }
    if (g < 0) return false;
    // merged loop: f from w around to u, then g from u around to w
    std::vector<int> merged;
    for (size_t i = 0; i < L.size(); ++i) merged.push_back(L[(best + 1 + i) % L.size()]);  // w ... u
    const auto& M = p.faces[g];
    for (size_t i = 2; i < M.size(); ++i) merged.push_back(M[(gpos + i) % M.size()]);  // after u ... before w
    clean_loop(merged);
    std::vector<std::vector<int>> faces;
    for (size_t f = 0; f < p.faces.size(); ++f)
      if (int(f) != sliver && int(f) != g) faces.push_back(p.faces[f]);
    if (merged.size() >= 3) faces.push_back(merged);
    p.faces.swap(faces);
  }
  return false;
}

// Largest signed distance of a vertex outside a face plane (0 for convex).
double convexity_violation(const Poly& p, double* worst_area) {
  double worst = 0.0;
  *worst_area = 0.0;
  for (const auto& L : p.faces) {
    V3 nn = newell(p, L);
    double len = norm(nn);
    if (len == 0) continue;
    V3 u = (1.0 / len) * nn;
    double off = dot(u, p.v[L[0]]);
    for (const V3& x : p.v) {
      double dd = dot(u, x) - off;
      if (dd > worst) { worst = dd; *worst_area = 0.5 * len; }
    }
  }
  return worst;
}

// P (+) [0, d].  Returns false on a non-manifold edge (unknown).
bool minkowski_segment(Poly& p, V3 d) {
  if (norm(d) == 0.0) return true;
  const int n0 = int(p.v.size());
  for (int i = 0; i < n0; ++i) p.v.push_back(p.v[i] + d);
  std::vector<char> front(p.faces.size());
  std::vector<std::pair<uint64_t, int>> owner;
  owner.reserve(p.faces.size() * 6);
  for (size_t f = 0; f < p.faces.size(); ++f) {
    front[f] = dot(newell(p, p.faces[f]), d) >= 0.0;
    const auto& L = p.faces[f];
    for (size_t i = 0; i < L.size(); ++i) owner.push_back({key(L[i], L[(i + 1) % L.size()]), int(f)});
  }
  std::sort(owner.begin(), owner.end());
  auto find_owner = [&](uint64_t k) {
    auto it = std::lower_bound(owner.begin(), owner.end(), std::make_pair(k, -1));
    return (it != owner.end() && it->first == k) ? it->second : -1;
  };
  std::vector<std::vector<int>> faces;
  faces.reserve(p.faces.size() * 2);
  for (size_t f = 0; f < p.faces.size(); ++f) {
    const auto& L = p.faces[f];
    if (front[f]) {
      std::vector<int> shifted(L);
      for (int& i : shifted) i += n0;
      faces.push_back(shifted);
      for (size_t i = 0; i < L.size(); ++i) {
        int u = L[i], w = L[(i + 1) % L.size()];
        int g = find_owner(key(w, u));
        if (g < 0) { g_err = 1; return false; }
        if (!front[g]) faces.push_back({u, w, w + n0, u + n0});
      }
    } else {
      faces.push_back(std::move(p.faces[f]));  // back faces are not read again
    }
  }
  p.faces.swap(faces);
  compact(p);
  return true;
}

// P ∩ {x : n.x <= c}.  0 empty, 1 non-empty, -1 topology failure.
// On failure the vertices of P are left unchanged (new vertices are truncated
// again); its faces are not (untouched faces are moved, not copied), so the
// callers rebuild the faces from the vertices.
int clip(Poly& p, V3 n, double c) {
  const size_t nv = p.v.size();
  static thread_local std::vector<double> f;  // reused buffer (no allocation per plane)
  f.resize(nv);
  bool any_in = false, any_out = false;
  for (size_t i = 0; i < nv; ++i) {
    f[i] = dot(n, p.v[i]) - c;
    if (f[i] < 0) any_in = true; else any_out = true;
  }
  if (!any_out) return 1;
  if (!any_in) return 0;
  std::vector<std::pair<uint64_t, int>> cut;   // undirected edge -> new vertex (few entries)
  std::vector<std::pair<int, int>> cap_next;   // entry -> exit on the plane
  auto fail = [&](int code) { g_err = code; p.v.resize(nv); return -1; };
  auto point_on = [&](int a, int b) {
    int lo = std::min(a, b), hi = std::max(a, b);
    uint64_t k = key(lo, hi);
    for (const auto& e : cut)
      if (e.first == k) return e.second;
    double t = f[lo] / (f[lo] - f[hi]);
    p.v.push_back(p.v[lo] + t * (p.v[hi] - p.v[lo]));
    int idx = int(p.v.size()) - 1;
    cut.push_back({k, idx});
    return idx;
  };
  std::vector<std::vector<int>> faces;
  faces.reserve(p.faces.size() + 1);
  for (auto& L : p.faces) {
    const size_t m = L.size();
    bool all_in = true;
    for (int i : L) all_in &= f[i] < 0;
    if (all_in) { faces.push_back(std::move(L)); continue; }
    std::vector<int> out;
    int exit_pt = -1, entry_pt = -1;
    for (size_t i = 0; i < m; ++i) {
      int a = L[i], b = L[(i + 1) % m];
      bool ia = f[a] < 0, ib = f[b] < 0;
      if (ia) out.push_back(a);
      if (ia != ib) {
        int x = point_on(a, b);
        out.push_back(x);
        if (ia) exit_pt = x; else entry_pt = x;
      }
    }
    if (exit_pt >= 0 || entry_pt >= 0) {
      if (exit_pt < 0 || entry_pt < 0) return fail(2);
      for (const auto& e : cap_next)
        if (e.first == entry_pt) return fail(3);
      cap_next.push_back({entry_pt, exit_pt});
    }
    if (out.size() >= 3) faces.push_back(std::move(out));
  }
  if (!cap_next.empty()) {
    std::vector<int> cap;
    int start = cap_next.front().first, cur = start;
    for (size_t guard = 0; guard <= cap_next.size(); ++guard) {
      cap.push_back(cur);
      int nxt = -1;
      for (const auto& e : cap_next)
        if (e.first == cur) { nxt = e.second; break; }
      if (nxt < 0) return fail(4);
      cur = nxt;
      if (cur == start) break;
    }
    if (cur != start || cap.size() != cap_next.size()) return fail(5);
    if (cap.size() >= 3) {
      if (dot(newell(p, cap), n) < 0) std::reverse(cap.begin(), cap.end());
      faces.push_back(std::move(cap));
    }
  }
  if (faces.size() < 4) return fail(6);
  p.faces.swap(faces);
  compact(p);
  return 1;
}

// Planar polygon (ordered points) clipped by a half-space.
std::vector<V3> clip_loop(const std::vector<V3>& L, V3 n, double c) {
  std::vector<V3> out;
  const size_t m = L.size();
  for (size_t i = 0; i < m; ++i) {
    V3 a = L[i], b = L[(i + 1) % m];
    double fa = dot(n, a) - c, fb = dot(n, b) - c;
    if (fa < 0) out.push_back(a);
    if ((fa < 0) != (fb < 0)) out.push_back(a + (fa / (fa - fb)) * (b - a));
  }
  return out;
}

// Rebuild the face structure from a vertex set with qhull (triangulated,
// outward counter-clockwise triangles).  Used only to repair the topology
// after a numerical failure of the incremental operations.
bool rebuild_with(Poly& p, const std::vector<V3>& pts, const char* options) {
  std::vector<coordT> coords(pts.size() * 3);
  for (size_t i = 0; i < pts.size(); ++i) {
    coords[3 * i] = pts[i].x;
    coords[3 * i + 1] = pts[i].y;
    coords[3 * i + 2] = pts[i].z;
  }
  static FILE* quiet = std::fopen("/dev/null", "w");  // qhull diagnostics are not needed
  qhT qh_qh;
  qhT* qh = &qh_qh;
  qh_zero(qh, quiet);
  std::vector<char> flags(options, options + std::strlen(options) + 1);
  int code = qh_new_qhull(qh, 3, int(pts.size()), coords.data(), False, flags.data(), nullptr, quiet);
  bool ok = code == 0;
  Poly out;
  if (ok) {
    std::unordered_map<int, int> remap;
    auto index_of = [&](vertexT* vx) {
      int id = qh_pointid(qh, vx->point);
      auto it = remap.find(id);
      if (it != remap.end()) return it->second;
      int idx = int(out.v.size());
      out.v.push_back(pts[id]);  // original coordinates (also under joggling)
      remap[id] = idx;
      return idx;
    };
    facetT* facet;
    FORALLfacets {
      if (qh_setsize(qh, facet->vertices) != 3) { ok = false; break; }
      vertexT* vs[3];
      for (int i = 0; i < 3; ++i) vs[i] = (vertexT*)SETelem_(facet->vertices, i);
      std::vector<int> tri = {index_of(vs[0]), index_of(vs[1]), index_of(vs[2])};
      V3 a = out.v[tri[0]], b = out.v[tri[1]], c = out.v[tri[2]];
      V3 e1 = b - a, e2 = c - a;
      V3 cr{e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x};
      V3 fn{facet->normal[0], facet->normal[1], facet->normal[2]};
      if (dot(cr, fn) < 0) std::swap(tri[1], tri[2]);
      out.faces.push_back(tri);
    }
  }
  qh_freeqhull(qh, !qh_ALL);
  int curlong, totlong;
  qh_memfreeshort(qh, &curlong, &totlong);
  if (!ok || out.faces.size() < 4) return false;
  p = std::move(out);
  return true;
}

// Rebuild the face structure from a vertex set with qhull (triangulated,
// outward counter-clockwise triangles).  Used only to repair the topology
// after a numerical failure of the incremental operations.  Nearly
// degenerate inputs: allow wide facets (Q12), then joggle (QJ) -- the vertex
// coordinates stay the original ones.
bool rebuild(Poly& p, const std::vector<V3>& pts) {
  if (pts.size() < 4) return false;
  return rebuild_with(p, pts, "qhull Qt Pp") || rebuild_with(p, pts, "qhull Qt Q12 Pp") ||
         rebuild_with(p, pts, "qhull QJ Pp");
}

// Is (s, v) inside the (s, v) projection of conv(pts), up to ``tol``?
bool projection_contains(const std::vector<V3>& pts, double s, double v, double tol) {
  std::vector<std::pair<double, double>> q;
  q.reserve(pts.size());
  for (const V3& x : pts) q.push_back({x.x, x.y});
  std::sort(q.begin(), q.end());
  q.erase(std::unique(q.begin(), q.end()), q.end());
  if (q.size() < 3) return false;
  auto cross = [](std::pair<double, double> o, std::pair<double, double> a, std::pair<double, double> b) {
    return (a.first - o.first) * (b.second - o.second) - (a.second - o.second) * (b.first - o.first);
  };
  std::vector<std::pair<double, double>> h(2 * q.size());
  size_t k = 0;
  for (size_t i = 0; i < q.size(); ++i) {
    while (k >= 2 && cross(h[k - 2], h[k - 1], q[i]) <= 0) --k;
    h[k++] = q[i];
  }
  for (size_t i = q.size() - 1, t = k + 1; i > 0; --i) {
    while (k >= t && cross(h[k - 2], h[k - 1], q[i - 1]) <= 0) --k;
    h[k++] = q[i - 1];
  }
  h.resize(k - 1);
  for (size_t i = 0; i < h.size(); ++i) {
    auto a = h[i], b = h[(i + 1) % h.size()];
    double ex = b.first - a.first, ey = b.second - a.second;
    double len = std::sqrt(ex * ex + ey * ey);
    if (len == 0) continue;
    // CCW hull: inside means non-negative cross product (relaxed by tol).
    if ((ex * (v - a.second) - ey * (s - a.first)) < -tol * len) return false;
  }
  return true;
}

struct Plane {
  V3 n;
  double c;
};

std::vector<Plane> planes_at(int k, int n, const double* aL, const double* aU, const double* sL,
                             const double* sU, const double* vL, const double* vU,
                             const double* term, const int* row_step, const double* row_c,
                             const double* row_u, int n_rows, double eps, bool skip_terminal) {
  double sl = sL[k], su = sU[k], vl = vL[k], vu = vU[k];
  if (k == n && term != nullptr && !skip_terminal) {
    sl = std::max(sl, term[0]);
    su = std::min(su, term[1]);
    vl = std::max(vl, term[2]);
    vu = std::min(vu, term[3]);
  }
  std::vector<Plane> P;
  auto add = [&](V3 nn, double c) {
    if (std::isfinite(c)) P.push_back({nn, c + eps});
  };
  add({1, 0, 0}, su);
  add({-1, 0, 0}, -sl);
  add({0, 1, 0}, vu);
  add({0, -1, 0}, -vl);
  add({0, 0, 1}, aU[k]);
  add({0, 0, -1}, -aL[k]);
  for (int r = 0; r < n_rows; ++r)
    if (row_step[r] == k) add({1, row_c[r], 0}, row_u[r]);
  return P;
}

}  // namespace

extern "C" {

int polytope_last_error(int* step) {
  *step = g_err_step;
  return g_err;
}

// Returns 1 feasible, 0 empty (``*empty_step`` set), -1 unknown (topology
// failure; treat as feasible), -2 unsupported configuration (skip step != 2).
// Arrays aL..vU are indexed by k = 0..n (index 0 unused).  ``term`` is
// {sL, sU, vL, vU} for step n or NULL.  Rows: s_k + c v_k <= u at row_step.
int polytope_feasible_cpp(const double* x0, int n, double dt, double jmin, double jmax,
                          const double* aL, const double* aU, const double* sL, const double* sU,
                          const double* vL, const double* vU, const int* row_step,
                          const double* row_c, const double* row_u, int n_rows,
                          const double* term, int skip_step, double eps, int* empty_step,
                          int* max_vertices, int vertex_cap) {
  *empty_step = -1;
  *max_vertices = 0;
  if (skip_step != 2 || n < 3) return -2;
  const double h = 0.5 * dt * dt;
  const double weld_tol = 1e-9;
  const double area_tol = 1e-9;
  auto Amul = [&](V3 x) { return V3{x.x + dt * x.y + h * x.z, x.y + dt * x.z, x.z}; };
  const V3 B{0.5 * dt * dt * dt, dt * dt, dt};
  auto planes = [&](int k) {
    return planes_at(k, n, aL, aU, sL, sU, vL, vU, term, row_step, row_c, row_u, n_rows, eps, k >= 3);
  };
  // Step 1: segment p(t) = A x0 + (jmin + t (jmax - jmin)) B, t in [0, 1].
  V3 x{x0[0], x0[1], x0[2]};
  V3 p0 = Amul(x) + jmin * B, p1 = Amul(x) + jmax * B;
  double t0 = 0, t1 = 1;
  for (const Plane& pl : planes(1)) {
    double f0 = dot(pl.n, p0) - pl.c, f1 = dot(pl.n, p1) - pl.c;
    if (f0 >= 0 && f1 >= 0) { *empty_step = 1; return 0; }
    if (f0 < 0 && f1 < 0) continue;
    double t = f0 / (f0 - f1);
    if (f0 >= 0) t0 = std::max(t0, t); else t1 = std::min(t1, t);
    if (t0 > t1) { *empty_step = 1; return 0; }
  }
  V3 q0 = p0 + t0 * (p1 - p0), q1 = p0 + t1 * (p1 - p0);
  // Step 2 (skip): (s + dt v, v, 0) + a (h, dt, 1), a in [aL_2, aU_2].
  auto base = [&](V3 q) { return V3{q.x + dt * q.y, q.y, 0.0}; };
  V3 d{h, dt, 1.0};
  std::vector<V3> loop = {base(q0) + aL[2] * d, base(q1) + aL[2] * d, base(q1) + aU[2] * d,
                          base(q0) + aU[2] * d};
  for (const Plane& pl : planes(2)) {
    loop = clip_loop(loop, pl.n, pl.c);
    if (loop.empty()) { *empty_step = 2; return 0; }
  }
  // Build a flat closed "polyhedron" (the polygon and its reverse).
  Poly P;
  P.v = loop;
  std::vector<int> fwd(loop.size()), rev(loop.size());
  for (size_t i = 0; i < loop.size(); ++i) { fwd[i] = int(i); rev[i] = int(loop.size() - 1 - i); }
  {
    Poly tmp = P;
    tmp.faces = {fwd};
    if (loop.size() < 3 || norm(newell(tmp, fwd)) < 1e-14) return -1;  // degenerate polygon
  }
  P.faces = {fwd, rev};
  *max_vertices = int(P.v.size());
  for (int k = 3; k <= n; ++k) {
    for (V3& vtx : P.v) vtx = Amul(vtx) + jmin * B;
    if (std::getenv("POLY_DEBUG")) {
      double area;
      double viol = convexity_violation(P, &area);
      std::fprintf(stderr, "step %d before minkowski: V=%zu F=%zu violation=%.3e (face area %.3e)\n", k,
                   P.v.size(), P.faces.size(), viol, area);
    }
    if (!merge_slivers(P, area_tol)) {
      if (!rebuild(P, P.v)) { g_err = 7; g_err_step = k; return -1; }
    }
    compact(P);
    {
      Poly before = P;
      if (!minkowski_segment(P, (jmax - jmin) * B)) {
        std::vector<V3> pts = before.v;
        for (const V3& x : before.v) pts.push_back(x + (jmax - jmin) * B);
        if (!rebuild(P, pts)) { g_err = 1; g_err_step = k; return -1; }
      }
    }
    for (const Plane& pl : planes(k)) {
      int r = clip(P, pl.n, pl.c);  // leaves the vertices of P unchanged on failure
      if (r < 0) {  // repair the topology from the vertices and retry once
        std::vector<V3> pts = P.v;
        if (!rebuild(P, pts)) { g_err_step = k; return -1; }
        r = clip(P, pl.n, pl.c);
        if (r < 0) { g_err_step = k; return -1; }
      }
      if (r == 0) { *empty_step = k; return 0; }
    }
    weld(P, weld_tol);
    *max_vertices = std::max(*max_vertices, int(P.v.size()));
    // Vertex cap (per-rule parameter of the filter): give up as "unknown",
    // which the caller treats as feasible, so the verdict stays sound.
    if (vertex_cap > 0 && k < n && int(P.v.size()) > vertex_cap) { g_err = 8; g_err_step = k; return 2; }
    if (k == n && term != nullptr) {
      // Pinned terminal: test the point against the (s, v) projection.
      double s_t = 0.5 * (std::max(sL[n], term[0]) + std::min(sU[n], term[1]));
      double v_t = 0.5 * (std::max(vL[n], term[2]) + std::min(vU[n], term[3]));
      bool pinned = std::max(sL[n], term[0]) == std::min(sU[n], term[1]) &&
                    std::max(vL[n], term[2]) == std::min(vU[n], term[3]);
      if (!pinned) {  // general terminal box: clip as usual
        for (const Plane& pl : planes_at(n, n, aL, aU, sL, sU, vL, vU, term, row_step, row_c, row_u,
                                          n_rows, eps, false)) {
          int r = clip(P, pl.n, pl.c);
          if (r < 0) { g_err_step = k; return -1; }
          if (r == 0) { *empty_step = n; return 0; }
        }
      } else if (s_t < sL[n] - eps || s_t > sU[n] + eps || v_t < vL[n] - eps || v_t > vU[n] + eps ||
                 !projection_contains(P.v, s_t, v_t, eps)) {
        *empty_step = n;
        return 0;
      }
    }
  }
  return 1;
}

}  // extern "C"
