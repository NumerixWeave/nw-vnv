"""Limit load of a rigid-plastic block under a rough strip punch in plane strain, bracketed by the
two bound theorems. Independent of the solver under test: linear programs over a triangle mesh.

Half model: punch half-width 1 on a block of half-width W and height H (both in units of the punch
half-width), symmetry on x = 0, frictionless rollers on y = 0, free side and free top outside the
punch. The value is the mean punch pressure over the shear yield stress k; von Mises and Tresca
agree in plane strain.

Upper bound: continuous linear velocities, no volume change in any triangle; the dissipation is
taken over a polygon of directions, which never underestimates it. Lower bound: linear stresses in
each triangle in equilibrium, tractions continuous across edges, yield condition replaced by a
polygon inside the circle. Both therefore stay bounds on any mesh; refinement only tightens them.
"""
import math

import numpy as np

DIRECTIONS = 24
TOL = 1e-9


def _graded(length, first, growth):
    x, h = [0.0], first
    while x[-1] < length - 1e-12:
        x.append(x[-1] + h)
        h *= growth
    x = np.array(x)
    return x * length / x[-1]


def mesh(W, H, n, growth):
    """Crossed triangles (points, elements), cells of about 1 / (2 n) at the punch edge."""
    if W <= 1 or H <= 0 or n < 2 or growth < 1:
        raise ValueError('needs W > 1, H > 0, n >= 2 and growth >= 1')
    h = 1 / (2 * n)
    x = np.unique(np.round(np.r_[np.linspace(0, 0.5, max(2, n // 3) + 1), 1 - _graded(0.5, h, growth),
                                 1 + _graded(W - 1, h, growth)], 12))
    y = np.unique(np.round(H - _graded(H, h, growth), 12))
    nx, ny = len(x) - 1, len(y) - 1
    corners = [(a, b) for b in y for a in x]
    centres = [((x[i] + x[i + 1]) / 2, (y[j] + y[j + 1]) / 2) for j in range(ny) for i in range(nx)]
    tri = []
    for j in range(ny):
        for i in range(nx):
            a, d = j * (nx + 1) + i, (j + 1) * (nx + 1) + i
            m = (nx + 1) * (ny + 1) + j * nx + i
            tri += [(a, a + 1, m), (a + 1, d + 1, m), (d + 1, d, m), (d, a, m)]
    return np.array(corners + centres), np.array(tri)


def _gradients(points, tri):
    p = points[tri]
    b = np.stack([p[:, [1, 2, 0], 1] - p[:, [2, 0, 1], 1], p[:, [2, 0, 1], 0] - p[:, [1, 2, 0], 0]], 1)
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    twice = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    return b / twice[:, None, None], twice / 2


def _solve(c, **kw):
    from scipy.optimize import linprog
    r = linprog(c, method='highs-ipm', **kw)
    if r.status != 0:
        raise RuntimeError(f'linear program not solved: {r.message}')
    return float(r.fun)


def upper_bound(W, H, n=8, growth=1.25):
    """Least dissipation over the velocity fields of the mesh for a unit punch velocity."""
    import scipy.sparse as sp
    P, T = mesh(W, H, n, growth)
    B, area = _gradients(P, T)
    ne, nn = len(T), len(P)
    E, th = np.arange(ne), 2 * np.pi * np.arange(DIRECTIONS) / DIRECTIONS
    R, C, V = [], [], []
    for q in range(3):
        for row, (bx, by) in enumerate(((B[:, 0, q], B[:, 1, q]), (B[:, 0, q], -B[:, 1, q]),
                                        (B[:, 1, q], B[:, 0, q]))):
            R += [row * ne + E] * 2
            C += [2 * T[:, q], 2 * T[:, q] + 1]
            V += [bx, by]
    for m in range(DIRECTIONS):
        R += [ne + E, 2 * ne + E]
        C += [2 * nn + m * ne + E] * 2
        V += [np.full(ne, -np.cos(th[m])), np.full(ne, -np.sin(th[m]))]
    size = 2 * nn + DIRECTIONS * ne
    A = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(3 * ne, size))
    lo, hi = np.full(size, -np.inf), np.full(size, np.inf)
    lo[2 * nn:] = 0
    fixed = [(2 * np.flatnonzero(np.abs(P[:, 0]) < TOL), 0), (2 * np.flatnonzero(np.abs(P[:, 1]) < TOL) + 1, 0)]
    punch = np.flatnonzero((np.abs(P[:, 1] - H) < TOL) & (P[:, 0] <= 1 + TOL))
    for idx, value in fixed + [(2 * punch, 0), (2 * punch + 1, -1)]:
        lo[idx] = hi[idx] = value
    return _solve(np.r_[np.zeros(2 * nn), np.tile(area, DIRECTIONS)], A_eq=A, b_eq=np.zeros(3 * ne),
                  bounds=np.c_[lo, hi])


def lower_bound(W, H, n=8, growth=1.25):
    """Largest punch force over the admissible stress fields of the mesh."""
    import scipy.sparse as sp
    P, T = mesh(W, H, n, growth)
    B, _ = _gradients(P, T)
    ne = len(T)
    R, C, V, nr = [], [], [], 0

    def add(row, terms):
        for col, value in terms:
            R.append(row)
            C.append(col)
            V.append(value)

    def at(t, q):  # columns of s_xx, s_yy, s_xy
        return 9 * t + 3 * q, 9 * t + 3 * q + 1, 9 * t + 3 * q + 2

    edges = {}
    for t in range(ne):
        for q in range(3):
            xx, yy, xy = at(t, q)
            add(nr, ((xx, B[t, 0, q]), (xy, B[t, 1, q])))
            add(nr + 1, ((yy, B[t, 1, q]), (xy, B[t, 0, q])))
            edges.setdefault(tuple(sorted((T[t, q], T[t, (q + 1) % 3]))), []).append(t)
        nr += 2
    c = np.zeros(9 * ne)
    for (a, b), ts in edges.items():
        d, mid = P[b] - P[a], (P[a] + P[b]) / 2
        length = math.hypot(*d)
        nx, ny = d[1] / length, -d[0] / length
        for v in (a, b):
            cols = [at(t, list(T[t]).index(v)) for t in ts]
            if len(ts) == 1 and abs(mid[1] - H) < TOL and mid[0] < 1:  # punch: objective only
                c[cols[0][1]] += length / 2
                continue
            if len(ts) == 2 or abs(mid[1] - H) < TOL or abs(mid[0] - W) < TOL:
                parts = (0, 1)
            else:  # x = 0: no shear (component y); y = 0: no shear (component x)
                parts = (1,) if abs(mid[0]) < TOL else (0,)
            for part in parts:
                for sign, (xx, yy, xy) in zip((1, -1), cols):
                    add(nr, ((xx, sign * nx), (xy, sign * ny)) if part == 0 else ((yy, sign * ny), (xy, sign * nx)))
                nr += 1
    A = sp.csr_matrix((V, (R, C)), shape=(nr, 9 * ne))
    K, th = np.arange(3 * ne), 2 * np.pi * np.arange(DIRECTIONS) / DIRECTIONS
    Y = sp.vstack([sp.csr_matrix((np.r_[np.full(3 * ne, np.cos(a) / 2), np.full(3 * ne, -np.cos(a) / 2),
                                        np.full(3 * ne, np.sin(a))], (np.r_[K, K, K], np.r_[3 * K, 3 * K + 1, 3 * K + 2])),
                                 shape=(3 * ne, 9 * ne)) for a in th], format='csr')
    return -_solve(c, A_ub=Y, b_ub=np.full(Y.shape[0], math.cos(math.pi / DIRECTIONS)), A_eq=A, b_eq=np.zeros(nr),
                   bounds=(None, None))
