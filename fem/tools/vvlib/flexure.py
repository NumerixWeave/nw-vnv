"""Independent linear elastic reference for the V06b (end-notched flexure) and V06c (mixed-mode
bending) specimens, and the beam-theory formulas used as asymptotic checks.

The reference solves the arms of the run's own mesh with numpy and scipy, without the solver
under test and without a cohesive law: HEX8 elements with the 2x2x2 rule (the solver's full
integration), small strain, isotropic. Along the interface the facing nodes of the two arms are
either tied (all three displacements equal, the bonded part x >= a) or free (the crack x < a).
Free crack pairs get unilateral frictionless contact: the normal gaps of the crack pairs are
condensed from one factorization of the open-crack system and the contact forces follow from a
non-negative least-squares problem, so no pair opens under compression or passes through its
partner. The crack length a can be any node line of the interface, so
compliance C(a) and its slope are evaluated from a sweep of crack lengths on the same mesh.

Energy release rates at the front come from the virtual crack closure technique (VCCT) for
8-node bricks: G = -sum_j F_j . D_j / (2 dx W), with F_j the force the lower arm exerts on the
upper node of the j-th tip pair (x = a), D_j the opening (upper minus lower displacement) of the
pair one element behind (x = a - dx) and W the modelled width. The normal (z) part is G_I, the
in-plane parts (x and y) G_II.

Units: m, N, Pa, J/m^2. Quantities of the modelled width unless stated otherwise.

Beam theory (h one arm's thickness, b width, L half span, a crack length from the left support):
  ENF   C = (2 L^3 + 3 a^3) / (8 E b h^3),  G_II = 9 P^2 a^2 / (16 E b^2 h^3)
        corrected (Wang and Williams 1992): a -> a + 0.42 chi h in the a^3 term
  MMB   lever load P at L + c: P_I = P (3c - L) / (4L) opens the arm ends, P_II = P (c + L) / L
        bends the beam; G_I = 12 P_I^2 a^2 / (E b^2 h^3), G_II = 9 P_II^2 a^2 / (16 E b^2 h^3);
        load-point compliance C = ((3c - L) / (4L))^2 C_DCB + ((c + L) / L)^2 C_ENF with
        C_DCB = 8 a^3 / (E b h^3) (Reeder and Crews 1990)
  BK    G_c(m) = G_Ic + (G_IIc - G_Ic) m^eta, m = G_II / (G_I + G_II)
"""
import math

import numpy as np

from . import fem

INTERFACE_Z_TOL = 1e-9  # m; interface pairs lie on z = 0


def bk(m, GIc, GIIc, eta):
    """Benzeggagh-Kenane toughness at mode fraction m (scalar or array), J/m^2."""
    m = np.clip(np.asarray(m, dtype=float), 0.0, 1.0)
    out = GIc + (GIIc - GIc) * m ** eta
    return float(out) if out.ndim == 0 else out


def enf_compliance_beam(a, L, E, b, h, a_shift=0.0):
    """Beam-theory ENF midspan compliance (m/N, full width b); a_shift adds to a in the a^3 term."""
    return (2 * L ** 3 + 3 * (a + a_shift) ** 3) / (8 * E * b * h ** 3)


def enf_G_beam(P, a, E, b, h):
    """Beam-theory ENF energy release rate (J/m^2) at midspan load P (N, full width)."""
    return 9 * P ** 2 * a ** 2 / (16 * E * b ** 2 * h ** 3)


def enf_peak_beam(Gc, a, E, b, h):
    """Midspan load (N, full width) at which the beam-theory ENF G reaches Gc."""
    return 4 * b / (3 * a) * math.sqrt(E * h ** 3 * Gc)


def mmb_split(c, L):
    """(P_I / P, P_II / P) of the lever load P (Reeder and Crews)."""
    return (3 * c - L) / (4 * L), (c + L) / L


def mmb_beam(P, a, c, L, E, b, h):
    """Beam-theory MMB: dict of G_I, G_II (J/m^2), mode fraction and load-point compliance (m/N)
    for the lever load P (N, full width)."""
    sI, sII = mmb_split(c, L)
    GI = 12 * (sI * P) ** 2 * a ** 2 / (E * b ** 2 * h ** 3)
    GII = enf_G_beam(sII * P, a, E, b, h)
    C = sI ** 2 * 8 * a ** 3 / (E * b * h ** 3) + sII ** 2 * enf_compliance_beam(a, L, E, b, h)
    return dict(G_I=GI, G_II=GII, mix=GII / (GI + GII), C=C)


def mmb_lefm(a, c, L, E, b, h, GIc, GIIc, eta):
    """Beam-theory MMB on the toughness-limited branch at crack length a (0 < a <= L): dict of the
    lever load P (N, full width) at which G reaches the Benzeggagh-Kenane toughness of the beam
    mode fraction, the load-point deflection C P (m) and that mode fraction. Below L the beam
    mode fraction does not depend on a, so P falls as 1 / a. Past the saddle (a > L) the lever
    formulas no longer hold: G / P^2 falls with a and the load rises again."""
    if not 0 < a <= L * (1 + 1e-12):
        raise ValueError(f'the beam formulas of the lever hold for 0 < a <= L, got a = {a!r} m')
    r = mmb_beam(1.0, a, c, L, E, b, h)
    P = math.sqrt(bk(r['mix'], GIc, GIIc, eta) / (r['G_I'] + r['G_II']))
    return dict(P=P, deflection=r['C'] * P, mix=r['mix'])


def chi(E, nu):
    """Root-rotation factor chi of the corrected beam for an isotropic material (as vvlib.v06a)."""
    G = E / (2 * (1 + nu))
    gam = 1.18 * E / G
    return math.sqrt(E / (11 * G) * (3 - 2 * (gam / (1 + gam)) ** 2))


def stiffness(coords, conn, E, nu):
    """Global stiffness (3N, 3N), scipy CSR, of HEX8 elements conn (E, 8) with Young's modulus E
    (scalar or per element) and Poisson's ratio nu; DOFs node-major (x, y, z)."""
    import scipy.sparse as sp
    xi, w = fem.gauss_points()
    _, detJ, dNdx = fem.geometry(coords[conn], xi)
    Ee = np.broadcast_to(np.asarray(E, dtype=float), (len(conn),))
    lam, mu = fem.lame_parameters(1.0, nu)
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[range(3), range(3)] += 2 * mu
    D[3:, 3:] = mu * np.eye(3)
    B = np.zeros(dNdx.shape[:2] + (6, 24))
    for a in range(8):
        g = dNdx[:, :, a]
        for i in range(3):
            B[:, :, i, 3 * a + i] = g[..., i]
        for row, (i, j) in zip((3, 4, 5), ((0, 1), (1, 2), (0, 2))):
            B[:, :, row, 3 * a + i] = g[..., j]
            B[:, :, row, 3 * a + j] = g[..., i]
    DB = np.einsum('ij,eqjb->eqib', D, B)
    Ke = np.einsum('eq,eqia,eqib->eab', Ee[:, None] * detJ * w, B, DB)
    dof = (3 * conn[:, :, None] + np.arange(3)).reshape(len(conn), -1)
    rows = np.repeat(dof, 24, axis=1).ravel()
    cols = np.tile(dof, (1, 24)).ravel()
    n = 3 * len(coords)
    return sp.csr_matrix((Ke.ravel(), (rows, cols)), shape=(n, n))


def line_weights(coords, rows):
    """Weights (sum 1) of a uniform load over the nodes `rows`: trapezoidal in x and y on their grid."""
    w = np.ones(len(rows))
    for axis in (0, 1):
        v = np.round(coords[rows, axis], 12)
        u = np.unique(v)
        if len(u) > 1:
            h = np.diff(u)
            tw = np.zeros(len(u))
            tw[:-1] += h / 2
            tw[1:] += h / 2
            w = w * tw[np.searchsorted(u, v)]
    return w / w.sum()


class Model:
    """Arms of a V06b/V06c mesh for the independent solve.

    coords (N, 3), conn (E, 8) arm elements only, E and nu of the arms, `pairs` (P, 2) the
    interface node pairs (lower, upper) on z = 0, `nsets` the named node sets and dx (m)."""

    def __init__(self, coords, conn, E, nu, pairs, nsets, dx):
        self.coords = np.asarray(coords, dtype=float)
        self.conn = np.asarray(conn)
        self.E, self.nu, self.dx = float(E), float(nu), float(dx)
        self.pairs = np.asarray(pairs)
        self.nsets = {k: np.asarray(v) for k, v in nsets.items()}
        self.K = stiffness(self.coords, self.conn, self.E, self.nu)
        self.x_pair = self.coords[self.pairs[:, 0], 0]
        self.width = float(np.ptp(self.coords[np.unique(self.conn), 1]))

    @classmethod
    def from_mesh(cls, mesh, qconn, qsets, E, nu, arm_set='region_0', blocks=('COHESIVE_QUAD4', 'PRECRACK_QUAD4')):
        """Model from vvlib.v06a.read_mesh output: arm elements of `arm_set`, interface pairs
        from the face sets of `blocks` that lie on z = 0 (saddle faces of the lever are left out)."""
        conn = mesh.conn[mesh.elsets[arm_set]] if arm_set in mesh.elsets else mesh.conn
        pairs = []
        for name in blocks:
            if name not in qsets or name + '_top' not in qsets:
                continue
            bot, top = qconn[qsets[name]], qconn[qsets[name + '_top']]
            pairs.append(np.stack([bot.ravel(), top.ravel()], axis=1))
        pairs = np.unique(np.concatenate(pairs), axis=0)
        pairs = pairs[np.abs(mesh.coords[pairs[:, 0], 2]) < INTERFACE_Z_TOL]
        x = mesh.coords[:, 0]
        dx = float(np.diff(np.unique(np.round(x[np.unique(conn)], 12))).min())
        return cls(mesh.coords, conn, E, nu, pairs, mesh.nsets, dx)

    def _reduce(self, fixed, ties):
        """Map of every DOF to a reduced index (-1 for a fixed DOF): `fixed` boolean (3N,), `ties`
        (T, 2) DOF pairs made equal. Returns (master (3N,), n_reduced)."""
        n = len(fixed)
        parent = np.arange(n)

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i, j in ties:
            ri, rj = root(i), root(j)
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)
        roots = np.array([root(i) for i in range(n)])
        fixed_root = np.zeros(n, dtype=bool)
        fixed_root[roots[fixed]] = True
        free_roots = np.unique(roots[~fixed_root[roots]])
        index = -np.ones(n, dtype=int)
        index[free_roots] = np.arange(len(free_roots))
        return index[roots], len(free_roots)

    def solve(self, a, dirichlet=(), forces=None, contact=True):
        """Linear solve with the crack ending at x = a (pairs with x < a - dx/4 are crack pairs).

        dirichlet: (node set name, component 0..2, value m) triples. forces: (N, 3) nodal forces
        (N) or None. With `contact` the crack pairs get unilateral frictionless contact, else they
        are free. The contact problem is condensed onto the normal gaps of the crack pairs (one
        factorization of the open-crack system) and solved as a non-negative least-squares problem.
        Returns dict u (N, 3), f (N, 3) = K u (nodal force of the elements), the contact state of
        the crack pairs, their contact forces (N, > 0 in compression) and the contact pair count."""
        import scipy.sparse as sp
        import scipy.sparse.linalg as spl
        N = len(self.coords)
        fixed = np.zeros(3 * N, dtype=bool)
        value = np.zeros(3 * N)
        unused = np.ones(N, dtype=bool)
        unused[self.conn] = False  # nodes of the lever and others outside the arms
        fixed[np.flatnonzero(np.repeat(unused, 3))] = True
        for name, comp, v in dirichlet:
            d = 3 * self.nsets[name] + comp
            fixed[d] = True
            value[d] = v
        crack = self.x_pair < a - self.dx / 4
        lo, up = self.pairs[:, 0], self.pairs[:, 1]
        ties = np.concatenate([np.stack([3 * lo[~crack] + c, 3 * up[~crack] + c], axis=1) for c in range(3)])
        F = np.zeros(3 * N) if forces is None else np.asarray(forces, dtype=float).ravel()
        lo_c, up_c = lo[crack], up[crack]
        if contact and np.any(fixed[np.concatenate([3 * lo_c + 2, 3 * up_c + 2])]):
            raise ValueError('a crack face node carries a prescribed z displacement')
        master, nr = self._reduce(fixed, ties)
        free = master >= 0
        T = sp.csr_matrix((np.ones(free.sum()), (np.flatnonzero(free), master[free])), shape=(3 * N, nr))
        lu = spl.splu((T.T @ self.K @ T).tocsc())

        def expand(ur):
            u = value.copy()
            u[free] = ur[master[free]]
            return u

        u = expand(lu.solve(T.T @ (F - self.K @ value)))
        n_c = len(lo_c)
        lam = np.zeros(n_c)
        active = np.zeros(n_c, dtype=bool)
        it = 0
        if contact and n_c:
            # Unit pair force: +1 on the upper node, -1 on the lower node (z), reduced.
            Br = sp.csr_matrix((np.r_[np.ones(n_c), -np.ones(n_c)],
                                (np.r_[master[3 * up_c + 2], master[3 * lo_c + 2]], np.r_[np.arange(n_c), np.arange(n_c)])),
                               shape=(nr, n_c)).tocsc()
            W = np.empty((n_c, n_c))
            for j0 in range(0, n_c, 256):
                Z = lu.solve(Br[:, j0:j0 + 256].toarray())
                W[:, j0:j0 + 256] = (Br.T @ Z)
            W = 0.5 * (W + W.T)
            g0 = u[3 * up_c + 2] - u[3 * lo_c + 2]
            # The contact forces minimise 1/2 lam W lam + g0 lam over lam >= 0 (W symmetric
            # positive definite); with W = R^T R that is the non-negative least-squares problem
            # min |R lam + R^-T g0|.
            from scipy.optimize import nnls
            R = np.linalg.cholesky(W).T
            lam, _ = nnls(R, -np.linalg.solve(R.T, g0), maxiter=50 * n_c)
            active = lam > 0
            it = int(active.sum())
            Fc = np.zeros(3 * N)
            Fc[3 * up_c + 2] += lam
            Fc[3 * lo_c + 2] -= lam
            u = expand(lu.solve(T.T @ (F + Fc - self.K @ value)))
        f = self.K @ u
        return dict(u=u.reshape(N, 3), f=f.reshape(N, 3), contact=active, contact_force=lam, iterations=it,
                    crack=crack)

    def vcct(self, sol, a):
        """(G_I, G_II) in J/m^2 at the front x = a of the solution `sol` (see the module docstring)."""
        u, f = sol['u'], sol['f']
        lo, up = self.pairs[:, 0], self.pairs[:, 1]
        tip = np.isclose(self.x_pair, a, atol=self.dx / 4)
        behind = np.isclose(self.x_pair, a - self.dx, atol=self.dx / 4)
        if not tip.any() or not behind.any():
            raise ValueError(f'no interface node line at x = {a} m or one element behind it')
        y_tip, y_b = self.coords[up[tip], 1], self.coords[up[behind], 1]
        order_t, order_b = np.argsort(y_tip), np.argsort(y_b)
        Ft = f[up[tip]][order_t]
        D = (u[up[behind]] - u[lo[behind]])[order_b]
        if len(Ft) != len(D):
            raise ValueError('tip and behind lines hold different node counts')
        den = 2 * self.dx * self.width
        return float(-(Ft[:, 2] * D[:, 2]).sum() / den), float(-(Ft[:, :2] * D[:, :2]).sum() / den)


# Specimen loadings -------------------------------------------------------------------------------

def enf_dirichlet(w0):
    """Supports, symmetry and the midspan deflection w0 (m, downward) of the V06b deck."""
    return [('support_left', 0, 0.0), ('support_left', 2, 0.0), ('support_right', 2, 0.0), ('side_sym', 1, 0.0),
            ('load_line', 2, -w0)]


def enf(model, a, w0=1e-4):
    """ENF solve at crack length a (m): compliance C = w0 / P (m/N, modelled width), P the
    midspan load (N), the VCCT G_I and G_II per unit P^2 (J/m^2/N^2) and the count of crack pairs
    in contact."""
    sol = model.solve(a, enf_dirichlet(w0))
    P = -float(sol['f'][model.nsets['load_line'], 2].sum())
    GI, GII = model.vcct(sol, a)
    return dict(a=a, P=P, C=w0 / P, G_I_per_P2=GI / P ** 2, G_II_per_P2=GII / P ** 2,
                contact_pairs=int(sol['contact'].sum()), iterations=sol['iterations'], sol=sol)


def mmb_dirichlet():
    return [('hinge_lower', 0, 0.0), ('hinge_lower', 2, 0.0), ('support_right', 2, 0.0), ('side_sym', 1, 0.0)]


def mmb_forces(model, F_h, F_s):
    """Nodal forces (N, 3): F_h upwards spread over hinge_upper, F_s downwards over saddle_arm
    (uniform pressure under the saddle), both of the modelled width (N)."""
    F = np.zeros((len(model.coords), 3))
    for name, total in (('hinge_upper', F_h), ('saddle_arm', -F_s)):
        rows = model.nsets[name]
        F[rows, 2] += total * line_weights(model.coords, rows)
    return F


def lever_displacement(model, u, c, L):
    """Rigid-lever load-point deflection (m, downward) from the hinge and saddle-centre motion."""
    w_h = -float(u[model.nsets['hinge_upper'], 2].mean())
    w_s = -float(u[model.nsets['saddle_center'], 2].mean())
    return w_s + c / L * (w_s - w_h)


def mmb(model, a, c, L, P=1.0, contact=True):
    """MMB solve at crack length a with lever load P (N, modelled width) at lever arm c (m):
    compliance (m/N), VCCT G_I, G_II (J/m^2), mode fraction, contact pair count."""
    sol = model.solve(a, mmb_dirichlet(), mmb_forces(model, c / L * P, (c + L) / L * P), contact=contact)
    GI, GII = model.vcct(sol, a)
    return dict(a=a, P=P, C=lever_displacement(model, sol['u'], c, L) / P, G_I=GI, G_II=GII,
                mix=GII / (GI + GII) if GI + GII > 0 else float('nan'), contact_pairs=int(sol['contact'].sum()),
                min_gap=float((sol['u'][model.pairs[sol['crack'], 1], 2] - sol['u'][model.pairs[sol['crack'], 0], 2]).min())
                if sol['crack'].any() else float('nan'), sol=sol)


def calibrate_lever(model, a, L, target, c_range=None, tol=1e-6):
    """Lever arm c (m) whose VCCT mode fraction at crack length a equals `target`, from the two
    unit loadings without contact (hinge force alone, saddle force alone; the fields superpose
    while the notch stays open). Returns (c, mode fraction at c) and checks with a solve with
    contact that the notch stays open (RuntimeError otherwise)."""
    A = model.solve(a, mmb_dirichlet(), mmb_forces(model, 1.0, 0.0), contact=False)
    B = model.solve(a, mmb_dirichlet(), mmb_forces(model, 0.0, 1.0), contact=False)
    lo, up = model.pairs[:, 0], model.pairs[:, 1]
    tip = np.isclose(model.x_pair, a, atol=model.dx / 4)
    behind = np.isclose(model.x_pair, a - model.dx, atol=model.dx / 4)
    ot, ob = np.argsort(model.coords[up[tip], 1]), np.argsort(model.coords[up[behind], 1])

    def parts(s):
        return s['f'][up[tip]][ot], (s['u'][up[behind]] - s['u'][lo[behind]])[ob]

    (FA, DA), (FB, DB) = parts(A), parts(B)

    def mix(c):
        al, be = c / L, (c + L) / L
        Fv, Dv = al * FA + be * FB, al * DA + be * DB
        GI = -(Fv[:, 2] * Dv[:, 2]).sum()
        GII = -(Fv[:, :2] * Dv[:, :2]).sum()
        return GII / (GI + GII)

    lo_c, hi_c = c_range or (L / 3 * (1 + 1e-9), 50 * L)
    if not (mix(lo_c) >= target >= mix(hi_c)):
        raise ValueError(f'mode fraction {target} is outside [{mix(hi_c):.4g}, {mix(lo_c):.4g}] for c in '
                         f'[{lo_c:.4g}, {hi_c:.4g}] m')
    for _ in range(200):
        mid = 0.5 * (lo_c + hi_c)
        if mix(mid) > target:
            lo_c = mid
        else:
            hi_c = mid
        if hi_c - lo_c < tol * L:
            break
    c = 0.5 * (lo_c + hi_c)
    check = mmb(model, a, c, L)
    if check['contact_pairs']:
        raise RuntimeError(f'the notch closes at the calibrated lever arm c = {c} m ({check["contact_pairs"]} '
                           f'pairs in contact); the superposition does not hold')
    return c, mix(c)


def fit_compliance(a, C):
    """Least-squares cubic C(a) = p0 + p1 a + p2 a^2 + p3 a^3 through compliances C at crack lengths
    a. The ENF calibration form of ASTM D7905, C0 + m a^3, is its special case; the lever
    compliance of the MMB also holds the root-rotation terms of the opening part, (a + chi h)^3.
    Returns dict p (4,), the largest relative residual and the fitted range of a."""
    a, C = np.asarray(a, dtype=float), np.asarray(C, dtype=float)
    A = np.stack([a ** k for k in range(4)], axis=1)
    p, *_ = np.linalg.lstsq(A, C, rcond=None)
    return dict(p=p, residual=float(np.max(np.abs(A @ p - C) / np.abs(C))), a_min=float(a.min()),
                a_max=float(a.max()))


def compliance_at(fit, a):
    p = fit['p']
    return p[0] + p[1] * a + p[2] * a ** 2 + p[3] * a ** 3


def compliance_slope(fit, a):
    """dC/da of the fit at a."""
    p = fit['p']
    return p[1] + 2 * p[2] * a + 3 * p[3] * a ** 2


def crack_from_compliance(fit, C):
    """Crack length whose fitted compliance is C (array), NaN outside the fitted range. The fit
    must grow with a over its range (ValueError otherwise)."""
    grid = np.linspace(fit['a_min'], fit['a_max'], 4001)
    Cg = compliance_at(fit, grid)
    if not np.all(np.diff(Cg) > 0):
        raise ValueError('the fitted compliance does not grow with the crack length')
    C = np.asarray(C, dtype=float)
    return np.where((C >= Cg[0]) & (C <= Cg[-1]), np.interp(C, Cg, grid), np.nan)
