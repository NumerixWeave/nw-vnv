"""Bonded cylinder of cylindrically orthotropic layers in generalized plane strain, and the rotation
of a layer's stiffness and thermal strain into the mesh axes.

Closed form. Each layer has a constant stiffness in the cylindrical axes (r, theta, z) and a
uniform temperature change dT. With u(r) the radial displacement and eps_z = eps0 the same in all
layers, sigma = C (eps - alpha dT) with eps_r = u', eps_theta = u / r. Radial equilibrium gives
    C_rr (u'' + u' / r) - C_tt u / r^2 + g / r = 0,  g = (C_rz - C_tz) eps0 - (beta_r - beta_t) dT,
with beta = C alpha (normal components only). The solution in a layer is
    u = A r^k + B r^-k + D r,  k = sqrt(C_tt / C_rr),  D = g / (C_tt - C_rr),
and D = 0 when k = 1 (isotropic layer, g = 0). The unknowns A, B of every layer and eps0 follow
from sigma_r = -p_in at the bore, sigma_r = -p_out at the outside, u and sigma_r continuous at
every bond and the axial condition: zero net axial force (axial='zero_force'), eps0 = 0
(axial='plane_strain') or a given eps0 (axial=<float>). Shear moduli do not enter.

Stiffness matrices are 6x6 in Pattern-1 tensorial Voigt order 11 22 33 12 13 23: entry (a, b) is
the tensor component C_ijkl of the index pairs a = (ij), b = (kl), so the shear diagonal holds the
shear moduli. In the cylindrical basis the pairs are (rr, tt, zz, rt, rz, tz). Units: m, Pa, 1/K.
"""
import numpy as np

PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def orthotropic_compliance(E, nu, G):
    """6x6 compliance (engineering shear strains) of an orthotropic material in its own axes.

    E = (E_1, E_2, E_3) in Pa; nu = (nu_12, nu_13, nu_23) with nu_ij = -eps_j / eps_i under a
    stress along i; G = (G_12, G_13, G_23) in Pa. Axes 1, 2, 3 are the axes of the 6x6 order."""
    E1, E2, E3 = (float(v) for v in E)
    n12, n13, n23 = (float(v) for v in nu)
    S = np.zeros((6, 6))
    S[0, 0], S[1, 1], S[2, 2] = 1 / E1, 1 / E2, 1 / E3
    S[0, 1] = S[1, 0] = -n12 / E1
    S[0, 2] = S[2, 0] = -n13 / E1
    S[1, 2] = S[2, 1] = -n23 / E2
    S[3, 3], S[4, 4], S[5, 5] = (1 / float(g) for g in G)
    return S


def stiffness_pattern1(S):
    """Pattern-1 tensorial stiffness from a compliance with engineering shear strains: the inverse
    is the engineering stiffness, whose entries are already the tensor components C_ijkl. The
    result is symmetrized to remove the round-off of the inversion."""
    C = np.linalg.inv(S)
    return 0.5 * (C + C.T)


def isotropic_pattern1(E, nu):
    """Pattern-1 stiffness of an isotropic material (Pa)."""
    G = E / (2 * (1 + nu))
    return stiffness_pattern1(orthotropic_compliance((E, E, E), (nu, nu, nu), (G, G, G)))


def to_tensor4(C6):
    """Full stiffness tensors (..., 3, 3, 3, 3) from Pattern-1 matrices (..., 6, 6)."""
    C6 = np.asarray(C6, dtype=float)
    T = np.zeros(C6.shape[:-2] + (3, 3, 3, 3))
    for a, (i, j) in enumerate(PAIRS):
        for b, (k, m) in enumerate(PAIRS):
            v = C6[..., a, b]
            for p, q in {(i, j), (j, i)}:
                for s, t in {(k, m), (m, k)}:
                    T[..., p, q, s, t] = v
    return T


def to_pattern1(T):
    """Pattern-1 matrices (..., 6, 6) from full stiffness tensors (..., 3, 3, 3, 3)."""
    T = np.asarray(T, dtype=float)
    out = np.zeros(T.shape[:-4] + (6, 6))
    for a, (i, j) in enumerate(PAIRS):
        for b, (k, m) in enumerate(PAIRS):
            out[..., a, b] = T[..., i, j, k, m]
    return out


def cylindrical_basis(theta):
    """Rotation matrices R (..., 3, 3) whose columns are e_r, e_theta, e_z at polar angles theta
    (rad) about the z axis. A tensor with components T' in (r, theta, z) has components
    R T' R^T in (x, y, z)."""
    c, s = np.cos(theta), np.sin(theta)
    R = np.zeros(np.shape(theta) + (3, 3))
    R[..., 0, 0], R[..., 1, 0] = c, s
    R[..., 0, 1], R[..., 1, 1] = -s, c
    R[..., 2, 2] = 1.0
    return R


def rotate_stiffness(C6, R):
    """Pattern-1 stiffness in the mesh axes, C_ijkl = R_ia R_jb R_kc R_ld C'_abcd, from the
    stiffness C6 (6, 6) or (..., 6, 6) in the local axes and rotations R (..., 3, 3)."""
    T = to_tensor4(C6)
    return to_pattern1(np.einsum('...ia,...jb,...kc,...ld,...abcd->...ijkl', R, R, R, R, T))


def rotate_tensor2(t, R):
    """Second-order tensors R t R^T (..., 3, 3) from local components t (..., 3, 3) or (3, 3)."""
    return np.einsum('...ia,...ab,...jb->...ij', R, t, R)


def contract(C6, eps):
    """sigma_ij = C_ijkl eps_kl (..., 3, 3) for Pattern-1 stiffness (..., 6, 6) and symmetric strain
    tensors eps (..., 3, 3)."""
    return np.einsum('...ijkl,...kl->...ij', to_tensor4(C6), eps)


def _power_integral(m, a, b):
    """Integral of r^m from a to b."""
    if abs(m + 1.0) < 1e-12:
        return float(np.log(b / a))
    return float((b ** (m + 1) - a ** (m + 1)) / (m + 1))


class Layer:
    """One layer: normal stiffness Cn (3, 3) in (r, theta, z), Pa; thermal expansion alpha (3,) in
    (r, theta, z), 1/K."""

    def __init__(self, Cn, alpha):
        self.Cn = np.asarray(Cn, dtype=float)
        self.alpha = np.asarray(alpha, dtype=float)
        self.beta = self.Cn @ self.alpha
        self.k = float(np.sqrt(self.Cn[1, 1] / self.Cn[0, 0]))
        self.isotropic_radial = abs(self.Cn[1, 1] - self.Cn[0, 0]) <= 1e-12 * self.Cn[0, 0]

    @classmethod
    def from_pattern1(cls, C6, alpha):
        """Layer from a 6x6 Pattern-1 stiffness in (r, theta, z) order and alpha in (r, theta, z)."""
        return cls(np.asarray(C6, dtype=float)[:3, :3], alpha)

    def particular(self, dT):
        """(d0, d1) with D = d0 + d1 eps0 the coefficient of the particular solution D r."""
        C = self.Cn
        a_t = (C[0, 2] - C[1, 2])
        a_b = -(self.beta[0] - self.beta[1]) * dT
        if self.isotropic_radial:
            beta_scale = float(np.abs(self.beta).max())
            if abs(C[0, 2] - C[1, 2]) > 1e-9 * C[0, 0] or abs(self.beta[0] - self.beta[1]) > 1e-9 * beta_scale:
                raise NotImplementedError('a layer with C_rr = C_tt and C_rz != C_tz or beta_r != beta_t '
                                          'needs an r ln r term')
            return 0.0, 0.0
        return a_b / (C[1, 1] - C[0, 0]), a_t / (C[1, 1] - C[0, 0])


class Solution:
    """Closed-form solution; build with solve()."""

    def __init__(self, layers, radii, dT, x):
        self.layers, self.radii, self.dT = layers, np.asarray(radii, dtype=float), float(dT)
        self.coef = x[:-1].reshape(-1, 2)
        self.eps0 = float(x[-1])

    def _layer(self, r, layer):
        if layer is None:
            layer = int(np.clip(np.searchsorted(self.radii, r, side='right') - 1, 0, len(self.layers) - 1))
        return layer

    def displacement(self, r, layer=None):
        """Radial displacement u (m) at radius r (m) in layer `layer` (default: the layer holding r)."""
        i = self._layer(r, layer)
        L, (A, B) = self.layers[i], self.coef[i]
        d0, d1 = L.particular(self.dT)
        return A * r ** L.k + B * r ** -L.k + (d0 + d1 * self.eps0) * r

    def strain(self, r, layer=None):
        """(eps_r, eps_theta, eps_z) total strains at radius r (m)."""
        i = self._layer(r, layer)
        L, (A, B) = self.layers[i], self.coef[i]
        d0, d1 = L.particular(self.dT)
        D = d0 + d1 * self.eps0
        du = L.k * A * r ** (L.k - 1) - L.k * B * r ** (-L.k - 1) + D
        return np.array([du, self.displacement(r, i) / r, self.eps0])

    def stress(self, r, layer=None):
        """(sigma_r, sigma_theta, sigma_z) in Pa at radius r (m)."""
        i = self._layer(r, layer)
        L = self.layers[i]
        return L.Cn @ (self.strain(r, i) - L.alpha * self.dT)

    def axial_force_per_radian(self):
        """Integral of sigma_z r dr over all layers (N per radian)."""
        total = 0.0
        for i, L in enumerate(self.layers):
            a, b = self.radii[i], self.radii[i + 1]
            total += _axial_row(L, a, b, self.dT, i, len(self.layers)) @ np.append(self.coef.ravel(), self.eps0)
            total += _axial_const(L, a, b, self.dT)
        return float(total)


def _rows(L, r, dT, i, n):
    """Coefficient rows (2n + 1,) and constants of u and sigma_r at radius r of layer i."""
    N = 2 * n + 1
    d0, d1 = L.particular(dT)
    u, du = np.zeros(N), np.zeros(N)
    u[2 * i], u[2 * i + 1], u[-1] = r ** L.k, r ** -L.k, d1 * r
    du[2 * i], du[2 * i + 1], du[-1] = L.k * r ** (L.k - 1), -L.k * r ** (-L.k - 1), d1
    e0 = np.zeros(N)
    e0[-1] = 1.0
    C = L.Cn
    sr = C[0, 0] * du + C[0, 1] * u / r + C[0, 2] * e0
    sr_c = C[0, 0] * d0 + C[0, 1] * d0 - L.beta[0] * dT
    return u, d0 * r, sr, sr_c


def _axial_row(L, a, b, dT, i, n):
    """Coefficient row of the integral of sigma_z r dr over [a, b] in layer i."""
    N = 2 * n + 1
    d0, d1 = L.particular(dT)
    C, k = L.Cn, L.k
    row = np.zeros(N)
    # r sigma_z = (C_rz k + C_tz) A r^k + (C_tz - C_rz k) B r^-k + (C_rz + C_tz) D r + (C_zz eps0 - beta_z dT) r
    row[2 * i] = (C[0, 2] * k + C[1, 2]) * _power_integral(k, a, b)
    row[2 * i + 1] = (C[1, 2] - C[0, 2] * k) * _power_integral(-k, a, b)
    row[-1] = ((C[0, 2] + C[1, 2]) * d1 + C[2, 2]) * _power_integral(1.0, a, b)
    return row


def _axial_const(L, a, b, dT):
    d0, _ = L.particular(dT)
    C = L.Cn
    return ((C[0, 2] + C[1, 2]) * d0 - L.beta[2] * dT) * _power_integral(1.0, a, b)


def solve(layers, radii, p_in, dT=0.0, axial='zero_force', p_out=0.0):
    """Closed-form solution for `layers` (list of Layer) between `radii` (n + 1 increasing radii, m)
    under internal pressure p_in and external pressure p_out (Pa, compressive positive) and a
    uniform temperature change dT (K). `axial` is 'zero_force', 'plane_strain' or a fixed eps0."""
    n = len(layers)
    radii = np.asarray(radii, dtype=float)
    if len(radii) != n + 1 or not np.all(np.diff(radii) > 0):
        raise ValueError('need n + 1 increasing radii for n layers')
    N = 2 * n + 1
    M, rhs = [], []
    _, _, sr, c = _rows(layers[0], radii[0], dT, 0, n)
    M.append(sr), rhs.append(-p_in - c)
    for i in range(n - 1):
        r = radii[i + 1]
        ua, uac, sa, sac = _rows(layers[i], r, dT, i, n)
        ub, ubc, sb, sbc = _rows(layers[i + 1], r, dT, i + 1, n)
        M.append(ua - ub), rhs.append(ubc - uac)
        M.append(sa - sb), rhs.append(sbc - sac)
    _, _, sr, c = _rows(layers[-1], radii[-1], dT, n - 1, n)
    M.append(sr), rhs.append(-p_out - c)
    if axial == 'zero_force':
        row, const = np.zeros(N), 0.0
        for i, L in enumerate(layers):
            row += _axial_row(L, radii[i], radii[i + 1], dT, i, n)
            const += _axial_const(L, radii[i], radii[i + 1], dT)
        M.append(row), rhs.append(-const)
    else:
        eps0 = 0.0 if axial == 'plane_strain' else float(axial)
        row = np.zeros(N)
        row[-1] = 1.0
        M.append(row), rhs.append(eps0)
    x = np.linalg.solve(np.array(M), np.array(rhs))
    return Solution(layers, radii, dT, x)
