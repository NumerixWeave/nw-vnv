"""Layered beam of unit width in three-point bending: an independent reference for case N05.

The beam spans L between the supports and carries a line force q (N per m of width) at mid-span;
z is the thickness coordinate (upwards), ply k occupies z_k <= z <= z_{k+1} with axial modulus E_k
and transverse shear modulus G_k. Plane sections stay plane (Euler-Bernoulli bending), the
neutral axis is z0 = sum E_k S_k / sum E_k A_k, and

    sigma_xx(x, z) = -M(x) (z - z0) E_k / EI,   EI = sum E_k int (z - z0)^2 dz,

with M the sagging moment, q L / 4 at mid-span. The transverse shear stress follows from the
equilibrium d sigma_xx / dx + d tau_xz / dz = 0 with a free bottom face. In the frame of the
case drawing (support A at x = 0, load C at x = L / 2) the shear resultant between A and C is
-q / 2, so

    tau_xz(z) = (q / 2) / EI * int_{z_bottom}^{z} E (z' - z0) dz'     (negative).

The mid-span deflection adds the shear part found by the unit-load method with this shear stress
distribution, w = -(q L^3 / (48 EI) + q L f / 4), f = int tau_1(z)^2 / G(z) dz, tau_1 the shear
stress of a unit shear resultant. A free strip (sigma_yy = 0) takes E_k = 1 / S_xx of the ply; a
strip in cylindrical bending (eps_yy = 0) takes 1 / (S_xx - S_xy^2 / S_yy). Units: m, Pa, N/m.
"""
import numpy as np


class LayeredBeam:
    """Bending and shear of a layered section; z (n + 1,) increasing, E and G (n,) in Pa."""

    def __init__(self, z, E, G):
        self.z = np.asarray(z, dtype=float)
        self.E = np.asarray(E, dtype=float)
        self.G = np.asarray(G, dtype=float)
        if len(self.z) != len(self.E) + 1 or len(self.G) != len(self.E) or not np.all(np.diff(self.z) > 0):
            raise ValueError('need n + 1 increasing interface coordinates and n moduli')
        a, b = self.z[:-1], self.z[1:]
        self.z0 = float(np.sum(self.E * (b ** 2 - a ** 2) / 2) / np.sum(self.E * (b - a)))
        self.EI = float(np.sum(self.E * ((b - self.z0) ** 3 - (a - self.z0) ** 3) / 3))

    def ply(self, z, side='below'):
        """Index of the ply holding z; at an interface the ply below or above it (`side`)."""
        z = float(z)
        if side == 'below':
            k = int(np.searchsorted(self.z, z, side='left')) - 1
        else:
            k = int(np.searchsorted(self.z, z, side='right')) - 1
        return int(np.clip(k, 0, len(self.E) - 1))

    def first_moment(self, z):
        """int_{z_bottom}^{z} E (z' - z0) dz' in Pa m^2."""
        z = float(z)
        a, b = self.z[:-1], np.minimum(self.z[1:], z)
        keep = b > a
        return float(np.sum(self.E[keep] * ((b[keep] - self.z0) ** 2 - (a[keep] - self.z0) ** 2) / 2))

    def sigma_xx(self, M, z, side='below'):
        """Bending stress (Pa) at z for a sagging moment M (N m per m of width)."""
        return float(-M * (z - self.z0) * self.E[self.ply(z, side)] / self.EI)

    def tau_xz(self, V, z):
        """Transverse shear stress (Pa) at z for a shear resultant V = int tau_xz dz (N/m); continuous
        across interfaces."""
        return float(-V * self.first_moment(z) / self.EI)

    def shear_flexibility(self, points=64):
        """f = int tau_1^2 / G dz (1 / (Pa m)) for a unit shear resultant, by Gauss-Legendre per ply."""
        g, w = np.polynomial.legendre.leggauss(points)
        total = 0.0
        for k in range(len(self.E)):
            a, b = self.z[k], self.z[k + 1]
            zz = 0.5 * (a + b) + 0.5 * (b - a) * g
            tau = np.array([self.tau_xz(1.0, v) for v in zz])
            total += 0.5 * (b - a) * float(np.sum(w * tau ** 2)) / self.G[k]
        return total


def three_point(beam, span, q):
    """Reference values of the three-point bend with line force q (N/m) at mid-span over `span` (m):
    dict with the mid-span moment (N m/m), the shear resultant between A and C (N/m), the bending
    and shear parts of the mid-span deflection and the total deflection (m, negative downwards)."""
    M = q * span / 4
    w_b = q * span ** 3 / (48 * beam.EI)
    w_s = q * span * beam.shear_flexibility() / 4
    return dict(M=M, V=-q / 2, w_bending=-w_b, w_shear=-w_s, w=-(w_b + w_s))


def ply_moduli(C_mesh, mode='free'):
    """Axial modulus along x and shear modulus G_xz (Pa) of plies from their Pattern-1 stiffness
    (n, 6, 6) in the mesh axes. mode 'free' (sigma_yy = sigma_zz = 0) or 'cylindrical'
    (eps_yy = 0, sigma_zz = 0)."""
    S = np.linalg.inv(np.asarray(C_mesh, dtype=float))
    if mode == 'free':
        E = 1.0 / S[:, 0, 0]
    elif mode == 'cylindrical':
        E = 1.0 / (S[:, 0, 0] - S[:, 0, 1] ** 2 / S[:, 1, 1])
    else:
        raise ValueError(f'mode {mode!r} is not free or cylindrical')
    return E, 1.0 / S[:, 4, 4]
