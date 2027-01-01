"""Orthotropic stiffness in Pattern-1 tensorial Voigt order and its rotation into the mesh axes.

A 6x6 matrix in order 11 22 33 12 13 23 holds the tensor components: entry (a, b) is C_ijkl of the
index pairs a = (ij), b = (kl), so the shear diagonal holds the shear moduli. This is the layout of
the solver's Elastic.model 'field' card (C_voigt). Units: Pa.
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
    """Pattern-1 stiffness from a compliance with engineering shear strains: the inverse is the
    engineering stiffness, whose entries are already the tensor components C_ijkl. The result is
    symmetrized to remove the round-off of the inversion."""
    C = np.linalg.inv(S)
    return 0.5 * (C + C.T)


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


def rotation_z(angle_deg):
    """Rotation matrix R (3, 3) whose columns are the material axes 1, 2, 3 in the mesh axes for a
    ply at `angle_deg` degrees from x about z: axis 1 = (cos, sin, 0), axis 3 = z."""
    a = np.deg2rad(float(angle_deg))
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rotate_stiffness(C6, R):
    """Pattern-1 stiffness in the mesh axes, C_ijkl = R_ia R_jb R_kc R_ld C'_abcd, from the stiffness
    C6 (6, 6) in the material axes and a rotation R (..., 3, 3) with the material axes as columns."""
    T = to_tensor4(C6)
    return to_pattern1(np.einsum('...ia,...jb,...kc,...ld,...abcd->...ijkl', R, R, R, R, T))


def contract(C6, eps):
    """sigma_ij = C_ijkl eps_kl (..., 3, 3) for Pattern-1 stiffness (..., 6, 6) and symmetric strain
    tensors eps (..., 3, 3)."""
    return np.einsum('...ijkl,...kl->...ij', to_tensor4(C6), eps)
