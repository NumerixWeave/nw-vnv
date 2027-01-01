"""Small linear elastic finite element solve for the tests: assembles the stiffness of a mesh with the
solver's integration rule (fem.solver_rule), applies the deck's zero Dirichlet conditions and nodal
loads and solves directly with scipy. It solves the same discrete problem as TiFEM for the
quasi-static small-strain decks of tools/build_tet.py, so mesh properties that change the converged
answer can be checked without the solver."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from vvlib import common, fem


def stiffness(mesh, E, nu):
    """Global stiffness matrix (3N, 3N) in N/m, degrees of freedom node-major (x, y, z)."""
    n = mesh.conn.shape[1]
    xi, w = fem.solver_rule(n)
    _, detJ, dNdx = fem.geometry(mesh.coords[mesh.conn], xi)
    lam, mu = fem.lame_parameters(E, nu)
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[range(3), range(3)] += 2 * mu
    D[3:, 3:] = mu * np.eye(3)
    B = np.zeros(dNdx.shape[:2] + (6, 3 * n))
    for a in range(n):
        g = dNdx[:, :, a]
        for i in range(3):
            B[:, :, i, 3 * a + i] = g[..., i]
        # Engineering shear strains xy, yz, xz.
        for row, (i, j) in zip((3, 4, 5), ((0, 1), (1, 2), (0, 2))):
            B[:, :, row, 3 * a + i] = g[..., j]
            B[:, :, row, 3 * a + j] = g[..., i]
    Ke = np.einsum('eq,eqia,ij,eqjb->eab', detJ * w, B, D, B)
    dof = (3 * mesh.conn[:, :, None] + np.arange(3)).reshape(len(mesh.conn), -1)
    rows = np.repeat(dof, 3 * n, axis=1).ravel()
    cols = np.tile(dof, (1, 3 * n)).ravel()
    N = 3 * len(mesh.coords)
    return sp.csr_matrix((Ke.ravel(), (rows, cols)), shape=(N, N))


def solve(mesh, deck, E, nu, forces=None):
    """Nodal displacement (N, 3) in m of the deck's loads, or of nodal `forces` (N, 3) in N when
    given, with the deck's zero Dirichlet conditions."""
    K = stiffness(mesh, E, nu)
    F = (common.nodal_loads(deck, mesh) if forces is None else np.asarray(forces, dtype=float)).ravel()
    fixed = np.zeros(len(F), dtype=bool)
    for bc in deck['boundary_conditions']['dirichlet']:
        if float(bc['value']) != 0.0:
            raise ValueError('only zero Dirichlet conditions are supported')
        for c in bc.get('components', 'xyz'):
            fixed[3 * mesh.nsets[bc['region']] + 'xyz'.index(c)] = True
    free = ~fixed
    u = np.zeros(len(F))
    u[free] = spl.spsolve(K[free][:, free].tocsc(), F[free])
    return u.reshape(-1, 3)
