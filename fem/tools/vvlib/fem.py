"""Element tools for trilinear HEX8, serendipity HEX20, linear TET4 and quadratic TET10: shape
functions, Gauss rules, Gauss-point-to-node extrapolation with nodal averaging, point evaluation
and volume integrals. Functions that take a connectivity or element node coordinates choose the
element from the number of nodes per element (8, 20, 4 or 10); shape, dshape and the extrapolation
matrix take it as `nodes`. The mass functions (kinetic_energy_consistent, lumped_mass) and
strain_energy are for bricks only.

Brick natural coordinates xi lie in [-1, 1]^3. Node order is C3D8: corners (-1,-1,-1), (1,-1,-1),
(1,1,-1), (-1,1,-1), then the same four at xi_3 = +1; C3D20 adds the mid-edge nodes in the order of
EDGES. Tetrahedron natural coordinates lie in the simplex x, y, z >= 0, x + y + z <= 1 with corners
(0,0,0), (1,0,0), (0,1,0), (0,0,1) in C3D4 order; C3D10 adds the mid-edge nodes of TET10_EDGES.
Physical coordinates are in m.
Tensors are full 3x3 arrays in the mesh frame; strain is the small-strain tensor (tensor shear).
"""
import numpy as np

CORNERS = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                    [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], dtype=float)
GAUSS_ABS = 1.0 / np.sqrt(3.0)

# The six faces of a C3D8 element as local node indices in cyclic order around each face.
FACES = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))

# Corner pairs of the mid-edge nodes 9 to 20 of a C3D20, as local node indices: bottom face, top
# face, vertical edges.
EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
_EDGE_INDEX = {frozenset(e): i for i, e in enumerate(EDGES)}
# The four edges of each face of FACES; edge k joins face corners k and k+1.
FACE_EDGES = tuple(tuple(_EDGE_INDEX[frozenset((f[k], f[(k + 1) % 4]))] for k in range(4)) for f in FACES)

# Natural coordinates of the 20 nodes of a C3D20.
HEX20_NODES = np.concatenate([CORNERS, np.array([0.5 * (CORNERS[a] + CORNERS[b]) for a, b in EDGES])])
# The faces of a C3D20 as 8 local node indices: the corners of FACES, then the mid-edge nodes of
# FACE_EDGES. QUAD8_NODES holds the matching natural coordinates on the face.
HEX20_FACES = tuple(f + tuple(8 + k for k in e) for f, e in zip(FACES, FACE_EDGES))
QUAD8_NODES = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [0, -1], [1, 0], [0, 1], [-1, 0]], dtype=float)

# Signs of 1/sqrt(3) of the eight hex20 integration points in solver output order: xi varies
# fastest, zeta slowest. Other than the hex8 output order (conventions.GAUSS_SIGNS).
HEX20_GAUSS_SIGNS = np.array([[-1, -1, -1], [1, -1, -1], [-1, 1, -1], [1, 1, -1],
                              [-1, -1, 1], [1, -1, 1], [-1, 1, 1], [1, 1, 1]], dtype=float)

# Corner pairs of the C3D10 mid-edge nodes 5 to 10, as local corner indices.
TET10_EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
TET_CORNERS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
TET10_NODES = np.concatenate([TET_CORNERS, np.array([0.5 * (TET_CORNERS[a] + TET_CORNERS[b])
                                                     for a, b in TET10_EDGES])])
# The four faces of a tetrahedron as local corners in the order whose right-hand normal points out
# of the element, followed by the local mid-edge nodes of their edges in the same cyclic order
# (C3D10). The first three entries are the faces of a C3D4.
TET_FACES = ((0, 2, 1, 6, 5, 4), (0, 1, 3, 4, 8, 7), (0, 3, 2, 7, 9, 6), (1, 2, 3, 5, 9, 8))

# Seven-point rule of degree 5 on the triangle (0, 0), (1, 0), (0, 1); the weights sum to its area 1/2.
_R15 = np.sqrt(15.0)
_A1, _B1, _A2, _B2 = (6 - _R15) / 21, (9 + 2 * _R15) / 21, (6 + _R15) / 21, (9 - 2 * _R15) / 21
TRI_POINTS = np.array([[1 / 3, 1 / 3], [_A1, _A1], [_B1, _A1], [_A1, _B1], [_A2, _A2], [_B2, _A2], [_A2, _B2]])
TRI_WEIGHTS = np.array([9 / 40] + [(155 - _R15) / 1200] * 3 + [(155 + _R15) / 1200] * 3) / 2

# Default tetrahedron integration points: the centroid, and the four points of the degree-2 rule,
# each nearer to one corner, in corner order.
_G, _H = (5 - np.sqrt(5)) / 20, (5 + 3 * np.sqrt(5)) / 20
TET4_POINTS = np.array([[0.25, 0.25, 0.25]])
TET10_POINTS = np.array([[_G, _G, _G], [_H, _G, _G], [_G, _H, _G], [_G, _G, _H]])

_INDEX = {'xx': (0, 0), 'yy': (1, 1), 'zz': (2, 2), 'yz': (1, 2), 'zy': (1, 2),
          'xz': (0, 2), 'zx': (0, 2), 'xy': (0, 1), 'yx': (0, 1)}


def _check_nodes(nodes):
    if nodes not in (8, 20, 4, 10):
        raise ValueError(f'elements with {nodes} nodes are not supported (8, 20, 4 or 10)')


def is_tet(nodes):
    """True for the 4-node and 10-node tetrahedra."""
    return nodes in (4, 10)


def _tet(p, nodes):
    """Values (..., n) and derivatives (..., n, 3) of the C3D4 or C3D10 functions at natural
    points p (..., 3)."""
    p = np.asarray(p, dtype=float)
    L = np.concatenate([1.0 - p.sum(axis=-1, keepdims=True), p], axis=-1)
    dL = np.concatenate([-np.ones((1, 3)), np.eye(3)])
    if nodes == 4:
        return L, np.broadcast_to(dL, L.shape + (3,)).copy()
    a, b = np.array(TET10_EDGES).T
    N = np.concatenate([L * (2 * L - 1), 4 * L[..., a] * L[..., b]], axis=-1)
    dN = np.concatenate([(4 * L - 1)[..., None] * dL,
                         4 * (L[..., b, None] * dL[a] + L[..., a, None] * dL[b])], axis=-2)
    return N, dN


def _serendipity(xi, nodes):
    """Values (..., n) and derivatives (..., n, d) at points xi (..., d) of the quadratic
    serendipity functions of a square (d = 2) or cube (d = 3) with corner and mid-edge nodes
    `nodes` (n, d). A mid-edge node has coordinate 0 along its edge."""
    d = nodes.shape[1]
    x = np.asarray(xi, dtype=float)[..., None, :]
    along = nodes == 0
    corner = ~along.any(axis=1)
    f = np.where(along, 1.0 - x ** 2, 1.0 + x * nodes)
    df = np.where(along, -2.0 * x, nodes)
    scale = np.where(corner, 0.5 ** d, 0.5 ** (d - 1))
    s = np.where(corner, np.sum(x * nodes, axis=-1) - (d - 1), 1.0)
    full = np.prod(f, axis=-1)
    dN = np.empty(f.shape)
    for j in range(d):
        others = np.prod(np.delete(f, j, axis=-1), axis=-1)
        dN[..., j] = scale * (df[..., j] * others * s + np.where(corner, full * nodes[:, j], 0.0))
    return scale * full * s, dN


def shape(xi, nodes=8):
    """Shape function values, shape (..., nodes), at natural points xi of shape (..., 3)."""
    _check_nodes(nodes)
    if is_tet(nodes):
        return _tet(xi, nodes)[0]
    if nodes == 20:
        return _serendipity(xi, HEX20_NODES)[0]
    xi = np.asarray(xi, dtype=float)
    return np.prod(1.0 + xi[..., None, :] * CORNERS, axis=-1) / 8.0


def dshape(xi, nodes=8):
    """Shape function derivatives dN_a/dxi_j, shape (..., nodes, 3)."""
    _check_nodes(nodes)
    if is_tet(nodes):
        return _tet(xi, nodes)[1]
    if nodes == 20:
        return _serendipity(xi, HEX20_NODES)[1]
    xi = np.asarray(xi, dtype=float)
    f = 1.0 + xi[..., None, :] * CORNERS
    out = np.empty(f.shape)
    for i, (j, k) in enumerate(((1, 2), (0, 2), (0, 1))):
        out[..., i] = CORNERS[:, i] * f[..., j] * f[..., k] / 8.0
    return out


def face_shape(ab):
    """Values (..., 8) of the 8-node face functions at points ab (..., 2) of a HEX20_FACES face."""
    return _serendipity(ab, QUAD8_NODES)[0]


def face_area_vectors(Xf, ab):
    """dX/da x dX/db, shape (F, Q, 3), of 8-node faces Xf (F, 8, 3) at face points ab (Q, 2). Its
    length is the area per unit da db. It points out of the element for every face of HEX20_FACES
    but the first, where it points inwards."""
    dN = _serendipity(ab, QUAD8_NODES)[1]
    tangents = np.einsum('qaj,fai->fqji', dN, Xf)
    return np.cross(tangents[..., 0, :], tangents[..., 1, :])


def face_rule(n):
    """Tensor-product Gauss-Legendre rule of a face: points (n^2, 2) and weights (n^2,)."""
    g, w = np.polynomial.legendre.leggauss(n)
    return np.array([[a, b] for a in g for b in g]), np.array([wa * wb for wa in w for wb in w])


def gauss_points(signs=None):
    """2x2x2 Gauss points and weights. `signs` (8, 3) of +-1 gives the point order; the default
    puts point g nearest to node g of the C3D8 order."""
    s = CORNERS if signs is None else np.asarray(signs, dtype=float)
    if s.shape != (8, 3) or not np.all(np.abs(s) == 1) or len({tuple(r) for r in s}) != 8:
        raise ValueError('signs must list the 8 distinct sign triples of a 2x2x2 rule')
    return s * GAUSS_ABS, np.ones(8)


def tri_shape(ab, nodes):
    """Values (Q, nodes) and derivatives (Q, nodes, 2) of the 3-node or 6-node triangle functions
    at points ab (Q, 2). Corners at (0, 0), (1, 0), (0, 1), then the mid-edge nodes of the edges
    1-2, 2-3, 3-1 (the order of a TET_FACES entry)."""
    a, b = ab[:, 0], ab[:, 1]
    L = np.stack([1 - a - b, a, b], axis=1)
    dL = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    if nodes == 3:
        return L, np.broadcast_to(dL, (len(ab), 3, 2))
    N = np.concatenate([L * (2 * L - 1), 4 * L[:, [0, 1, 2]] * L[:, [1, 2, 0]]], axis=1)
    dN = np.concatenate([(4 * L - 1)[..., None] * dL,
                         4 * (L[:, [1, 2, 0], None] * dL[[0, 1, 2]] + L[:, [0, 1, 2], None] * dL[[1, 2, 0]])],
                        axis=1)
    return N, dN


def tri_area_vectors(Xf, ab):
    """dX/da x dX/db, shape (F, Q, 3), of 3-node or 6-node triangle faces Xf (F, n, 3) at points ab
    (Q, 2). Its length is the area per unit da db; it points out of the element for faces taken
    from TET_FACES."""
    dN = tri_shape(ab, Xf.shape[1])[1]
    tangents = np.einsum('qaj,fai->fqji', dN, Xf)
    return np.cross(tangents[..., 0, :], tangents[..., 1, :])


def tet_rule(n):
    """Collapsed Gauss rule on the reference tetrahedron with n points per direction: points (n^3, 3)
    and weights (sum 1/6). Exact for polynomials of degree up to 2n - 3."""
    g, w = np.polynomial.legendre.leggauss(n)
    g, w = (g + 1) / 2, w / 2
    u, v, t = (a.ravel() for a in np.meshgrid(g, g, g, indexing='ij'))
    wu, wv, wt = (a.ravel() for a in np.meshgrid(w, w, w, indexing='ij'))
    pts = np.stack([u, v * (1 - u), t * (1 - u) * (1 - v)], axis=1)
    return pts, wu * wv * wt * (1 - u) ** 2 * (1 - v)


def solver_rule(nodes, points=None):
    """Integration points (Q, 3) and weights of the solver's standard rule for an element with
    `nodes` nodes: the 2x2x2 rule of the bricks (point order from `points`, signs (8, 3) of
    1/sqrt(3)), the centroid for TET4 and the four-point rule of degree 2 for TET10 (point order
    from `points`, natural coordinates (4, 3)). Each tetrahedron point carries the weight 1/6
    divided by the point count."""
    _check_nodes(nodes)
    if not is_tet(nodes):
        return gauss_points(points)
    if points is None:
        points = TET4_POINTS if nodes == 4 else TET10_POINTS
    xi = np.asarray(points, dtype=float).reshape(-1, 3)
    want = 1 if nodes == 4 else 4
    if len(xi) != want:
        raise ValueError(f'a {nodes}-node tetrahedron has {want} integration points, got {len(xi)}')
    return xi, np.full(len(xi), 1 / 6 / len(xi))


def gauss_rule(n):
    """Tensor-product Gauss-Legendre rule with n points per direction: points (n^3, 3) and
    weights (n^3,). Exact for polynomials of degree 2n-1 in each natural coordinate."""
    g, w = np.polynomial.legendre.leggauss(n)
    pts = np.array([[a, b, c] for a in g for b in g for c in g])
    wts = np.array([wa * wb * wc for wa in w for wb in w for wc in w])
    return pts, wts


def geometry(Xe, xi):
    """Physical points x (E, Q, 3), Jacobian determinants (E, Q) and shape function gradients
    dN_a/dx_i (E, Q, n, 3) for element node coordinates Xe (E, n, 3), n = 8 or 20, at natural points
    xi (Q, 3).
    Raises ValueError when a Jacobian determinant is not positive (inverted or degenerate element)."""
    n = Xe.shape[1]
    N, dN = shape(xi, n), dshape(xi, n)
    x = np.einsum('qa,eai->eqi', N, Xe)
    J = np.einsum('eai,qaj->eqij', Xe, dN)          # dx_i/dxi_j
    detJ = np.linalg.det(J)
    if not np.all(detJ > 0):
        bad = sorted(set(np.where(~(detJ > 0))[0].tolist()))
        raise ValueError(f'non-positive Jacobian determinant in element rows {bad[:10]}')
    invJ = np.linalg.inv(J)                          # dxi_j/dx_i at [j, i]
    dNdx = np.einsum('qaj,eqji->eqai', dN, invJ)
    return x, detJ, dNdx


def check_jacobians(coords, conn):
    """Raise ValueError when the Jacobian determinant at any point of the solver's rule of any
    element of the mesh (coords (N, 3) in m, conn (E, 8), (E, 20), (E, 4) or (E, 10)) is not
    positive."""
    geometry(coords[conn], solver_rule(conn.shape[1])[0])


def integrate(coords, conn, values, xi=None, w=None):
    """Volume integral over the mesh of `values` given at points xi of every element, shape
    (E, Q, ...). Default points: the 2x2x2 rule in default order."""
    if xi is None:
        xi, w = gauss_points()
    _, detJ, _ = geometry(coords[conn], xi)
    return np.einsum('eq,eq...->...', detJ * w, values)


def volume(coords, conn):
    """Mesh volume in m^3: 2x2x2 rule for HEX8, 3x3x3 for HEX20, the centroid for TET4 and a
    27-point rule, exact for the cubic Jacobian determinant, for TET10."""
    xi, w = {8: gauss_points, 20: lambda: gauss_rule(3), 4: lambda: solver_rule(4),
             10: lambda: tet_rule(3)}[conn.shape[1]]()
    return float(integrate(coords, conn, np.ones((len(conn), len(w))), xi, w))


def extrapolation_matrix(gp_xi, nodes=8):
    """Matrix M (nodes, Q) with element nodal values = M @ Gauss point values for points gp_xi
    (Q, 3). Bricks (Q = 8): corner values come from the trilinear fit through the points; a
    mid-edge node of a 20-node element takes the mean of its two corners. Exact for any field
    trilinear in natural coordinates. Fields linear in x are such fields on HEX8 and on HEX20 with
    straight edges and centred mid-edge nodes, not on curved HEX20.
    TET4 (Q = 1): every node takes the value of the single point, so nodal averaging gives the
    plain mean of the element values around a node. TET10 (Q = 4): corner values come from the
    linear fit through the four points and a mid-edge node takes the mean of its two corners; exact
    for fields linear in natural coordinates."""
    _check_nodes(nodes)
    gp_xi = np.asarray(gp_xi, dtype=float)
    if nodes == 4:
        return np.ones((4, len(gp_xi))) / len(gp_xi)
    if nodes == 10:
        M = np.linalg.inv(shape(gp_xi, 4))
        a, b = np.array(TET10_EDGES).T
        return np.concatenate([M, 0.5 * (M[a] + M[b])])
    M = np.linalg.inv(shape(gp_xi))
    if nodes == 20:
        a, b = np.array(EDGES).T
        M = np.concatenate([M, 0.5 * (M[a] + M[b])])
    return M


def gp_to_element_nodes(gp_values, gp_xi, nodes=8):
    """Extrapolate (E, Q, ...) Gauss point values to the nodes of each element, (E, nodes, ...)."""
    return np.einsum('ag,eg...->ea...', extrapolation_matrix(gp_xi, nodes), gp_values)


def gp_to_nodes(gp_values, conn, n_nodes, gp_xi):
    """Extrapolate Gauss point values (E, Q, ...) to element nodes, then average at each node
    over the elements that share it. Returns (n_nodes, ...); unused nodes are NaN."""
    ev = gp_to_element_nodes(gp_values, gp_xi, conn.shape[1])
    total = np.zeros((n_nodes,) + ev.shape[2:])
    np.add.at(total, conn, ev)
    count = np.bincount(conn.ravel(), minlength=n_nodes).astype(float)
    count[count == 0] = np.nan
    return total / count.reshape((-1,) + (1,) * (ev.ndim - 2))


def natural_coords(Xe, x, iters=50, tol=1e-13, rtol_x=1e-10):
    """Natural coordinates of physical point x (3,) in one element Xe (8, 20, 4 or 10 nodes, 3) by
    Newton iteration from the element centre. Returns None when the Jacobian is singular or the
    mapped point misses x by more than rtol_x times the element size after the iterations."""
    x = np.asarray(x, dtype=float)
    n = len(Xe)
    xi = np.full(3, 0.25) if is_tet(n) else np.zeros(3)
    for _ in range(iters):
        r = shape(xi, n) @ Xe - x
        try:
            d = np.linalg.solve(Xe.T @ dshape(xi, n), r)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(d)):
            return None
        xi -= d
        if np.max(np.abs(d)) < tol:
            break
    size = float(np.ptp(Xe, axis=0).max())
    if np.linalg.norm(shape(xi, n) @ Xe - x) > rtol_x * size:
        return None
    return xi


def locate(coords, conn, x, tol=1e-8):
    """Elements containing physical point x, as a list of (element row, natural coords)."""
    x = np.asarray(x, dtype=float)
    Xe = coords[conn]
    pad = tol * float(np.ptp(coords, axis=0).max())
    lo, hi = Xe.min(axis=1) - pad, Xe.max(axis=1) + pad
    if conn.shape[1] in (20, 10):
        # A curved element can reach past the box of its nodes.
        bulge = 0.5 * np.ptp(Xe, axis=1)
        lo, hi = lo - bulge, hi + bulge
    hits = []
    for e in np.where(np.all((x >= lo) & (x <= hi), axis=1))[0]:
        xi = natural_coords(Xe[e], x)
        if xi is None:
            continue
        if is_tet(conn.shape[1]):
            inside = np.all(xi >= -tol) and xi.sum() <= 1.0 + tol
        else:
            inside = np.all(np.abs(xi) <= 1.0 + tol)
        if inside:
            hits.append((int(e), xi))
    return hits


def interpolate(coords, conn, nodal, x):
    """Value of a nodal field (N, ...) at physical point x by the element's shape functions."""
    hits = locate(coords, conn, x)
    if not hits:
        raise ValueError(f'point {list(x)} is outside the mesh')
    e, xi = hits[0]
    return np.tensordot(shape(xi, conn.shape[1]), np.asarray(nodal)[conn[e]], axes=1)


def strain(coords, conn, u, xi):
    """Small-strain tensor (E, Q, 3, 3) at natural points xi from nodal displacement u (N, 3)."""
    _, _, dNdx = geometry(coords[conn], xi)
    grad = np.einsum('eai,eqaj->eqij', u[conn], dNdx)    # du_i/dx_j
    return 0.5 * (grad + np.swapaxes(grad, -1, -2))


def lame_parameters(E, nu):
    """Lame lambda and shear modulus mu (Pa) from Young's modulus E (Pa) and Poisson's ratio."""
    return E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))


def hooke(eps, E, nu):
    """Isotropic linear elastic stress tensor (Pa) for strain tensors eps (..., 3, 3)."""
    lam, mu = lame_parameters(E, nu)
    tr = np.trace(eps, axis1=-2, axis2=-1)
    return lam * tr[..., None, None] * np.eye(3) + 2 * mu * eps


def energy_product(eps, E, nu):
    """eps : C : eps (Pa) for isotropic elasticity; twice the strain energy density."""
    lam, mu = lame_parameters(E, nu)
    tr = np.trace(eps, axis1=-2, axis2=-1)
    return lam * tr ** 2 + 2 * mu * np.einsum('...ij,...ij->...', eps, eps)


def strain_energy(coords, conn, u, E, nu):
    """Elastic strain energy (J) of nodal displacement u (N, 3) with the 2x2x2 rule, for HEX8 and
    HEX20."""
    xi, w = gauss_points()
    return 0.5 * float(integrate(coords, conn, energy_product(strain(coords, conn, u, xi), E, nu), xi, w))


def kinetic_energy_consistent(coords, conn, rho, v):
    """Kinetic energy (J) of nodal velocity v (N, 3) with the consistent mass of density rho (kg/m^3)."""
    xi, w = gauss_points()
    vg = np.einsum('qa,eai->eqi', shape(xi), v[conn])
    return 0.5 * rho * float(integrate(coords, conn, np.einsum('eqi,eqi->eq', vg, vg), xi, w))


def lumped_mass(coords, conn, rho):
    """Row-sum lumped nodal masses (kg), shape (N,)."""
    xi, w = gauss_points()
    _, detJ, _ = geometry(coords[conn], xi)
    me = rho * np.einsum('eq,qa->ea', detJ * w, shape(xi))
    m = np.zeros(len(coords))
    np.add.at(m, conn, me)
    return m


def voigt_to_tensor(v, components):
    """Symmetric tensors (..., 3, 3) from arrays (..., 6) whose last axis is ordered by
    `components`, names from 'xx', 'yy', 'zz', 'yz', 'xz', 'xy' (tensor shear values)."""
    v = np.asarray(v, dtype=float)
    if v.shape[-1] != 6 or sorted(_INDEX[c] for c in components) != sorted(
            _INDEX[c] for c in ('xx', 'yy', 'zz', 'yz', 'xz', 'xy')):
        raise ValueError('need six distinct symmetric components')
    t = np.zeros(v.shape[:-1] + (3, 3))
    for k, c in enumerate(components):
        i, j = _INDEX[c]
        t[..., i, j] = v[..., k]
        t[..., j, i] = v[..., k]
    return t


def tensor_to_voigt(t, components):
    """Inverse of voigt_to_tensor."""
    t = np.asarray(t, dtype=float)
    return np.stack([t[..., _INDEX[c][0], _INDEX[c][1]] for c in components], axis=-1)


def hoop(t, xy):
    """Hoop component e_theta . t . e_theta of tensors t (..., 3, 3) at points xy (..., >=2)
    about the z axis."""
    th = np.arctan2(xy[..., 1], xy[..., 0])
    e = np.stack([-np.sin(th), np.cos(th), np.zeros_like(th)], axis=-1)
    return np.einsum('...i,...ij,...j->...', e, t, e)
