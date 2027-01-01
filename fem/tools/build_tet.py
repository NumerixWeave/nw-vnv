"""Build the N01 and V01 decks and meshes with 4-node or 10-node tetrahedra (C3D4 or C3D10,
mesh.element_type tet4 or tet10).

Writes <out>/meshes/N01.inp, V01.inp and <out>/inputs/N01.yaml, V01.yaml in the layout of
tools/build_starters.py and tools/build_hex20.py. N01 uses the 8-node grid of the level; V01 uses
it with 2 s element layers through the depth at level s instead of one. Each brick of the grid is
split into six tetrahedra around its diagonal from the corner of lowest grid indices to the corner of
highest ones (Kuhn split). Every brick is split the same way, so each grid face is cut along the
diagonal through its own lowest and highest corners from both sides, and neighbouring tetrahedra
share whole faces. Corner nodes are numbered as in the 8-node mesh of the same grid (for N01 the
numbers of the brick mesh); the mid-edge nodes of C3D10,
on grid edges, face diagonals and brick diagonals, follow with higher numbers. They are placed by
the geometry mapping at the half parameter, so the edges along the ellipses and circles lie on
them. Node sets, boundary conditions and the material are those of the brick decks; a node set
holds every node, mid-edge nodes included, that meets its condition.

The pressure is integrated over the loaded triangle faces (straight 3-node faces of C3D4, curved
6-node faces of C3D10) with the face shape functions and a 7-point rule of degree 5 into one force
per node (N). The rule is exact for these integrands: the force density is the shape function
times the area vector, of degree 2 + 2 on a 6-node face. Nodes with equal force vectors share one
load entry, as in tools/build_hex20.py.

C3D10 node order: corners 1 to 4, then the mid-edge nodes of the edges 1-2, 2-3, 3-1, 1-4, 2-4,
3-4. Every element has a positive volume with corner 4 on the side of face 1-2-3 that its normal
(right-hand rule) points to. The deck has no mesh.integration; the solver uses its standard rules,
one point for tet4 and four for tet10. Output is npz (float64). SI units. Requires PyYAML and
numpy; no TiFEM installation.

Example: python tools/build_tet.py 2 --type tet10 --out work/L2_tet10
Use a new destination for each level and element type.
"""
import argparse
import itertools
import math
from pathlib import Path

import numpy as np
import yaml

from build_hex20 import ENTRY_LIMIT, LEVELS, PRESSURE, Model, _bc, _check_total, group_forces, make_deck, write_inp
from vvlib import common, io
from vvlib.fem import TET10_EDGES, TET_FACES, TRI_POINTS, TRI_WEIGHTS, tri_area_vectors, tri_shape

TYPES = {'tet4': 'C3D4', 'tet10': 'C3D10'}

# Corner offsets of the six tetrahedra of a unit brick. Each runs from (0, 0, 0) to (1, 1, 1) along
# the three axes in one order; tetrahedra of odd axis permutations have their middle corners
# swapped so all six have positive volume.
KUHN = []
for _perm in itertools.permutations(range(3)):
    _path = [np.zeros(3, dtype=int)]
    for _axis in _perm:
        _path.append(_path[-1] + np.eye(3, dtype=int)[_axis])
    if np.linalg.det(np.array(_path[1:]) - _path[0]) < 0:
        _path[1], _path[2] = _path[2], _path[1]
    KUHN.append(np.array(_path))
KUHN = np.array(KUHN)                                    # (6, 4, 3)


def quarter_ring(inner, outer, height):
    """Mapping of the unit cube to the quarter ring between two ellipses with semi-axes `inner` and
    `outer`: x radial, y angular from the x axis, z axial. Takes arrays."""
    def position(x, y, z):
        return np.stack([(inner[0] + x * (outer[0] - inner[0])) * np.cos(y * math.pi / 2),
                         (inner[1] + x * (outer[1] - inner[1])) * np.sin(y * math.pi / 2),
                         z * height], axis=-1)
    return position


def tet_grid(nx, ny, nz, position, tag, quadratic):
    """C3D4 (quadratic False) or C3D10 mesh of the nx x ny x nz brick grid split into six
    tetrahedra per brick. Nodes are addressed on the grid of half bricks: corners have even indices,
    mid-edge nodes one, two (face diagonals) or three (brick diagonals) odd indices. position(x, y, z)
    maps unit cube parameter arrays to coordinates (..., 3); tag(i, j, k, m, n, l) returns
    {set name: boolean array} for half-brick index arrays i, j, k and their largest values m, n, l.
    Returns the mesh and the half-brick indices of its nodes (N, 3)."""
    m, n, l = 2 * nx, 2 * ny, 2 * nz
    k, j, i = np.meshgrid(np.arange(l + 1), np.arange(n + 1), np.arange(m + 1), indexing='ij')
    grid = np.stack([i.ravel(), j.ravel(), k.ravel()], axis=1)        # i fastest, k slowest
    even = np.all(grid % 2 == 0, axis=1)
    points = np.concatenate([grid[even], grid[~even]]) if quadratic else grid[even]
    row = np.full((m + 1, n + 1, l + 1), -1, dtype=np.int64)
    row[points[:, 0], points[:, 1], points[:, 2]] = np.arange(len(points))
    nsets = {}
    for label, inside in tag(points[:, 0], points[:, 1], points[:, 2], m, n, l).items():
        rows = np.flatnonzero(np.broadcast_to(inside, len(points)))
        if len(rows):
            nsets[label] = rows
    ck, cj, ci = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing='ij')
    cells = 2 * np.stack([ci.ravel(), cj.ravel(), ck.ravel()], axis=1)    # brick order of the 8-node mesh
    corners = cells[:, None, None, :] + 2 * KUHN[None]                      # (B, 6, 4, 3)
    corners = corners.reshape(-1, 4, 3)
    nodes = corners
    if quadratic:
        a, b = np.array(TET10_EDGES).T
        nodes = np.concatenate([corners, (corners[:, a] + corners[:, b]) // 2], axis=1)
    conn = row[nodes[..., 0], nodes[..., 1], nodes[..., 2]]
    coords = position(points[:, 0] / m, points[:, 1] / n, points[:, 2] / l)
    mesh = io.Mesh(node_ids=np.arange(1, len(points) + 1), coords=coords, elem_ids=np.arange(1, len(conn) + 1),
                   conn=conn, nsets=nsets)
    return mesh, points


def face_forces(Xf, pressure, centres=None):
    """Consistent nodal forces (F, n, 3) of a pressure on triangle faces Xf (F, n, 3), n = 3 or 6
    nodes in the order of tri_shape, and the total area. With `centres` (F, 3), points inside the
    elements, the normals are checked to point outwards (ValueError)."""
    N = tri_shape(TRI_POINTS, Xf.shape[1])[0]
    normals = tri_area_vectors(Xf, TRI_POINTS)
    if centres is not None:
        x = np.einsum('qa,fai->fqi', N, Xf)
        if not np.all(np.sum((x - centres[:, None]) * normals, axis=-1) > 0):
            raise ValueError('a loaded face has a normal that does not point out of its element')
    forces = -pressure * np.einsum('q,qa,fqi->fai', TRI_WEIGHTS, N, normals)
    return forces, float(np.sum(TRI_WEIGHTS * np.linalg.norm(normals, axis=-1)))


def pressure_loads(mesh, points, loaded):
    """Nodal forces (N, 3) of PRESSURE on every element face whose corners all satisfy
    loaded(half-brick indices (..., 3)) -> bool, the rows of the loaded nodes and the loaded area.
    Components at rounding level are set to zero."""
    nodes = mesh.conn.shape[1]
    local = np.array(TET_FACES)[:, :3 if nodes == 4 else 6]
    faces = mesh.conn[:, local]                                       # (E, 4, n)
    on = np.all(loaded(points[faces[..., :3]]), axis=-1)
    elements, which = np.nonzero(on)
    faces = faces[elements, which]
    centres = mesh.coords[mesh.conn[elements, :4]].mean(axis=1)
    fe, area = face_forces(mesh.coords[faces], PRESSURE, centres)
    F = np.zeros_like(mesh.coords)
    np.add.at(F, faces, fe)
    F[np.abs(F) <= 1e-13 * np.abs(F).max()] = 0.0
    return F, np.unique(faces), area


def check_volumes(mesh):
    """Raise ValueError when a tetrahedron spanned by its four corners has no positive volume."""
    X = mesh.coords[mesh.conn[:, :4]]
    v = np.linalg.det(X[:, 1:] - X[:, :1]) / 6
    if not np.all(v > 0):
        raise ValueError(f'element rows {np.flatnonzero(~(v > 0))[:10].tolist()} have no positive volume')


def _n01(s, quadratic):
    nx, ny, nz = 4 * s, 12 * s, 2 * s
    inner, outer, height = (2, 1), (3.25, 2.75), 0.6
    mesh, points = tet_grid(nx, ny, nz, quarter_ring(inner, outer, height),
                            lambda i, j, k, m, n, l: dict(plane_x=j == n, plane_y=j == 0, outer=i == m,
                                                          rim=(i == m) & (2 * k == l),
                                                          probe_d=(i == 0) & (j == 0) & (k == l)), quadratic)
    F, loaded, area = pressure_loads(mesh, points, lambda q: q[..., 2] == 2 * nz)
    total, expected = F.sum(axis=0), [0.0, 0.0, -PRESSURE * area]
    _check_total('N01', total, expected)
    exact = math.pi / 4 * (outer[0] * outer[1] - inner[0] * inner[1])
    rel = (area - exact) / exact
    # Chords lose a fraction 2 d^2 / 3 of the area, quadratic arcs d^4 / 30, d being half the element
    # angle.
    d = math.pi / (4 * ny)
    if not abs(rel) <= (d ** 4 / 20 if quadratic else d ** 2):
        raise ValueError(f'N01: top face area {area!r} m^2 differs from {exact!r} m^2 by {rel:.3g}')
    report = [f'top face area {area:.12g} m^2, quarter ring {exact:.12g} m^2, relative difference {rel:.3g}',
              f'load resultant {total.tolist()} N, equal to -p times the face area']
    bcs = [_bc('plane_x', 'x'), _bc('plane_y', 'y'), _bc('outer', 'xy'), _bc('rim', 'z')]
    return mesh, F, loaded, area, expected, bcs, report


def _v01(s, quadratic):
    # The brick decks keep one layer through the depth at every level. Tetrahedra get 2 s layers so
    # their shape stays the same under refinement: with one layer they grow thinner in-plane while
    # their height stays fixed, the split is not symmetric through the depth, and the solution picks
    # up a through-depth error of the order of the energy error, which lowers the L2 order to that
    # of the energy norm (see DEV-018).
    nx, ny, nz = 4 * s, 16 * s, 2 * s
    a, b, height = 0.01, 0.02, 0.01
    mesh, points = tet_grid(nx, ny, nz, quarter_ring((a, a), (b, b), height),
                            lambda i, j, k, m, n, l: dict(plane_x=j == n, plane_y=j == 0, axial=True, bore=i == 0),
                            quadratic)
    F, loaded, area = pressure_loads(mesh, points, lambda q: q[..., 0] == 0)
    # The integral of the normal over the bore depends on its end lines only, so the faces give the
    # exact resultant whatever their curvature.
    total, expected = F.sum(axis=0), [PRESSURE * a * height, PRESSURE * a * height, 0.0]
    diff = _check_total('V01', total, expected)
    report = [f'bore area {area:.12g} m^2, quarter cylinder {math.pi / 2 * a * height:.12g} m^2',
              f'load resultant {total.tolist()} N, relative difference from (p a h, p a h, 0) {diff:.3g}']
    bcs = [_bc('plane_x', 'x'), _bc('plane_y', 'y'), _bc('axial', 'z')]
    return mesh, F, loaded, area, expected, bcs, report


CASES = {'N01': _n01, 'V01': _v01}


def build(name, level, element, tangent='stored'):
    """Model of case `name` (N01 or V01) at one of the refinement levels `LEVELS` with element type
    `element` (tet4 or tet10). `tangent='quadrature'` makes the deck apply the stiffness at the
    integration points instead of storing one matrix per element (experimental in TiFEM). Element volumes and the resultant of the deck loads are checked
    (ValueError). Nothing is written."""
    if level not in LEVELS:
        raise ValueError(f'level {level} is not one of {LEVELS}')
    if element not in TYPES:
        raise ValueError(f'element type {element!r} is not one of {", ".join(TYPES)}')
    mesh, F, loaded, area, expected, bcs, report = CASES[name](level, element == 'tet10')
    check_volumes(mesh)
    loads = []
    for k, (vector, rows) in enumerate(group_forces(F, loaded)):
        region = f'load_group{k}'
        mesh.nsets[region] = rows
        loads.append(dict(type='traction', region=region, value=vector.tolist()))
    deck = make_deck(name, bcs, loads)
    deck['mesh']['element_type'] = element
    if tangent != 'stored':
        deck['allow_experimental'] = True
        deck['physics']['mechanics']['element_tangent'] = tangent
    _check_total(f'{name} deck loads', common.nodal_loads(deck, mesh).sum(axis=0), expected)
    head = [f'{len(mesh.coords)} nodes, {len(mesh.conn)} {TYPES[element]} elements, {len(loads)} load entries for '
            f'{len(loaded)} loaded nodes']
    if len(loads) >= ENTRY_LIMIT:
        report = report + [f'note: {len(loads)} load entries; solver builds that fail at {ENTRY_LIMIT} or more '
                           f'entries do not run this deck']
    return Model(name, mesh, F, deck, area, head + report)


def write(model, out):
    """Write <out>/meshes/<case>.inp and <out>/inputs/<case>.yaml; returns the two paths."""
    out = Path(out)
    for sub in ('inputs', 'meshes'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    mesh_file, deck_file = out / 'meshes' / f'{model.name}.inp', out / 'inputs' / f'{model.name}.yaml'
    element = model.deck['mesh']['element_type']
    write_inp(mesh_file, model.name, model.mesh, TYPES[element])
    deck_file.write_text(f'# Proposed TiFEM pilot with {model.mesh.conn.shape[1]}-node tetrahedra. Read the matching '
                         'cases/ file before use. SI units.\n' + yaml.safe_dump(model.deck, sort_keys=False))
    return mesh_file, deck_file


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('level', type=int, choices=LEVELS)
    P.add_argument('--type', dest='element', choices=list(TYPES), required=True)
    P.add_argument('--tangent', choices=['stored', 'quadrature'], default='stored',
                   help='quadrature: no stored element matrices; needed for tet4 at level 32, where the stored '
                        'matrices exceed the 32-bit index range of the engine')
    P.add_argument('--out', type=Path, required=True)
    P.add_argument('--case', choices=list(CASES), action='append', help='build this case only (repeatable)')
    a = P.parse_args(argv)
    for name in a.case or CASES:
        model = build(name, a.level, a.element, a.tangent)
        write(model, a.out)
        for line in model.report:
            print(name, line)


if __name__ == '__main__':
    main()
