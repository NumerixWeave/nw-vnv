"""Build the N01 and V01 decks and meshes with 20-node bricks (C3D20, mesh.element_type hex20).

Writes <out>/meshes/N01.inp, V01.inp and <out>/inputs/N01.yaml, V01.yaml in the layout of
tools/build_starters.py, with the same element counts per level, node sets and boundary
conditions. Corner nodes keep the numbers of the 8-node mesh; mid-edge nodes follow with higher
numbers. They are placed by the geometry mapping at the half parameter, so they lie on the true
ellipses and circles. A node set holds every node, mid-edge nodes included, that meets its
condition.

The pressure is integrated over the curved 8-node faces with the serendipity face functions and
3x3 Gauss points into one force per node (N). Nodes with equal force vectors share one load entry,
which holds the mean of their vectors, and one node set load_group<k>.

The deck has no mesh.integration; the solver then integrates hex20 with the 2x2x2 rule. Output is
npz (float64). SI units. Requires PyYAML and numpy; no TiFEM installation.

Example: python tools/build_hex20.py 2 --out work/L2_hex20
Use a new destination for each level.
"""
import argparse
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from vvlib import common, fem, io

LEVELS = (1, 2, 4, 8, 16, 32)
PRESSURE = 1e6
# The solver fails at setup with this many load entries or more (see tools/group_loads.py).
ENTRY_LIMIT = 256

# Face of fem.HEX20_FACES that carries the pressure: zeta = +1 for N01, xi = -1 for V01.
TOP_FACE, BORE_FACE = 1, 5


@dataclass
class Model:
    """One case: mesh (load sets included), nodal forces (N, 3) in N, deck, loaded area in m^2 and
    the report lines printed by the command."""
    name: str
    mesh: io.Mesh
    forces: np.ndarray
    deck: dict
    area: float
    report: list


def quarter_ring(inner, outer, height):
    """Mapping of the unit cube to the quarter ring between two ellipses with semi-axes `inner` and
    `outer`: x radial, y angular from the x axis, z axial."""
    def position(x, y, z):
        return ((inner[0] + x * (outer[0] - inner[0])) * math.cos(y * math.pi / 2),
                (inner[1] + x * (outer[1] - inner[1])) * math.sin(y * math.pi / 2), z * height)
    return position


def brick_grid(nx, ny, nz, position, tag):
    """C3D20 mesh of nx x ny x nz elements. Nodes are addressed on the grid of half elements:
    corners have even indices, mid-edge nodes one odd index. position(x, y, z) maps unit cube
    parameters to coordinates; tag(i, j, k, m, n, l) returns {set name: bool} for the half-element
    indices i, j, k of a node and their largest values m, n, l."""
    m, n, l = 2 * nx, 2 * ny, 2 * nz
    grid = [(i, j, k) for k in range(l + 1) for j in range(n + 1) for i in range(m + 1)]
    points = [[q for q in grid if sum(v % 2 for v in q) == odd] for odd in (0, 1)]
    points = points[0] + points[1]
    row = {q: r for r, q in enumerate(points)}
    nsets = defaultdict(list)
    for r, q in enumerate(points):
        for label, inside in tag(*q, m, n, l).items():
            if inside:
                nsets[label].append(r)
    local = [tuple(int(v) for v in p) for p in fem.HEX20_NODES + 1]
    conn = [[row[2 * i + a, 2 * j + b, 2 * k + c] for a, b, c in local]
            for k in range(nz) for j in range(ny) for i in range(nx)]
    return io.Mesh(node_ids=np.arange(1, len(points) + 1),
                   coords=np.array([position(i / m, j / n, k / l) for i, j, k in points]),
                   elem_ids=np.arange(1, len(conn) + 1), conn=np.array(conn, dtype=np.int64),
                   nsets={k: np.array(v, dtype=np.int64) for k, v in nsets.items()})


def face_forces(Xf, pressure, centres=None):
    """Consistent nodal forces (F, 8, 3) of a pressure on 8-node faces Xf (F, 8, 3), and the total
    area. With `centres` (F, 3), points inside the elements, the normals are checked to point
    outwards (ValueError)."""
    ab, w = fem.face_rule(3)
    N, normals = fem.face_shape(ab), fem.face_area_vectors(Xf, ab)
    if centres is not None:
        x = np.einsum('qa,fai->fqi', N, Xf)
        if not np.all(np.sum((x - centres[:, None]) * normals, axis=-1) > 0):
            raise ValueError('a loaded face has a normal that does not point out of its element')
    forces = -pressure * np.einsum('q,qa,fqi->fai', w, N, normals)
    return forces, float(np.sum(w * np.linalg.norm(normals, axis=-1)))


def pressure_loads(mesh, elements, face, pressure):
    """Nodal forces (N, 3) of a pressure on local face `face` of the element rows `elements`, the
    rows of the loaded nodes and the loaded area. Components at rounding level are set to zero."""
    faces = mesh.conn[elements][:, np.array(fem.HEX20_FACES[face])]
    centres = mesh.coords[mesh.corners[elements]].mean(axis=1)
    fe, area = face_forces(mesh.coords[faces], pressure, centres)
    F = np.zeros_like(mesh.coords)
    np.add.at(F, faces, fe)
    F[np.abs(F) <= 1e-13 * np.abs(F).max()] = 0.0
    return F, np.unique(faces), area


def group_forces(F, rows, rtol=1e-12):
    """Group the nodes `rows` by force vector: list of (vector, node rows). A node joins a group when
    its vector agrees with that of the first member within rtol times the largest component. The
    vector of a group is the mean over its members, which keeps the resultant."""
    values = F[rows]
    tol = rtol * np.abs(values).max()
    found, members = np.empty_like(values), []
    for r, v in zip(rows, values):
        hit = np.flatnonzero(np.all(np.abs(found[:len(members)] - v) <= tol, axis=1))
        if len(hit):
            members[hit[0]].append(int(r))
        else:
            found[len(members)] = v
            members.append([int(r)])
    return [(F[m].mean(axis=0), np.array(m, dtype=np.int64)) for m in members]


def _bc(region, components):
    return dict(field='displacement', region=region, value=0.0, components=list(components))


def make_deck(name, dirichlet, loads):
    """Linear elastic quasi-static deck with the settings of the 8-node deck of the case."""
    return dict(
        name=name,
        mesh=dict(file=f'meshes/{name}.inp', element_type='hex20', dim=3, scale_factor=1.0),
        physics=dict(mechanics=dict(enabled=True, formulation='small_strain', analysis_type='quasi_static')),
        materials=[dict(id=0, regions=[0], type='Elastic', Elastic=dict(E=210e9, nu=0.3, rho=7800.0))],
        boundary_conditions=dict(dirichlet=dirichlet, loads=loads),
        solver=dict(time=dict(total=1.0, n_steps=1, dt=1.0),
                    mechanical=dict(type='newton_krylov', linear_solver='cg', preconditioner='diagonal', rtol=1e-9,
                                    nk_krylov_maxiter=5000, maxiter=100)),
        output=dict(directory=f'results/{name}', format='npz', frequency=1,
                    fields=['displacement', 'stress', 'strain']),
        optimization=dict(ti_type='f64'))


def _check_total(name, total, expected):
    """Relative difference of a force resultant from the expected one; ValueError above 1e-11."""
    diff = float(np.linalg.norm(total - expected) / np.linalg.norm(expected))
    if not diff <= 1e-11:
        raise ValueError(f'{name}: load resultant {total.tolist()} N, expected {np.asarray(expected).tolist()} N')
    return diff


def _n01(s):
    nx, ny, nz = 4 * s, 12 * s, 2 * s
    inner, outer, height = (2, 1), (3.25, 2.75), 0.6
    mesh = brick_grid(nx, ny, nz, quarter_ring(inner, outer, height),
                      lambda i, j, k, m, n, l: dict(plane_x=j == n, plane_y=j == 0, outer=i == m,
                                                    rim=i == m and 2 * k == l, probe_d=i == j == 0 and k == l))
    top = np.arange((nz - 1) * nx * ny, nz * nx * ny)
    F, loaded, area = pressure_loads(mesh, top, TOP_FACE, PRESSURE)
    total, expected = F.sum(axis=0), [0.0, 0.0, -PRESSURE * area]
    _check_total('N01', total, expected)
    exact = math.pi / 4 * (outer[0] * outer[1] - inner[0] * inner[1])
    rel = (area - exact) / exact
    # The quadratic arcs lose a fraction d^4 / 30 of the area, d being half the element angle.
    d = math.pi / (4 * ny)
    if not abs(rel) <= d ** 4 / 20:
        raise ValueError(f'N01: top face area {area!r} m^2 differs from {exact!r} m^2 by {rel:.3g}')
    report = [f'top face area {area:.12g} m^2 (3x3 quadrature), quarter ring {exact:.12g} m^2, '
              f'relative difference {rel:.3g}',
              f'load resultant {total.tolist()} N, equal to -p times the quadrature area']
    bcs = [_bc('plane_x', 'x'), _bc('plane_y', 'y'), _bc('outer', 'xy'), _bc('rim', 'z')]
    return mesh, F, loaded, area, expected, bcs, report


def _v01(s):
    nx, ny, nz = 4 * s, 16 * s, 1
    a, b, height = 0.01, 0.02, 0.01
    mesh = brick_grid(nx, ny, nz, quarter_ring((a, a), (b, b), height),
                      lambda i, j, k, m, n, l: dict(plane_x=j == n, plane_y=j == 0, axial=True, bore=i == 0))
    F, loaded, area = pressure_loads(mesh, np.arange(0, nx * ny * nz, nx), BORE_FACE, PRESSURE)
    # The integral of the normal over the bore depends on its end lines only, so the faces give the
    # exact resultant whatever their curvature.
    total, expected = F.sum(axis=0), [PRESSURE * a * height, PRESSURE * a * height, 0.0]
    diff = _check_total('V01', total, expected)
    report = [f'bore area {area:.12g} m^2, quarter cylinder {math.pi / 2 * a * height:.12g} m^2',
              f'load resultant {total.tolist()} N, relative difference from (p a h, p a h, 0) {diff:.3g}']
    bcs = [_bc('plane_x', 'x'), _bc('plane_y', 'y'), _bc('axial', 'z')]
    return mesh, F, loaded, area, expected, bcs, report


CASES = {'N01': _n01, 'V01': _v01}


def build(name, level):
    """Model of case `name` (N01 or V01) at one of the refinement levels `LEVELS`. The resultant of the deck
    loads is checked (ValueError). Nothing is written."""
    if level not in LEVELS:
        raise ValueError(f'level {level} is not one of {LEVELS}')
    mesh, F, loaded, area, expected, bcs, report = CASES[name](level)
    loads = []
    for k, (vector, rows) in enumerate(group_forces(F, loaded)):
        region = f'load_group{k}'
        mesh.nsets[region] = rows
        loads.append(dict(type='traction', region=region, value=vector.tolist()))
    deck = make_deck(name, bcs, loads)
    _check_total(f'{name} deck loads', common.nodal_loads(deck, mesh).sum(axis=0), expected)
    head = [f'{len(mesh.coords)} nodes, {len(mesh.conn)} C3D20 elements, {len(loads)} load entries for '
            f'{len(loaded)} loaded nodes']
    if len(loads) >= ENTRY_LIMIT:
        report = report + [f'note: {len(loads)} load entries; solver builds that fail at {ENTRY_LIMIT} or more '
                           f'entries do not run this deck']
    return Model(name, mesh, F, deck, area, head + report)


def _lines(labels, width):
    return [', '.join(str(int(v)) for v in labels[i:i + width]) for i in range(0, len(labels), width)]


def write_inp(path, name, mesh, etype='C3D20'):
    """Write the mesh with element set bulk of type `etype` and its node sets. An element record
    holds at most 16 numbers per line, so a C3D20 record takes two lines."""
    with open(path, 'w') as w:
        w.write(f'*Heading\n{name}\n*Node\n')
        for u, x in zip(mesh.node_ids, mesh.coords):
            w.write(f'{int(u)}, ' + ', '.join(f'{v:.16g}' for v in x) + '\n')
        w.write(f'*Element, type={etype}, elset=bulk\n')
        for e, c in zip(mesh.elem_ids, mesh.conn):
            w.write(',\n'.join(_lines([e, *mesh.node_ids[c]], 16)) + '\n')
        for label, rows in mesh.nsets.items():
            w.write(f'*Nset, nset={label}\n' + '\n'.join(_lines(mesh.node_ids[rows], 12)) + '\n')


def write(model, out):
    """Write <out>/meshes/<case>.inp and <out>/inputs/<case>.yaml; returns the two paths."""
    out = Path(out)
    for sub in ('inputs', 'meshes'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    mesh_file, deck_file = out / 'meshes' / f'{model.name}.inp', out / 'inputs' / f'{model.name}.yaml'
    write_inp(mesh_file, model.name, model.mesh)
    deck_file.write_text('# Proposed TiFEM pilot with 20-node bricks. Read the matching cases/ file before use. '
                         'SI units.\n' + yaml.safe_dump(model.deck, sort_keys=False))
    return mesh_file, deck_file


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('level', type=int, choices=LEVELS)
    P.add_argument('--out', type=Path, required=True)
    P.add_argument('--case', choices=list(CASES), action='append', help='build this case only (repeatable)')
    a = P.parse_args(argv)
    for name in a.case or CASES:
        model = build(name, a.level)
        write(model, a.out)
        for line in model.report:
            print(name, line)


if __name__ == '__main__':
    main()
