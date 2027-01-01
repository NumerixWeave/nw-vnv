"""The N01 and V01 meshes and decks with tetrahedra of tools/build_tet.py. No solver is involved."""
import copy
import functools
import importlib.util
import itertools
import json
import math
import subprocess
import sys
from collections import defaultdict

import numpy as np
import pytest

import build_hex20
import build_tet
import evaluate
import orders_v01
import yaml
from synth import FEM, case, find, lame_stress_tensor, mesh
from test_hex20 import EXACT_VOLUME, RING_AREA, arc_factor, set_conditions
from vvlib import common, conventions, fem, io, n01, report, v01

RNG = np.random.default_rng(10)
P01 = case('N01')['parameters']
ELEMENTS = ('tet4', 'tet10')


def grid(name, level):
    """Bricks along the radius, the angle and the axis."""
    return (4 * level, 12 * level, 2 * level) if name == 'N01' else (4 * level, 16 * level, 2 * level)

# C3D10 node order and shape function derivatives as the solver defines them on the reference
# tetrahedron (0,0,0), (1,0,0), (0,1,0), (0,0,1), written out here on purpose: the tests must not
# take them from the code they check.
SOLVER_TET10_EDGES = ((1, 2), (2, 3), (3, 1), (1, 4), (2, 4), (3, 4))


def solver_tet10_dshape(p):
    """dN_a/dxi_j (Q, 10, 3) of the solver's 10-node tetrahedron at reference points p (Q, 3)."""
    x, y, z = p.T
    c1, c2 = 4 * (x + y + z) - 3, 4 * (1 - x - y - z)
    o = np.zeros_like(x)
    rows = [[c1, c1, c1], [4 * x - 1, o, o], [o, 4 * y - 1, o], [o, o, 4 * z - 1],
            [c2 - 4 * x, -4 * x, -4 * x], [4 * y, 4 * x, o], [-4 * y, c2 - 4 * y, -4 * y],
            [-4 * z, -4 * z, c2 - 4 * z], [4 * z, o, 4 * x], [o, 4 * z, 4 * y]]
    return np.moveaxis(np.array(rows), -1, 0)


def tet_rule(n):
    """Collapsed Gauss rule on the reference tetrahedron with n points per direction: points (n^3, 3)
    and weights. Exact for polynomials of degree up to 2n - 3; the Jacobian determinant of a
    10-node tetrahedron has degree 3."""
    g, w = np.polynomial.legendre.leggauss(n)
    g, w = (g + 1) / 2, w / 2
    pts, wts = [], []
    for (u, wu), (v, wv), (t, wt) in itertools.product(zip(g, w), repeat=3):
        pts.append([u, v * (1 - u), t * (1 - u) * (1 - v)])
        wts.append(wu * wv * wt * (1 - u) ** 2 * (1 - v))
    return np.array(pts), np.array(wts)


def jacobians(m, p):
    """Jacobian determinants (E, Q) of every element of a mesh at reference points p (Q, 3)."""
    if m.conn.shape[1] == 4:
        X = m.coords[m.conn]
        return np.repeat(np.linalg.det(np.swapaxes(X[:, 1:] - X[:, :1], 1, 2))[:, None], len(p), axis=1)
    return np.linalg.det(np.einsum('eai,qaj->eqij', m.coords[m.conn], solver_tet10_dshape(p)))


@functools.lru_cache(maxsize=None)
def model(name, element, level=1):
    return build_tet.build(name, level, element)


def hex_model(name, level):
    return build_hex20.build(name, level)


# Split and rules ----------------------------------------------------------------------------------

def test_split_of_a_brick():
    cube = build_tet.KUHN
    vols = np.linalg.det(np.swapaxes(cube[:, 1:] - cube[:, :1], 1, 2)) / 6
    assert np.allclose(vols, 1 / 6) and len({frozenset(map(tuple, t)) for t in cube}) == 6
    # Every tetrahedron holds the brick diagonal, and every face diagonal it uses runs from the lowest
    # to the highest corner of that face, so the neighbouring brick cuts the shared face the same way.
    for t in cube:
        corners = {tuple(c) for c in t}
        assert {(0, 0, 0), (1, 1, 1)} <= corners
        for a, b in itertools.combinations(t, 2):
            d = a != b
            if d.sum() == 2:
                assert len(set(a[d])) == 1 and len(set(b[d])) == 1


def test_triangle_rule_is_of_degree_five():
    for p in range(6):
        for q in range(6 - p):
            exact = math.factorial(p) * math.factorial(q) / math.factorial(p + q + 2)
            got = np.sum(build_tet.TRI_WEIGHTS * build_tet.TRI_POINTS[:, 0] ** p * build_tet.TRI_POINTS[:, 1] ** q)
            assert math.isclose(got, exact, rel_tol=1e-13), (p, q)


@pytest.mark.parametrize('nodes', [3, 6])
def test_triangle_functions(nodes):
    ref = np.array([[0, 0], [1, 0], [0, 1], [.5, 0], [.5, .5], [0, .5]])[:nodes]
    N, _ = build_tet.tri_shape(ref, nodes)
    assert np.allclose(N, np.eye(nodes), atol=1e-15)
    ab = RNG.uniform(0, .5, size=(20, 2))
    N, dN = build_tet.tri_shape(ab, nodes)
    assert np.allclose(N.sum(axis=1), 1) and np.allclose(N @ ref, ab)
    h = 1e-6
    for j in range(2):
        e = np.eye(2)[j] * h
        fd = (build_tet.tri_shape(ab + e, nodes)[0] - build_tet.tri_shape(ab - e, nodes)[0]) / (2 * h)
        assert np.allclose(dN[..., j], fd, atol=1e-8)


def test_tet_faces_match_the_solver_order():
    # Corners of each face in outward order, mid-edge nodes of its edges in the same cyclic order.
    ref = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    mids = {frozenset((a - 1, b - 1)): 3 + k for k, (a, b) in enumerate(SOLVER_TET10_EDGES, start=1)}
    assert [tuple(sorted(e)) for e in build_tet.TET10_EDGES] == [tuple(sorted((a - 1, b - 1)))
                                                                 for a, b in SOLVER_TET10_EDGES]
    for face in build_tet.TET_FACES:
        c = face[:3]
        assert list(face[3:]) == [mids[frozenset((c[k], c[(k + 1) % 3]))] for k in range(3)]
        n = np.cross(ref[c[1]] - ref[c[0]], ref[c[2]] - ref[c[0]])
        assert np.dot(n, ref[c[0]] - ref.mean(axis=0)) > 0


@pytest.mark.parametrize('nodes', [3, 6])
def test_pressure_on_a_flat_triangle(nodes):
    Xf = np.array([[0, 0, 0], [2, 0, 0], [0, 3, 0], [1, 0, 0], [1, 1.5, 0], [0, 1.5, 0]], dtype=float)[None, :nodes]
    f, area = build_tet.face_forces(Xf, 12.0, np.array([[0.5, 0.5, -1.0]]))
    assert np.isclose(area, 3.0, rtol=1e-14) and np.allclose(f[0, :, :2], 0)
    # Uniform pressure: a third of the force at each corner of a 3-node face; nothing at the corners
    # and a third at each mid-edge node of a 6-node face.
    share = [1 / 3] * 3 if nodes == 3 else [0] * 3 + [1 / 3] * 3
    assert np.allclose(f[0, :, 2], -12.0 * 3.0 * np.array(share), rtol=1e-13, atol=1e-13)
    with pytest.raises(ValueError, match='out of its element'):
        build_tet.face_forces(Xf, 12.0, np.array([[0.5, 0.5, 1.0]]))


# Meshes -------------------------------------------------------------------------------------------

@pytest.mark.parametrize('level', [1, 2])
@pytest.mark.parametrize('element', ELEMENTS)
@pytest.mark.parametrize('name', ['N01', 'V01'])
def test_conforming(name, element, level):
    m = model(name, element, level)
    conn = m.mesh.conn
    nx, ny, nz = grid(name, level)
    assert len(conn) == 6 * nx * ny * nz
    faces = defaultdict(list)
    for e, t in enumerate(conn):
        for f in build_tet.TET_FACES:
            mids = frozenset(t[list(f[3:])]) if element == 'tet10' else None
            faces[frozenset(t[list(f[:3])])].append((e, tuple(t[list(f[:3])]), mids))
    counts = np.array([len(v) for v in faces.values()])
    assert set(counts.tolist()) == {1, 2}
    # The faces seen once tile the six sides of the grid: two triangles per brick face.
    assert np.sum(counts == 1) == 4 * (nx * ny + ny * nz + nz * nx)
    X = m.mesh.coords
    scale = np.ptp(X, axis=0).max()
    for v in faces.values():
        if len(v) == 1:
            continue
        (e1, c1, m1), (e2, c2, m2) = v
        assert m1 == m2                                   # same mid-edge nodes from both sides
        # Opposite orientation: the fourth corners lie on opposite sides of the shared face.
        n = np.cross(X[c1[1]] - X[c1[0]], X[c1[2]] - X[c1[0]])
        o1 = (set(conn[e1, :4]) - set(c1)).pop()
        o2 = (set(conn[e2, :4]) - set(c2)).pop()
        assert np.dot(n, X[o1] - X[c1[0]]) < -1e-12 * scale ** 3 and np.dot(n, X[o2] - X[c1[0]]) > 1e-12 * scale ** 3
    if element == 'tet10':
        mid = {}
        for t in conn:
            for k, (a, b) in enumerate(build_tet.TET10_EDGES):
                assert mid.setdefault(frozenset((t[a], t[b])), t[4 + k]) == t[4 + k]
        assert len(mid) + len(np.unique(conn[:, :4])) == len(X) == len(np.unique(conn))


@pytest.mark.parametrize('level', [1, 2])
@pytest.mark.parametrize('element', ELEMENTS)
@pytest.mark.parametrize('name', ['N01', 'V01'])
def test_positive_jacobians(name, element, level):
    m = model(name, element, level).mesh
    p, _ = tet_rule(3)
    ref = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    pts = np.concatenate([p, ref, (ref[:, None] + ref[None]).reshape(-1, 3) / 2])
    J = jacobians(m, pts)
    assert J.min() > 0
    if element == 'tet10':
        # Curved, yet within each element the Jacobian varies by less than a factor of 1.6.
        assert np.min(J.min(axis=1) / J.max(axis=1)) > 0.6


@pytest.mark.parametrize('name', ['N01', 'V01'])
def test_volume(name):
    for level in (1, 2):
        # Tet4 fills the chordal 8-node mesh, Tet10 the region bounded by the quadratic arcs of the
        # 20-node mesh; the cross-section does not change along z in either case.
        h20 = hex_model(name, level).mesh
        p, w = tet_rule(3)
        want = {'tet4': fem.volume(h20.coords, h20.corners), 'tet10': EXACT_VOLUME[name] * arc_factor(name, level)}
        assert np.isclose(fem.volume(h20.coords, h20.conn), want['tet10'], rtol=1e-12)
        for element in ELEMENTS:
            m = model(name, element, level).mesh
            assert np.isclose(np.sum(jacobians(m, p) * w), want[element], rtol=1e-12), (element, level)


@pytest.mark.parametrize('element', ELEMENTS)
def test_v01_layers(element):
    # V01 tetrahedra have 2 s layers through the depth; the bottom face carries the nodes of the
    # one-layer brick mesh in the same order.
    h8 = mesh('V01')
    for level in (1, 2):
        t = model('V01', element, level).mesh
        z = np.unique(np.round(t.coords[np.unique(t.corners), 2], 12))
        assert np.allclose(z, np.linspace(0, 0.01, 2 * level + 1), rtol=0, atol=1e-15)
    t = model('V01', element).mesh
    base = (4 + 1) * (16 + 1)
    assert np.allclose(t.coords[:base], h8.coords[:base], rtol=0, atol=1e-14)


@pytest.mark.parametrize('element', ELEMENTS)
@pytest.mark.parametrize('name', ['N01'])
def test_corners_are_the_hex8_mesh(name, element):
    h8, t = mesh(name), model(name, element).mesh
    n = len(h8.coords)
    assert np.allclose(t.coords[:n], h8.coords, rtol=0, atol=1e-14)
    assert np.array_equal(t.node_ids, np.arange(1, len(t.coords) + 1)) and np.array_equal(t.corners, t.conn[:, :4])
    assert len(t.coords) == n if element == 'tet4' else t.conn[:, 4:].min() == n
    # The tetrahedra of brick b are elements 6 b to 6 b + 5 and use its corners only.
    for b, bricks in enumerate(h8.conn):
        assert set(t.conn[6 * b:6 * b + 6, :4].ravel()) == set(bricks)
    named = {k for k in h8.nsets if not k.startswith('node')}
    assert named == {k for k in t.nsets if not k.startswith('load_group')}
    for k in named:
        rows = t.nsets[k]
        assert np.array_equal(np.sort(rows[rows < n]), np.sort(h8.nsets[k])), k


@pytest.mark.parametrize('name, inner, outer', [('N01', (2, 1), (3.25, 2.75)), ('V01', (.01, .01), (.02, .02))])
def test_mid_edge_nodes_at_the_half_parameter(name, inner, outer):
    # Recover the radial and angular parameter of every node from x = p(s) cos t, y = q(s) sin t
    # by Newton iteration, then compare each mid-edge node, diagonals included, with its corners.
    m = model(name, 'tet10').mesh
    (p0, q0), (dp, dq) = inner, np.subtract(outer, inner)
    s, t = np.full(len(m.coords), 0.5), np.arctan2(m.coords[:, 1], m.coords[:, 0])
    for _ in range(30):
        c, n = np.cos(t), np.sin(t)
        r = np.stack([(p0 + s * dp) * c - m.coords[:, 0], (q0 + s * dq) * n - m.coords[:, 1]], axis=-1)
        J = np.stack([np.stack([dp * c, -(p0 + s * dp) * n], -1), np.stack([dq * n, (q0 + s * dq) * c], -1)], -2)
        d = np.linalg.solve(J, r[..., None])[..., 0]
        s, t = s - d[:, 0], t - d[:, 1]
    par = np.stack([s, t, m.coords[:, 2]], axis=1)
    for k, (a, b) in enumerate(SOLVER_TET10_EDGES):
        ends = par[m.conn[:, a - 1]] + par[m.conn[:, b - 1]]
        assert np.allclose(par[m.conn[:, 4 + k]], ends / 2, rtol=0, atol=1e-12), k


@pytest.mark.parametrize('level', [1, 2])
@pytest.mark.parametrize('element', ELEMENTS)
@pytest.mark.parametrize('name', ['N01', 'V01'])
def test_node_sets_hold_exactly_the_nodes_of_their_condition(name, element, level):
    m = model(name, element, level).mesh
    conditions, loaded = set_conditions(name, m.coords)
    groups = [v for k, v in m.nsets.items() if k.startswith('load_group')]
    assert set(conditions) == {k for k in m.nsets if not k.startswith('load_group')}
    for k, inside in conditions.items():
        assert np.array_equal(np.sort(m.nsets[k]), np.flatnonzero(inside)), k
    assert np.array_equal(np.sort(np.concatenate(groups)), np.flatnonzero(loaded))


# Loads --------------------------------------------------------------------------------------------

@pytest.mark.parametrize('level', [1, 2])
@pytest.mark.parametrize('element', ELEMENTS)
def test_load_resultants(element, level):
    ny = 12 * level
    area = (RING_AREA * arc_factor('N01', level) if element == 'tet10' else
            0.5 * ny * math.sin(math.pi / (2 * ny)) * (3.25 * 2.75 - 2))
    assert np.isclose(model('N01', element, level).area, area, rtol=1e-12)
    for name, want, atol in (('N01', [0, 0, -1e6 * area], 1e-5), ('V01', [100, 100, 0], 1e-9)):
        mo = model(name, element, level)
        for F in (mo.forces, common.nodal_loads(mo.deck, mo.mesh)):
            assert np.allclose(F.sum(axis=0), want, rtol=1e-11, atol=atol), name


# Load entries per level: none can be merged, so the count is that of distinct force vectors.
ENTRIES = {('N01', 'tet4'): (65, 225), ('N01', 'tet10'): (225, 833),
           ('V01', 'tet4'): (51, 99), ('V01', 'tet10'): (116, 228)}


@pytest.mark.parametrize('level', [1, 2])
@pytest.mark.parametrize('element', ELEMENTS)
@pytest.mark.parametrize('name', ['N01', 'V01'])
def test_load_entries(name, element, level):
    mo = model(name, element, level)
    loads = mo.deck['boundary_conditions']['loads']
    F = common.nodal_loads(mo.deck, mo.mesh)
    assert np.allclose(F, mo.forces, rtol=0, atol=2e-12 * np.abs(mo.forces).max())
    v = np.array([e['value'] for e in loads])
    gap = np.abs(v[:, None] - v[None]).max(axis=-1) + np.eye(len(v)) * np.abs(v).max()
    assert gap.min() > 1e-12 * np.abs(v).max()
    assert len(loads) == ENTRIES[name, element][level // 2]
    assert f'{len(loads)} load entries' in mo.report[0]
    assert any('do not run this deck' in r for r in mo.report) == (len(loads) >= build_tet.ENTRY_LIMIT)


def test_entry_limit_only_on_the_fine_levels():
    # Levels whose decks stay below the limit, from the counts of distinct nodal force vectors.
    assert len(model('N01', 'tet4', 2).deck['boundary_conditions']['loads']) < build_tet.ENTRY_LIMIT
    assert len(model('V01', 'tet10', 2).deck['boundary_conditions']['loads']) < build_tet.ENTRY_LIMIT
    v01 = build_tet.build('V01', 4, 'tet4')
    assert len(v01.deck['boundary_conditions']['loads']) == 195 < build_tet.ENTRY_LIMIT


# Deck and files -----------------------------------------------------------------------------------

@pytest.mark.parametrize('element', ELEMENTS)
def test_command_writes_decks_and_meshes(tmp_path, element):
    run = subprocess.run([sys.executable, str(FEM / 'tools' / 'build_tet.py'), '1', '--type', element,
                          '--out', str(tmp_path / 'L1')], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    etype = build_tet.TYPES[element]
    for name in ('N01', 'V01'):
        assert f'{name} {model(name, element).report[0]}' in run.stdout
        d = io.read_yaml(tmp_path / 'L1' / 'inputs' / f'{name}.yaml')
        text = (tmp_path / 'L1' / d['mesh']['file']).read_text()
        assert f'*Element, type={etype}, elset=bulk' in text
        m = io.read_inp(tmp_path / 'L1' / d['mesh']['file'], etype)
        want = model(name, element).mesh
        assert np.array_equal(m.conn, want.conn) and np.allclose(m.coords, want.coords, rtol=0, atol=1e-14)
        assert {k: v.tolist() for k, v in m.nsets.items()} == {k: v.tolist() for k, v in want.nsets.items()}
        assert d == model(name, element).deck and list(m.elsets) == ['bulk']
        # Apart from element type, integration rule and loads the deck is the shipped 8-node deck.
        shipped = io.read_yaml(FEM / 'inputs' / f'{name}.yaml')
        assert d['mesh'].pop('element_type') == element and 'integration' not in d['mesh']
        for key in ('element_type', 'integration'):
            shipped['mesh'].pop(key)
        for x in (d, shipped):
            x['boundary_conditions'].pop('loads')
        assert d == shipped


@pytest.mark.parametrize('element', ELEMENTS)
def test_mesh_reads_as_the_solver_reads_it(tmp_path, element):
    # The solver reads .inp files with meshio, which maps C3D4 and C3D10 to tetra and tetra10
    # without reordering the nodes.
    meshio = pytest.importorskip('meshio')
    mesh_file, _ = build_tet.write(model('V01', element), tmp_path)
    m = meshio.read(mesh_file)
    want = model('V01', element).mesh
    assert list(m.cells_dict) == [{'tet4': 'tetra', 'tet10': 'tetra10'}[element]]
    assert np.array_equal(m.cells_dict[list(m.cells_dict)[0]], want.conn)
    assert np.allclose(m.points, want.coords, rtol=0, atol=1e-14)


@pytest.mark.skipif(importlib.util.find_spec('tifem') is None, reason='TiFEM not installed')
@pytest.mark.parametrize('element', ELEMENTS)
def test_deck_passes_the_solver_schema(tmp_path, element):
    mo = model('V01', element)
    mesh_file, _ = build_tet.write(mo, tmp_path)
    d = copy.deepcopy(mo.deck)
    d['mesh']['file'] = str(mesh_file)
    (tmp_path / 'deck.yaml').write_text(build_tet.yaml.safe_dump(d, sort_keys=False))
    code = ('import sys, yaml\n'
            'from tifem.Sim_managers.config.loader import ConfigLoader\n'
            'c = ConfigLoader.from_dict(yaml.safe_load(open(sys.argv[1])))\n'
            'print("element", c.mesh.element_type)\n')
    run = subprocess.run([sys.executable, '-c', code, str(tmp_path / 'deck.yaml')], capture_output=True, text=True,
                         check=False)
    assert run.returncode == 0, run.stderr[-2000:]
    assert f'element {element}' in run.stdout


def test_other_values_refused():
    with pytest.raises(ValueError, match='level'):
        build_tet.build('N01', 3, 'tet4')
    with pytest.raises(ValueError, match='element type'):
        build_tet.build('N01', 1, 'hex8')


# Element tools -------------------------------------------------------------------------------------

@pytest.mark.parametrize('nodes', [4, 10])
def test_tet_shape_functions(nodes):
    ref = fem.TET10_NODES[:nodes]
    assert np.allclose(fem.shape(ref, nodes), np.eye(nodes), atol=1e-15)
    p = RNG.dirichlet(np.ones(4), size=30)[:, 1:]
    N, dN = fem.shape(p, nodes), fem.dshape(p, nodes)
    assert np.allclose(N.sum(axis=1), 1) and np.allclose(N @ ref, p) and np.allclose(dN.sum(axis=1), 0)
    h = 1e-6
    for j in range(3):
        e = np.eye(3)[j] * h
        assert np.allclose(dN[..., j], (fem.shape(p + e, nodes) - fem.shape(p - e, nodes)) / (2 * h), atol=1e-8)
    if nodes == 10:
        assert np.allclose(dN, solver_tet10_dshape(p), atol=1e-14)
        assert [tuple(sorted(e)) for e in fem.TET10_EDGES] == [tuple(sorted((a - 1, b - 1)))
                                                               for a, b in SOLVER_TET10_EDGES]


def test_tet_rules():
    for nodes, n in ((4, 1), (10, 4)):
        xi, w = fem.solver_rule(nodes)
        assert len(xi) == n and np.isclose(w.sum(), 1 / 6)
    # The four-point rule integrates quadratics exactly: int x^2 = 1/60, int x y = 1/120.
    xi, w = fem.solver_rule(10)
    assert np.isclose(np.sum(w * xi[:, 0] ** 2), 1 / 60) and np.isclose(np.sum(w * xi[:, 0] * xi[:, 1]), 1 / 120)
    pts, wts = fem.tet_rule(3)
    assert np.isclose(np.sum(wts * pts[:, 0] ** 3), 1 / 120)          # 3! / 6!
    with pytest.raises(ValueError, match='4 integration points'):
        fem.solver_rule(10, np.zeros((8, 3)))
    # The solver's tet10 points in storage order: the first nearest corner 1, then corners 2, 3, 4.
    g, h = (5 - math.sqrt(5)) / 20, (5 + 3 * math.sqrt(5)) / 20
    want = [[g, g, g], [h, g, g], [g, h, g], [g, g, h]]
    assert np.allclose(conventions.gauss_xi(conventions.resolve(), 'tet10'), want, rtol=0, atol=1e-15)
    assert np.allclose(conventions.gauss_xi(conventions.resolve(), 'tet4'), [[.25, .25, .25]])


def test_tet_extrapolation():
    xi = fem.solver_rule(10)[0]
    a, c = np.array([2.0, -1.0, 0.5]), 3.0
    nodal = fem.gp_to_element_nodes((xi @ a + c)[None], xi, 10)[0]
    assert np.allclose(nodal, fem.TET10_NODES @ a + c, rtol=1e-13)
    assert np.allclose(fem.gp_to_element_nodes(np.array([[7.0]]), fem.solver_rule(4)[0], 4), 7.0)
    # TET4: the nodal value is the plain mean of the element values around a node.
    m = model('V01', 'tet4').mesh
    vals = np.arange(len(m.conn), dtype=float)[:, None]
    nodal = fem.gp_to_nodes(vals, m.conn, len(m.coords), fem.solver_rule(4)[0])
    for n in (0, 7, 40):
        assert np.isclose(nodal[n], np.flatnonzero((m.conn == n).any(axis=1)).mean())


@pytest.mark.parametrize('element', ELEMENTS)
def test_locate_and_interpolate(element):
    m = model('N01', element).mesh
    A, b = RNG.normal(size=(3, 3)), RNG.normal(size=3)
    nodal = m.coords @ A.T + b
    # Points inside the curved quarter ring, also between chord and arc for tet10.
    for x in ([2.5, 0.4, 0.2], [0.3, 1.9, 0.55], m.coords[17] * [1, 1, 0.999], [2.0 * math.cos(0.05) + 1e-4,
                                                                                  math.sin(0.05) + 1e-4, 0.3]):
        x = np.asarray(x)
        hits = fem.locate(m.coords, m.conn, x)
        if element == 'tet4' and not hits:
            continue                                      # between chord and arc: outside the chordal mesh
        assert hits, x
        assert np.allclose(fem.interpolate(m.coords, m.conn, nodal, x), A @ x + b, rtol=0, atol=1e-9)
    assert fem.locate(m.coords, m.conn, np.array([3.3, 2.8, 0.3])) == []


@pytest.mark.parametrize('element', ELEMENTS)
def test_volume_function(element):
    m = model('V01', element).mesh
    p, w = tet_rule(4)
    assert np.isclose(fem.volume(m.coords, m.conn), np.sum(jacobians(m, p) * w), rtol=1e-13)
    fem.check_jacobians(m.coords, m.conn)


# Extraction ---------------------------------------------------------------------------------------

def write_run(tmp, name, element, fields, level=1, edit=None):
    """Run folder of a tet model with one step at t = 1 s."""
    mo = model(name, element, level)
    mesh_file, _ = build_tet.write(mo, tmp)
    d = copy.deepcopy(mo.deck)
    d['mesh']['file'] = str(mesh_file)
    if edit is not None:
        edit(d)
    run = tmp / f'cpu-synthetic-{name}-{element}-L{level}'
    (run / 'results').mkdir(parents=True)
    (run / 'resolved.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    io.write_npz_step(run / 'results', 0, 1.0, 1.0, fields)
    return run


P01, PV = case('N01')['parameters'], case('V01')['parameters']
LAME = PV['p_Pa'], PV['a_m'], PV['b_m'], PV['E_Pa'], PV['nu']
REF_HOOP = PV['target_bore_hoop_Pa']


def solver_points(m, element):
    """Physical integration points (E, Q, 3) in the solver's storage order."""
    return fem.geometry(m.coords[m.conn], conventions.gauss_xi(conventions.resolve(), element))[0]


def v01_fields(element, level=1, stress=None):
    """Exact Lame displacement at the nodes and stress at the integration points (or `stress`)."""
    m = model('V01', element, level).mesh
    sig = lame_stress_tensor(solver_points(m, element)) if stress is None else stress
    return {'displacement': v01.exact_fields(m.coords, *LAME)[0],
            'stress': fem.tensor_to_voigt(sig, conventions.STRESS_COMPONENTS)}


@pytest.mark.parametrize('element', ELEMENTS)
def test_v01_tet_run(tmp_path, element):
    run = write_run(tmp_path, 'V01', element, v01_fields(element))
    out = v01.extract(run, case('V01'))
    solver = find(out, 'bore_hoop_stress', 'solver_stress')[0]
    from_u = find(out, 'bore_hoop_stress', 'from_displacement')[0]
    m = model('V01', element).mesh
    # The rows equal the recovery done here by hand: nodal means of the element values for tet4,
    # extrapolation of the linear fit for tet10.
    xi = conventions.gauss_xi(conventions.resolve(), element)
    want = v01.bore_hoop(m, lame_stress_tensor(solver_points(m, element)), xi)[0]
    assert np.isclose(solver['observed'], want, rtol=1e-12)
    assert ('element values averaged at nodes' in solver['note']) == (element == 'tet4')
    assert solver['note'].endswith(f'element {element}')
    # Level 1: the recovery bias of tet4 at the bore is beyond the limit, tet10 is within it.
    assert solver['within_limit'] == (element == 'tet10') and from_u['within_limit'] == (element == 'tet10')
    order = 'linear' if element == 'tet4' else 'quadratic'
    rows = find(out, 'displacement_L2_order')[0], find(out, 'energy_norm_order')[0]
    assert [r['variant'] for r in rows] == [order] * 2
    assert [r['threshold'] for r in rows] == ([1.8, 0.9] if element == 'tet4' else [2.7, 1.8])
    l2 = find(out, 'displacement_L2_relative')[0]
    assert l2['observed'] > 0 and 'collapsed Gauss rule' in l2['note']
    assert find(out, 'applied_load_resultant')[0]['error'] < 1e-12
    assert find(out, 'dirichlet_residual_displacement')[0]['observed'] < 1e-20


def test_v01_tet10_wrong_point_order_changes_the_hoop_stress(tmp_path):
    run = write_run(tmp_path, 'V01', 'tet10', v01_fields('tet10'))
    base = find(v01.extract(run, case('V01')), 'bore_hoop_stress', 'solver_stress')[0]['observed']
    shuffled = dict(conventions.resolve(), gauss_points_tet10=conventions.GAUSS_POINTS_TET10[::-1])
    other = find(v01.extract(run, case('V01'), shuffled), 'bore_hoop_stress', 'solver_stress')[0]['observed']
    assert abs(other - base) > 1e-3 * abs(base)


@pytest.mark.parametrize('element, ngp', [('tet4', 8), ('tet10', 1), ('tet10', 8)])
def test_tet_stress_shape_checked(tmp_path, element, ngp):
    fields = v01_fields(element)
    fields['stress'] = np.zeros((len(model('V01', element).mesh.conn), ngp, 6))
    with pytest.raises(ValueError, match='needs'):
        v01.extract(write_run(tmp_path, 'V01', element, fields), case('V01'))


def test_tet_mesh_mismatch_refused(tmp_path):
    def edit(d):
        d['mesh']['element_type'] = 'tet10'
    with pytest.raises(ValueError, match='needs C3D10 elements, the mesh has C3D4'):
        v01.extract(write_run(tmp_path, 'V01', 'tet4', v01_fields('tet4'), edit=edit), case('V01'))


@pytest.mark.parametrize('element', ELEMENTS)
def test_v01_errors_vanish_for_fields_the_element_reproduces(monkeypatch, element):
    # A field linear in x is reproduced by both elements, also on curved tet10; a field quadratic in
    # x by tet10 on straight-sided elements.
    G = RNG.normal(size=(3, 3)) * 1e-4
    H = RNG.normal(size=(3, 3, 3)) * 1e-3
    H = H + np.swapaxes(H, 1, 2)                          # symmetric in its last two indices

    def linear(x, *args):
        return x @ G.T, np.broadcast_to(0.5 * (G + G.T), x.shape + (3,))

    def quadratic(x, *args):
        u = x @ G.T + 0.5 * np.einsum('ijk,...j,...k->...i', H, x, x)
        grad = G + np.einsum('ijk,...k->...ij', H, x)
        return u, 0.5 * (grad + np.swapaxes(grad, -1, -2))

    m = model('V01', element).mesh
    monkeypatch.setattr(v01, 'exact_fields', linear)
    assert max(v01.field_errors(m, linear(m.coords)[0], *LAME)) < 1e-11
    if element == 'tet10':
        box, _ = build_tet.tet_grid(2, 3, 2, lambda x, y, z: np.stack([x, 2 * y, 0.5 * z + 0.1 * x], -1),
                                    lambda *q: {}, True)
        monkeypatch.setattr(v01, 'exact_fields', quadratic)
        assert max(v01.field_errors(box, quadratic(box.coords)[0], *LAME)) < 1e-11
        assert max(v01.field_errors(m, quadratic(m.coords)[0], *LAME)) > 1e-8      # curved: not exact


@pytest.mark.parametrize('element, l2_order, energy_order', [('tet4', 2, 1), ('tet10', 3, 2)])
def test_v01_errors_converge_with_the_element_order(element, l2_order, energy_order):
    sizes, errors = [], []
    for level in (1, 2, 4):
        m = model('V01', element, level).mesh
        sizes.append(v01.element_size(m, PV['depth_m']))
        errors.append(v01.field_errors(m, v01.exact_fields(m.coords, *LAME)[0], *LAME))
    assert np.allclose(np.array(sizes[:-1]) / sizes[1:], 2, rtol=1e-3)
    l2 = v01.observed_orders(sizes, [e[0] for e in errors])
    en = v01.observed_orders(sizes, [e[1] for e in errors])
    assert all(abs(o - l2_order) < 0.1 for o in l2) and all(abs(o - energy_order) < 0.1 for o in en), (l2, en)
    gates = v01.order_gates(element, case('V01')['proposed_acceptance'])
    assert gates == ((1.8, 0.9) if element == 'tet4' else (2.7, 1.8))
    assert l2[-1] >= gates[0] and en[-1] >= gates[1]


def test_field_errors_in_blocks(monkeypatch):
    m = model('V01', 'tet10')
    u = v01.exact_fields(m.mesh.coords, *LAME)[0] * 1.01
    whole = v01.field_errors(m.mesh, u, *LAME)
    monkeypatch.setattr(v01, 'ERROR_BLOCK', 100)
    assert np.allclose(v01.field_errors(m.mesh, u, *LAME), whole, rtol=1e-12)


def one_layer_v01(level, element):
    """V01 tetrahedra with one layer through the depth at every level, as the brick decks have:
    the mesh the builder used before it scaled the layers with the level."""
    mesh, points = build_tet.tet_grid(4 * level, 16 * level, 1, build_tet.quarter_ring((.01, .01), (.02, .02), .01),
                                      lambda i, j, k, m, n, l: dict(plane_x=j == n, plane_y=j == 0, axial=True),
                                      element == 'tet10')
    F, _, _ = build_tet.pressure_loads(mesh, points, lambda q: q[..., 0] == 0)
    mesh.nsets['loaded'] = np.arange(len(mesh.coords))
    return mesh, F


@pytest.mark.parametrize('element, levels, gate', [('tet4', (1, 2, 4), 1.8), ('tet10', (1, 2), 2.7)])
def test_v01_solved_l2_order(element, levels, gate):
    # The discrete problem the solver solves, assembled here: with 2 s layers the L2 order of the
    # solution reaches the gate of the element; with one layer it falls toward the energy order,
    # because the thin tall tetrahedra and the split, which is not symmetric through the depth,
    # let a through-depth error of the order of the energy error into the solution.
    pytest.importorskip('scipy')
    import fe_solve
    E, nu = PV['E_Pa'], PV['nu']
    for layered in (True, False):
        sizes, errors = [], []
        for level in levels:
            if layered:
                mo = model('V01', element, level)
                mesh_, u = mo.mesh, fe_solve.solve(mo.mesh, mo.deck, E, nu)
            else:
                mesh_, F = one_layer_v01(level, element)
                deck = copy.deepcopy(model('V01', element).deck)
                deck['boundary_conditions']['loads'] = []
                u = fe_solve.solve(mesh_, deck, E, nu, F)
            sizes.append(v01.element_size(mesh_, PV['depth_m']))
            errors.append(v01.field_errors(mesh_, u, *LAME)[0])
        orders = v01.observed_orders(sizes, errors)
        if layered:
            assert orders[-1] >= gate, orders
        else:
            assert orders[-1] < gate - 0.2, orders


def test_observed_orders_of_bad_errors():
    assert v01.observed_orders([2, 1, 0.5], [4.0, 1.0, 0.25]) == [2.0, 2.0]
    assert all(math.isnan(v) for v in v01.observed_orders([2, 1, 0.5], [0.0, 1.0, float('nan')]))


def test_orders_command(tmp_path, capsys):
    runs = []
    for level in (2, 1):
        runs.append(write_run(tmp_path / f'L{level}', 'V01', 'tet4', v01_fields('tet4', level), level))
    orders_v01.main([str(r) for r in runs] + ['--out', str(tmp_path / 'conv.csv')])
    out = capsys.readouterr().out
    assert 'element tet4' in out and 'gate 1.8' in out and 'gate 0.9' in out and 'status NOT_RUN' in out
    rows = list(csv_rows(tmp_path / 'conv.csv'))
    assert [r['run_id'] for r in rows[:2]] == [runs[1].name, runs[0].name]     # coarsest first
    assert rows[0]['p_observed'] == '' and abs(float(rows[1]['p_observed']) - 2) < 0.15
    mixed = write_run(tmp_path / 'L1b', 'V01', 'tet10', v01_fields('tet10'))
    with pytest.raises(SystemExit):
        orders_v01.main([str(runs[0]), str(mixed)])
    assert 'mix element types' in capsys.readouterr().err


def csv_rows(path):
    import csv
    with open(path, newline='') as f:
        yield from csv.DictReader(f)


def n01_fields(element, level=1):
    """Pure bending: sigma_yy = target (2 z / h - 1) at the integration points and its displacement."""
    m = model('N01', element, level).mesh
    h, s0, E, nu = P01['thickness_m'], P01['target_Pa'], P01['E_Pa'], P01['nu']
    sig = np.zeros(solver_points(m, element).shape[:2] + (3, 3))
    sig[..., 1, 1] = s0 * (2 * solver_points(m, element)[..., 2] / h - 1)
    x, y, zeta = m.coords[:, 0], m.coords[:, 1], m.coords[:, 2] - h / 2
    u = 2 * s0 / (E * h) * np.stack([-nu * x * zeta, y * zeta, -(y ** 2 + nu * (zeta ** 2 - x ** 2)) / 2], axis=1)
    return {'displacement': u, 'stress': fem.tensor_to_voigt(sig, conventions.STRESS_COMPONENTS)}


@pytest.mark.parametrize('element', ELEMENTS)
def test_n01_tet_run(tmp_path, element):
    out = n01.extract(write_run(tmp_path, 'N01', element, n01_fields(element)), case('N01'))
    r = find(out, 'sigma_yy', 'solver_extrapolated')[0]
    s0 = P01['target_Pa']
    if element == 'tet10':
        # A stress linear in z is linear in the natural coordinates: recovered exactly at D.
        assert np.isclose(r['observed'], s0, rtol=1e-10) and r['within_limit']
    else:
        # The two elements at D have their centroids three quarters up the top layer (0.3 m).
        assert np.isclose(r['observed'], 0.75 * s0, rtol=1e-10) and r['within_limit'] is False
        assert 'element values averaged at the nodes' in r['note']
    area = find(out, 'loaded_area')[0]['observed']
    assert np.isclose(area, model('N01', element).area, rtol=1e-12)
    assert find(out, 'applied_load_resultant')[0]['error'] < 1e-12
    assert r['note'].endswith(f'element {element}')


def test_n01_tet4_recovery_bias_halves_per_level(tmp_path):
    s0 = P01['target_Pa']
    out = n01.extract(write_run(tmp_path, 'N01', 'tet4', n01_fields('tet4', 2), 2), case('N01'))
    assert np.isclose(find(out, 'sigma_yy', 'solver_extrapolated')[0]['observed'], 0.875 * s0, rtol=1e-10)


def test_evaluate_command_on_a_tet_run(tmp_path, capsys):
    run = write_run(tmp_path, 'V01', 'tet10', v01_fields('tet10'))
    evaluate.main(['V01', str(run)])
    assert 'bore_hoop_stress' in capsys.readouterr().out
    m = json.loads((run / 'manifest.json').read_text())
    assert m['element_type'] == 'tet10' and 'DEV-018' in m['deviation_ids'] and m['status'] == 'NOT_RUN'
    assert 'element tet10' in (run / 'metrics.csv').read_text()


def test_other_cases_refuse_tets(tmp_path):
    from synth import make_run, n03_steps
    from vvlib import n03

    def edit(d):
        d['mesh']['element_type'] = 'tet4'
    with pytest.raises(ValueError, match='not supported for this case'):
        n03.extract(make_run(tmp_path, 'N03', n03_steps([127], 100), edit=edit), case('N03'))


def test_deviation_entry_applies_to_n01_and_v01():
    for name in ('N01', 'V01'):
        assert 'DEV-018' in report.deviation_ids(name)
    for name in ('N03', 'N04_pilot', 'V03', 'V04', 'V06a', 'V07'):
        assert 'DEV-018' not in report.deviation_ids(name)


def test_quadrature_tangent_changes_only_the_tangent_settings():
    stored = build_tet.build('N01', 1, 'tet4').deck
    deck = build_tet.build('N01', 1, 'tet4', tangent='quadrature').deck
    assert deck.pop('allow_experimental') is True
    assert deck['physics']['mechanics'].pop('element_tangent') == 'quadrature'
    assert deck == stored
