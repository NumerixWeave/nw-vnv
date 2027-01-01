"""20-node brick tools, the N01 and V01 meshes and decks of tools/build_hex20.py, and the extraction
of manufactured hex20 runs. No solver is involved."""
import copy
import dataclasses
import functools
import itertools
import json
import math
import subprocess
import sys

import numpy as np
import pytest
import yaml

import build_hex20
import evaluate
from synth import FEM, case, find, lame_stress_tensor, make_run, mesh, n03_steps
from vvlib import common, conventions, fem, io, n01, n03, v01

RNG = np.random.default_rng(20)

# Node and integration point order of the solver's hex20, written out here on purpose: the tests
# must not take them from the code they check.
SOLVER_EDGES = ((1, 2), (2, 3), (3, 4), (4, 1), (5, 6), (6, 7), (7, 8), (8, 5), (1, 5), (2, 6), (3, 7), (4, 8))
SOLVER_SIGNS = np.array([[-1, -1, -1], [1, -1, -1], [-1, 1, -1], [1, 1, -1],
                         [-1, -1, 1], [1, -1, 1], [-1, 1, 1], [1, 1, 1]], dtype=float)

P01, PV = case('N01')['parameters'], case('V01')['parameters']
LAME = PV['p_Pa'], PV['a_m'], PV['b_m'], PV['E_Pa'], PV['nu']
RING_AREA = math.pi / 4 * (3.25 * 2.75 - 2 * 1)
EXACT_VOLUME = {'N01': 0.6 * RING_AREA, 'V01': math.pi / 4 * (0.02 ** 2 - 0.01 ** 2) * 0.01}
ANGULAR = {'N01': 12, 'V01': 16}


@functools.lru_cache(maxsize=None)
def model(name, level=1):
    return build_hex20.build(name, level)


def arc_factor(name, level):
    """Area of a quarter ring with quadratic arcs over its exact area: sin d (4 - cos d) / (3 d),
    d being half the element angle; 1 - d^4 / 30 for small d."""
    d = math.pi / (4 * ANGULAR[name] * level)
    return math.sin(d) * (4 - math.cos(d)) / (3 * d)


# Shape functions -------------------------------------------------------------------------------

def test_partition_of_unity_and_kronecker():
    xi = RNG.uniform(-1, 1, size=(50, 3))
    assert fem.shape(xi, 20).shape == (50, 20) and fem.dshape(xi, 20).shape == (50, 20, 3)
    assert np.allclose(fem.shape(xi, 20).sum(axis=-1), 1.0, atol=1e-14)
    assert np.allclose(fem.dshape(xi, 20).sum(axis=-2), 0.0, atol=1e-14)
    assert np.allclose(fem.shape(fem.HEX20_NODES, 20), np.eye(20), atol=1e-15)
    ab = RNG.uniform(-1, 1, size=(20, 2))
    assert np.allclose(fem.face_shape(ab).sum(axis=-1), 1.0, atol=1e-14)
    assert np.allclose(fem.face_shape(fem.QUAD8_NODES), np.eye(8), atol=1e-15)


def test_dshape_matches_finite_differences():
    h = 1e-5
    for xi in RNG.uniform(-1, 1, size=(5, 3)):
        fd = np.stack([(fem.shape(xi + h * e, 20) - fem.shape(xi - h * e, 20)) / (2 * h) for e in np.eye(3)], axis=-1)
        assert np.allclose(fem.dshape(xi, 20), fd, atol=1e-8)


def test_node_order():
    assert np.array_equal(fem.HEX20_NODES[:8], fem.CORNERS)
    for k, (p, q) in enumerate(SOLVER_EDGES):
        assert np.array_equal(fem.HEX20_NODES[8 + k], (fem.CORNERS[p - 1] + fem.CORNERS[q - 1]) / 2)


def test_faces_hold_the_volume_functions():
    # On a face the 20-node functions reduce to the 8-node face functions of its nodes.
    ab = RNG.uniform(-1, 1, size=(6, 2))
    for face in fem.HEX20_FACES:
        xi = fem.face_shape(ab) @ fem.HEX20_NODES[list(face)]
        N = fem.shape(xi, 20)
        assert np.allclose(N[:, list(face)], fem.face_shape(ab), atol=1e-14)
        assert np.allclose(np.delete(N, list(face), axis=1), 0.0, atol=1e-14)


def test_gauss_point_order():
    assert np.array_equal(fem.HEX20_GAUSS_SIGNS, SOLVER_SIGNS)
    assert np.array_equal(conventions.resolve()['gauss_signs_hex20'], SOLVER_SIGNS)
    assert not np.array_equal(conventions.GAUSS_SIGNS, SOLVER_SIGNS)


def test_other_node_counts_refused():
    with pytest.raises(ValueError, match='27 nodes'):
        fem.shape(np.zeros(3), 27)


# Patch tests -----------------------------------------------------------------------------------

@pytest.mark.parametrize('name', ['N01', 'V01'])
def test_linear_displacement_on_the_curved_mesh(name):
    m = model(name).mesh
    G = RNG.normal(size=(3, 3)) * 1e-3
    for xi in (fem.gauss_points(SOLVER_SIGNS)[0], fem.gauss_rule(3)[0]):
        eps = fem.strain(m.coords, m.conn, m.coords @ G.T, xi)
        assert np.allclose(eps, 0.5 * (G + G.T), rtol=0, atol=1e-13)
    E, nu = 210e9, 0.3
    energy = 0.5 * float(fem.energy_product(0.5 * (G + G.T), E, nu)) * fem.volume(m.coords, m.conn)
    assert np.isclose(fem.strain_energy(m.coords, m.conn, m.coords @ G.T, E, nu), energy, rtol=1e-9)


@pytest.mark.parametrize('name', ['N01', 'V01'])
def test_interpolation_of_a_linear_field_on_the_curved_mesh(name):
    m = model(name).mesh
    a = np.array([1.5, -2.0, 0.7])
    for e in RNG.integers(0, len(m.conn), size=5):
        x = fem.shape(RNG.uniform(-0.9, 0.9, size=3), 20) @ m.coords[m.conn[e]]
        assert np.isclose(fem.interpolate(m.coords, m.conn, m.coords @ a, x), x @ a, rtol=1e-9, atol=1e-12)


def test_quadratic_field_exact_on_parallelepipeds():
    A = np.array([[0.03, 0.004, -0.002], [0.001, 0.02, 0.003], [0.002, -0.001, 0.025]])
    b = np.array([0.1, -0.2, 0.05])
    m = build_hex20.brick_grid(2, 3, 2, lambda *q: A @ np.array(q) + b, lambda *q: {})
    Q, g = RNG.normal(size=(3, 3)), RNG.normal(size=3)

    def field(x):
        return np.einsum('...i,ij,...j->...', x, Q, x) + x @ g + 0.3

    u = field(m.coords)
    for q in RNG.uniform(0.01, 0.99, size=(20, 3)):
        x = A @ q + b
        assert np.isclose(fem.interpolate(m.coords, m.conn, u, x), field(x), rtol=1e-10, atol=1e-12)
    xi = fem.gauss_rule(3)[0]
    x, _, dNdx = fem.geometry(m.coords[m.conn], xi)
    grad = np.einsum('ea,eqai->eqi', u[m.conn], dNdx)
    assert np.allclose(grad, x @ (Q + Q.T) + g, rtol=1e-9, atol=1e-10)


def test_extrapolation_to_corners_and_mid_edge_nodes():
    # Linear in natural coordinates is exact at all 20 nodes; the order of the points matters.
    xi = fem.gauss_points(SOLVER_SIGNS)[0]
    a = np.array([0.4, -1.1, 2.3])
    nodal = fem.gp_to_element_nodes((xi @ a + 5.0)[None], xi, 20)
    assert np.allclose(nodal[0], fem.HEX20_NODES @ a + 5.0, rtol=1e-13)

    # Three distinct bilinear terms and the trilinear one: exact at the corners, and each mid-edge
    # node has the mean of its two corners, of size 3, 2 or 1 for edges along eta, xi or zeta.
    def field(q):
        x, y, z = q.T
        return x * y + 2 * y * z + 3 * x * z + x * y * z

    nodal = fem.gp_to_element_nodes(field(xi)[None], xi, 20)[0]
    corners = field(fem.CORNERS)
    means = np.array([(corners[p - 1] + corners[q - 1]) / 2 for p, q in SOLVER_EDGES])
    assert np.array_equal(np.abs(means), [2, 3] * 4 + [1] * 4)
    assert np.allclose(nodal, np.concatenate([corners, means]), rtol=0, atol=1e-13)


def test_nodal_average_of_a_field_linear_in_z():
    # z is linear in the third natural coordinate, also on the curved N01 elements.
    m = model('N01').mesh
    xi = fem.gauss_points(SOLVER_SIGNS)[0]
    z = fem.geometry(m.coords[m.conn], xi)[0][..., 2]
    assert np.allclose(fem.gp_to_nodes(z, m.conn, len(m.coords), xi), m.coords[:, 2], atol=1e-13)


def test_point_between_chord_and_arc_is_inside():
    m = model('V01').mesh
    th = (7 + 0.3) * math.pi / 2 / 16
    x = np.array([0.01999 * math.cos(th), 0.01999 * math.sin(th), 0.005])
    assert math.hypot(x[0], x[1]) > 0.02 * math.cos(math.pi / 64) * 1.0005      # beyond the chord midpoint
    hits = fem.locate(m.coords, m.conn, x)
    assert len(hits) == 1 and np.all(np.abs(hits[0][1]) <= 1)
    assert fem.locate(m.coords, m.conn, x * [1.01, 1.01, 1.0]) == []


# Meshes ----------------------------------------------------------------------------------------

@pytest.mark.parametrize('name', ['N01', 'V01'])
def test_volume_converges_to_the_exact_one(name):
    errors = []
    for level in (1, 2, 4):
        m = model(name, level).mesh
        V = fem.volume(m.coords, m.conn)
        assert np.isclose(V, EXACT_VOLUME[name] * arc_factor(name, level), rtol=1e-12)
        errors.append(1 - V / EXACT_VOLUME[name])
    orders = [math.log2(errors[k] / errors[k + 1]) for k in (0, 1)]
    # Quadratic arcs: the area error is of fourth order in the element angle.
    assert all(abs(o - 4) < 0.05 for o in orders), orders


@pytest.mark.parametrize('name', ['N01', 'V01'])
def test_corners_are_the_hex8_mesh(name):
    h8, h20 = mesh(name), model(name).mesh
    n = len(h8.coords)
    assert np.allclose(h20.coords[:n], h8.coords, rtol=0, atol=1e-14)
    assert np.array_equal(h20.corners, h8.conn) and np.array_equal(h20.node_ids, np.arange(1, len(h20.coords) + 1))
    assert h20.conn[:, 8:].min() == n and len(np.unique(h20.conn)) == len(h20.coords)
    named = {k for k in h8.nsets if not k.startswith('node')}
    assert named == {k for k in h20.nsets if not k.startswith('load_group')}
    for k in named:
        rows = h20.nsets[k]
        assert np.array_equal(np.sort(rows[rows < n]), np.sort(h8.nsets[k])), k


@pytest.mark.parametrize('name, inner, outer', [('N01', (2, 1), (3.25, 2.75)), ('V01', (.01, .01), (.02, .02))])
def test_mid_edge_nodes_at_the_half_parameter(name, inner, outer):
    # Recover the radial and angular parameter of every node from the mapping x = p(s) cos t,
    # y = q(s) sin t by Newton iteration, then compare each mid-edge node with its two corners.
    m = model(name).mesh
    (p0, q0), (dp, dq) = inner, np.subtract(outer, inner)
    s, t = np.full(len(m.coords), 0.5), np.arctan2(m.coords[:, 1], m.coords[:, 0])
    for _ in range(30):
        c, n = np.cos(t), np.sin(t)
        r = np.stack([(p0 + s * dp) * c - m.coords[:, 0], (q0 + s * dq) * n - m.coords[:, 1]], axis=-1)
        J = np.stack([np.stack([dp * c, -(p0 + s * dp) * n], -1), np.stack([dq * n, (q0 + s * dq) * c], -1)], -2)
        d = np.linalg.solve(J, r[..., None])[..., 0]
        s, t = s - d[:, 0], t - d[:, 1]
    par = np.stack([s, t, m.coords[:, 2]], axis=1)
    for k, (a, b) in enumerate(SOLVER_EDGES):
        ends = par[m.conn[:, a - 1]] + par[m.conn[:, b - 1]]
        assert np.allclose(par[m.conn[:, 8 + k]], ends / 2, rtol=0, atol=1e-12), k


def set_conditions(name, x):
    """Which nodes meet the geometric condition of each node set."""
    r = np.hypot(x[:, 0], x[:, 1])
    if name == 'N01':
        outer = np.abs((x[:, 0] / 3.25) ** 2 + (x[:, 1] / 2.75) ** 2 - 1) < 1e-10
        return dict(plane_x=np.abs(x[:, 0]) < 1e-10, plane_y=np.abs(x[:, 1]) < 1e-10, outer=outer,
                    rim=outer & (np.abs(x[:, 2] - 0.3) < 1e-10),
                    probe_d=np.linalg.norm(x - P01['D_m'], axis=1) < 1e-10), np.abs(x[:, 2] - 0.6) < 1e-10
    bore = np.abs(r - 0.01) < 1e-12
    return dict(plane_x=np.abs(x[:, 0]) < 1e-12, plane_y=np.abs(x[:, 1]) < 1e-12,
                axial=np.ones(len(x), dtype=bool), bore=bore), bore


@pytest.mark.parametrize('level', [1, 2])
@pytest.mark.parametrize('name', ['N01', 'V01'])
def test_node_sets_hold_exactly_the_nodes_of_their_condition(name, level):
    m = model(name, level).mesh
    conditions, loaded = set_conditions(name, m.coords)
    groups = [v for k, v in m.nsets.items() if k.startswith('load_group')]
    assert set(conditions) == {k for k in m.nsets if not k.startswith('load_group')}
    for k, inside in conditions.items():
        assert np.array_equal(np.sort(m.nsets[k]), np.flatnonzero(inside)), k
        if k != 'probe_d':
            assert m.nsets[k].max() >= np.max(m.corners) + 1, k       # has mid-edge nodes
    assert np.array_equal(np.sort(np.concatenate(groups)), np.flatnonzero(loaded))


# Loads -----------------------------------------------------------------------------------------

def test_pressure_on_a_flat_square():
    Xf = np.concatenate([(fem.QUAD8_NODES + 1) / 2, np.zeros((8, 1))], axis=1)[None]
    f, area = build_hex20.face_forces(Xf, 12.0, np.array([[0.5, 0.5, -1.0]]))
    assert np.isclose(area, 1.0, rtol=1e-14)
    # Uniform pressure on a flat face: -1/12 of the force at each corner, 1/3 at each mid-edge node.
    assert np.allclose(f[0, :, 2], [1.0] * 4 + [-4.0] * 4, rtol=1e-13) and np.allclose(f[0, :, :2], 0)
    with pytest.raises(ValueError, match='out of its element'):
        build_hex20.face_forces(Xf, 12.0, np.array([[0.5, 0.5, 1.0]]))


@pytest.mark.parametrize('level', [1, 2])
def test_load_resultants(level):
    area = RING_AREA * arc_factor('N01', level)
    assert np.isclose(model('N01', level).area, area, rtol=1e-12)
    for name, want, atol in (('N01', [0, 0, -1e6 * area], 1e-5), ('V01', [100, 100, 0], 1e-9)):
        mo = model(name, level)
        # The integrated nodal forces, then the grouped loads of the deck.
        for F in (mo.forces, common.nodal_loads(mo.deck, mo.mesh)):
            assert np.allclose(F.sum(axis=0), want, rtol=1e-11, atol=atol), name


def test_grouping_conserves_the_resultant():
    # Two vectors on alternating nodes. All members but the first of each group are off by the same
    # amount, within the tolerance, so the first member's vector would change the resultant.
    rows = np.arange(10, 110)
    F = np.zeros((120, 3))
    F[rows] = np.array([[3.0, -1.0, 2.0], [-2.0, 2.5, 1.0]])[rows % 2]
    F[rows[2:]] += 2.4e-12
    groups = build_hex20.group_forces(F, rows)
    assert [r.tolist() for _, r in groups] == [rows[::2].tolist(), rows[1::2].tolist()]
    total = np.array([math.fsum(c) for c in F.T])
    assert np.allclose(sum(len(r) * v for v, r in groups), total, rtol=0, atol=3e-12)
    assert np.all(np.abs(sum(len(r) * F[r[0]] for _, r in groups) - total) > 1e-10)


@pytest.mark.parametrize('level', [1, 2])
@pytest.mark.parametrize('name', ['N01', 'V01'])
def test_load_entries(name, level):
    mo = model(name, level)
    loads = mo.deck['boundary_conditions']['loads']
    F = common.nodal_loads(mo.deck, mo.mesh)
    assert np.allclose(F, mo.forces, rtol=0, atol=2e-12 * np.abs(mo.forces).max())
    v = np.array([e['value'] for e in loads])
    gap = np.abs(v[:, None] - v[None]).max(axis=-1) + np.eye(len(v)) * np.abs(v).max()
    assert gap.min() > 1e-12 * np.abs(v).max()           # no two entries could be merged
    if name == 'V01':
        # One vector per angle for each of: corners, mid nodes of the arcs, mid nodes along z.
        assert len(loads) == 48 * level + 2
    assert f'{len(loads)} load entries' in mo.report[0]
    assert any('do not run this deck' in r for r in mo.report) == (len(loads) >= 256)


# Command ---------------------------------------------------------------------------------------

def test_command_writes_decks_and_meshes(tmp_path):
    run = subprocess.run([sys.executable, str(FEM / 'tools' / 'build_hex20.py'), '1', '--out', str(tmp_path / 'L1')],
                         capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    for name in ('N01', 'V01'):
        assert f'{name} {model(name).report[0]}' in run.stdout
        d = io.read_yaml(tmp_path / 'L1' / 'inputs' / f'{name}.yaml')
        m = io.read_inp(tmp_path / 'L1' / d['mesh']['file'], 'C3D20')
        want = model(name).mesh
        assert np.array_equal(m.conn, want.conn) and np.allclose(m.coords, want.coords, rtol=0, atol=1e-14)
        assert {k: v.tolist() for k, v in m.nsets.items()} == {k: v.tolist() for k, v in want.nsets.items()}
        assert d == model(name).deck and list(m.elsets) == ['bulk']
        # Apart from element type, integration rule and loads the deck is the shipped 8-node deck.
        shipped = io.read_yaml(FEM / 'inputs' / f'{name}.yaml')
        assert d['mesh'].pop('element_type') == 'hex20' and 'integration' not in d['mesh']
        for key in ('element_type', 'integration'):
            shipped['mesh'].pop(key)
        for x in (d, shipped):
            x['boundary_conditions'].pop('loads')
        assert d == shipped


# Extraction ------------------------------------------------------------------------------------

def write_run(tmp, name, fields, edit=None):
    """Run folder of a level 1 hex20 model with one step at t = 1 s."""
    mo = model(name)
    mesh_file, _ = build_hex20.write(mo, tmp)
    d = copy.deepcopy(mo.deck)
    d['mesh']['file'] = str(mesh_file)
    if edit is not None:
        edit(d)
    run = tmp / 'cpu-synthetic'
    (run / 'results').mkdir(parents=True)
    (run / 'resolved.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    io.write_npz_step(run / 'results', 0, 1.0, 1.0, fields)
    return run


def solver_points(m):
    """Integration point coordinates (E, 8, 3) in the solver's order."""
    return fem.geometry(m.coords[m.conn], SOLVER_SIGNS / math.sqrt(3))[0]


def v01_fields():
    """Exact Lame displacement at the nodes and stress at the integration points."""
    m = model('V01').mesh
    stress = fem.tensor_to_voigt(lame_stress_tensor(solver_points(m)), conventions.STRESS_COMPONENTS)
    return {'displacement': v01.exact_fields(m.coords, *LAME)[0], 'stress': stress}


def n01_fields():
    """Pure bending: sigma_yy = target (2 z / h - 1) and its displacement field."""
    m = model('N01').mesh
    h, s0, E, nu = P01['thickness_m'], P01['target_Pa'], P01['E_Pa'], P01['nu']
    sig = np.zeros((len(m.conn), 8, 3, 3))
    sig[..., 1, 1] = s0 * (2 * solver_points(m)[..., 2] / h - 1)
    x, y, zeta = m.coords[:, 0], m.coords[:, 1], m.coords[:, 2] - h / 2
    u = 2 * s0 / (E * h) * np.stack([-nu * x * zeta, y * zeta, -(y ** 2 + nu * (zeta ** 2 - x ** 2)) / 2], axis=1)
    return {'displacement': u, 'stress': fem.tensor_to_voigt(sig, conventions.STRESS_COMPONENTS)}


def test_v01_lame_run(tmp_path):
    out = v01.extract(write_run(tmp_path, 'V01', v01_fields()), case('V01'))
    solver = find(out, 'bore_hoop_stress', 'solver_stress')[0]
    # The linear fit through the points misses the curvature of 1/r^2: about 2 % low at the bore.
    assert solver['observed'] < solver['reference'] and 0.5 < solver['error'] < 3 and solver['within_limit'] is True
    from_u = find(out, 'bore_hoop_stress', 'from_displacement')[0]
    assert from_u['error'] < 3 and from_u['within_limit'] is True
    assert 'mid-edge' in solver['note'] and 'mid-edge' in from_u['note']
    assert find(out, 'displacement_L2_relative')[0]['error'] < 2e-3
    assert find(out, 'energy_norm_relative')[0]['error'] < 0.04
    for q in ('displacement_L2_relative', 'energy_norm_relative'):
        assert '4x4x4 Gauss rule' in find(out, q)[0]['note']
    assert find(out, 'applied_load_resultant')[0]['error'] < 1e-11
    assert find(out, 'dirichlet_residual_displacement')[0]['observed'] < 1e-15
    acc = case('V01')['proposed_acceptance']
    assert find(out, 'displacement_L2_order', 'quadratic')[0]['threshold'] == acc['quadratic_L2_order_min']
    assert find(out, 'energy_norm_order', 'quadratic')[0]['threshold'] == acc['quadratic_energy_order_min']
    assert all('element hex20' in r['note'] for r in out['metrics'])


@pytest.mark.parametrize('signs', [conventions.GAUSS_SIGNS, fem.CORNERS], ids=['hex8_solver', 'node_order'])
def test_v01_wrong_gauss_order_fails(tmp_path, signs):
    out = v01.extract(write_run(tmp_path, 'V01', v01_fields()), case('V01'), dict(gauss_signs_hex20=signs))
    r = find(out, 'bore_hoop_stress', 'solver_stress')[0]
    assert r['error'] > 10 and r['within_limit'] is False


def test_v01_hex8_order_is_not_used_for_hex20(tmp_path):
    # Overriding or unsettling the hex8 order leaves a hex20 run unchanged.
    run = write_run(tmp_path, 'V01', v01_fields())
    base = find(v01.extract(run, case('V01')), 'bore_hoop_stress', 'solver_stress')[0]
    out = v01.extract(run, case('V01'), dict(gauss_signs=None))
    assert find(out, 'bore_hoop_stress', 'solver_stress')[0] == base
    out = v01.extract(run, case('V01'), dict(gauss_signs_hex20=None))
    r = find(out, 'bore_hoop_stress', 'solver_stress')[0]
    assert r['observed'] is None and 'gauss_signs_hex20' in r['note']


def test_v01_bore_hoop_needs_the_solver_point_order():
    # Pure hoop stress s = 1 + (x + 4.5 y + z) / a. With one element along z, the mean and range over
    # all bore nodes are the same for a reversed zeta, so nodes are also compared one by one.
    m = model('V01').mesh

    def s(x):
        return 1 + x @ [1.0, 4.5, 1.0] / PV['a_m']

    x = solver_points(m)
    r = np.hypot(x[..., 0], x[..., 1])
    e = np.stack([-x[..., 1] / r, x[..., 0] / r, np.zeros_like(r)], axis=-1)
    sig = s(x)[..., None, None] * e[..., :, None] * e[..., None, :]

    def hoop_at(nodes, signs):
        xi = fem.gauss_points(signs)[0]
        return np.array([v01.bore_hoop(dataclasses.replace(m, nsets={'bore': [n]}), sig, xi)[0] for n in nodes])

    bore = m.nsets['bore']
    want = s(m.coords[bore])
    assert np.allclose(hoop_at(bore, SOLVER_SIGNS), want, rtol=5e-3)
    assert np.allclose(v01.bore_hoop(m, sig, fem.gauss_points(SOLVER_SIGNS)[0]),
                       (want.mean(), want.min(), want.max()), rtol=5e-3)
    # The four corners of the bore belong to one element each. Every other order obtained by
    # exchanging or reversing axes is wrong at one of them.
    X = m.coords[bore]
    ends = bore[(np.abs(X[:, :2]).min(axis=1) < 1e-12) & (np.abs(X[:, 2] - 0.005) > 1e-3)]
    assert len(ends) == 4
    wrong = 0
    for axes in itertools.permutations(range(3)):
        for flips in itertools.product((1, -1), repeat=3):
            signs = SOLVER_SIGNS[:, axes] * flips
            if not np.array_equal(signs, SOLVER_SIGNS):
                wrong += 1
                assert np.abs(hoop_at(ends, signs) / s(m.coords[ends]) - 1).max() > 0.05, (axes, flips)
    assert wrong == 47


def integrated_errors(m, u):
    """Relative displacement and energy errors of nodal displacement u against the Lame solution in
    Cartesian form, u_i = f(r) x_i for x and y, integrated with 6x6x6 points."""
    p, a, b, E, nu = LAME
    A = p * a ** 2 / (b ** 2 - a ** 2)
    B, c = A * b ** 2, (1 + nu) / E
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))

    def energy(eps):
        return lam * np.einsum('eii->e', eps) ** 2 + 2 * mu * np.sum(eps ** 2, axis=(1, 2))

    g, w = np.polynomial.legendre.leggauss(6)
    X, U = m.coords[m.conn], u[m.conn]
    sums = np.zeros(4)
    for i, j, k in np.ndindex(6, 6, 6):
        q = np.array([g[i], g[j], g[k]])
        N, dN = fem.shape(q, 20), fem.dshape(q, 20)
        J = np.einsum('eai,aj->eij', X, dN)
        dV = w[i] * w[j] * w[k] * np.linalg.det(J)
        grad = np.einsum('eai,aj,ejk->eik', U, dN, np.linalg.inv(J))
        xy = np.einsum('a,eai->ei', N, X) * [1, 1, 0]
        r2 = np.sum(xy ** 2, axis=1)
        f = c * ((1 - 2 * nu) * A + B / r2)
        exact_u = f[:, None] * xy
        exact_eps = (f[:, None, None] * np.diag([1, 1, 0])
                     - (2 * c * B / r2 ** 2)[:, None, None] * xy[:, :, None] * xy[:, None, :])
        eps = (grad + np.swapaxes(grad, 1, 2)) / 2
        sums += [dV @ np.sum((np.einsum('a,eai->ei', N, U) - exact_u) ** 2, axis=1), dV @ np.sum(exact_u ** 2, axis=1),
                 dV @ energy(eps - exact_eps), dV @ energy(exact_eps)]
    return math.sqrt(sums[0] / sums[1]), math.sqrt(sums[2] / sums[3])


@pytest.mark.parametrize('scale', [1.0, 1.1])
def test_v01_field_errors_match_a_finer_rule(scale):
    # Scale 1: interpolation error only. Scale 1.1: the error is mostly 0.1 of the exact field.
    m = model('V01').mesh
    u = scale * v01.exact_fields(m.coords, *LAME)[0]
    assert np.allclose(v01.field_errors(m, u, *LAME), integrated_errors(m, u), rtol=1e-3, atol=0)


def test_v01_errors_converge_with_quadratic_order():
    l2, en = [], []
    for level in (1, 2, 4):
        m = model('V01', level).mesh
        a, b = v01.field_errors(m, v01.exact_fields(m.coords, *LAME)[0], *LAME)
        l2.append(a)
        en.append(b)
    assert math.log2(l2[0] / l2[1]) > 2.5 and math.log2(l2[1] / l2[2]) > 2.7
    assert math.log2(en[0] / en[1]) > 1.7 and math.log2(en[1] / en[2]) > 1.8


def test_n01_bending_run(tmp_path):
    out = n01.extract(write_run(tmp_path, 'N01', n01_fields()), case('N01'))
    target = P01['target_Pa']
    for variant in ('solver_extrapolated', 'from_displacement'):
        r = find(out, 'sigma_yy', variant)[0]
        assert r['error'] < 1e-6 and r['within_limit'] is True, variant
    # Two layers of 0.3 m: the upper point layer of the top one is at 0.45 + 0.15 / sqrt(3).
    near = find(out, 'sigma_yy', 'solver_nearest_gp')[0]
    assert near['observed'] == pytest.approx(target * (2 * (0.45 + 0.15 / math.sqrt(3)) / 0.6 - 1), rel=1e-9)
    assert find(out, 'applied_load_resultant')[0]['error'] < 1e-11
    area = find(out, 'loaded_area')[0]
    assert area['observed'] == pytest.approx(RING_AREA * arc_factor('N01', 1), rel=1e-12)
    assert 1e-7 < area['error'] < 1e-6
    assert all('element hex20' in r['note'] for r in out['metrics'])


def test_n01_wrong_gauss_order_fails(tmp_path):
    out = n01.extract(write_run(tmp_path, 'N01', n01_fields()), case('N01'),
                      dict(gauss_signs_hex20=conventions.GAUSS_SIGNS))
    r = find(out, 'sigma_yy', 'solver_extrapolated')[0]
    assert r['error'] > 5 and r['within_limit'] is False


# Both ends of the inner edge on the loaded face lie in one element each. At the D of the case
# xi = eta = -1, where exchanging xi and eta changes nothing; at the other end xi = -1, eta = +1.
N01_D, N01_EDGE_END = np.array(P01['D_m'], dtype=float), np.array([0.0, 1.0, 0.6])


def n01_sloped(tmp, point, conv=None):
    """Extract at `point` a run with sigma_yy linear in x, y and z and equal to the target there.
    Returns the observed (extrapolated, nearest point) values and the values of the field."""
    spec = case('N01')
    spec['parameters']['D_m'] = point.tolist()
    x = solver_points(model('N01').mesh)
    values = P01['target_Pa'] * (1 + (x - point) @ [1.0, 0.8, -1.2])
    sig = np.zeros(values.shape + (3, 3))
    sig[..., 1, 1] = values
    fields = dict(n01_fields(), stress=fem.tensor_to_voigt(sig, conventions.STRESS_COMPONENTS))
    out = n01.extract(write_run(tmp, 'N01', fields), spec, conv)
    observed = [find(out, 'sigma_yy', v)[0]['observed'] for v in ('solver_extrapolated', 'solver_nearest_gp')]
    return observed, [P01['target_Pa'], values.flat[np.argmin(np.linalg.norm(x - point, axis=-1))]]


@pytest.mark.parametrize('point', [N01_D, N01_EDGE_END], ids=['D', 'edge_end'])
def test_n01_sloped_stress(tmp_path, point):
    (extrapolated, nearest), want = n01_sloped(tmp_path, point)
    # The curved edges leave 0.3 % in the extrapolation; the nearest point value is exact.
    assert extrapolated == pytest.approx(want[0], rel=5e-3) and nearest == pytest.approx(want[1], rel=1e-9)


@pytest.mark.parametrize('signs', [fem.CORNERS, SOLVER_SIGNS[:, [1, 0, 2]], conventions.GAUSS_SIGNS],
                         ids=['node_order', 'xi_eta_swapped', 'hex8_solver'])
def test_n01_sloped_stress_wrong_gauss_order_fails(tmp_path, signs):
    observed, want = n01_sloped(tmp_path, N01_EDGE_END, dict(gauss_signs_hex20=signs))
    assert np.all(np.abs(np.divide(observed, want) - 1) > 0.05)


@pytest.mark.parametrize('name, module, fields', [('N01', n01, n01_fields), ('V01', v01, v01_fields)])
def test_element_mismatch_refused(tmp_path, name, module, fields):
    def hex8(d):
        d['mesh']['element_type'] = 'hex8'

    def hex8_mesh(d):
        d['mesh']['file'] = str(FEM / 'meshes' / f'{name}.inp')

    def tet(d):
        d['mesh']['element_type'] = 'tet10'

    for sub, edit, message in (('a', hex8, 'has C3D20'), ('b', hex8_mesh, 'has C3D8'), ('c', tet, 'tet10')):
        with pytest.raises(ValueError, match=message):
            module.extract(write_run(tmp_path / sub, name, fields(), edit), case(name))


def test_other_cases_refuse_hex20(tmp_path):
    def edit(d):
        d['mesh']['element_type'] = 'hex20'
    with pytest.raises(ValueError, match='not supported for this case'):
        n03.extract(make_run(tmp_path, 'N03', n03_steps([127], 100), edit=edit), case('N03'))


def test_evaluate_command(tmp_path, capsys):
    run = write_run(tmp_path, 'V01', v01_fields())
    evaluate.main(['V01', str(run)])
    assert 'bore_hoop_stress' in capsys.readouterr().out
    assert json.loads((run / 'manifest.json').read_text())['element_type'] == 'hex20'
    assert 'element hex20' in (run / 'metrics.csv').read_text()
