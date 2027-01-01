"""N02 meshes, the temperature injection of the driver (with stand-in solver fields) and the
extractor on synthetic runs. No solver."""
import copy
import json
from collections import Counter

import numpy as np
import pytest
import yaml

import evaluate
import mesh_n02
import run_n02
from synth import case, deck, make_run
from vvlib import fem, io, n02
from vvlib.conventions import gauss_xi, resolve

CASE = case('N02')
PAR = CASE['parameters']
E, NU, ALPHA, T_SF = PAR['E_Pa'], PAR['nu'], PAR['alpha_per_K'], PAR['stress_free_K']
SCALE = E * ALPHA / (1 - 2 * NU)


# Mesh

@pytest.mark.parametrize('element', ['hex8', 'hex20'])
@pytest.mark.parametrize('level', [1, 2])
def test_solid_jacobians_sets_and_point_a(element, level):
    g = mesh_n02.load_geometry()
    m = mesh_n02.build_solid(level, element, g)
    fem.check_jacobians(m.coords, m.conn)
    order = np.lexsort(m.coords.T)
    assert np.linalg.norm(np.diff(m.coords[order], axis=0), axis=1).min() > 1e-6
    x, y, z = m.coords.T
    assert set(m.nsets['plane_x']) == set(np.flatnonzero(x == 0.0))
    assert set(m.nsets['plane_y']) == set(np.flatnonzero(y == 0.0))
    assert set(m.nsets['plane_z']) == set(np.flatnonzero(np.abs(z) < 1e-12))
    z_end = g['zones'][-1]['inner']['to'][1]
    assert set(m.nsets['end_face']) == set(np.flatnonzero(np.abs(z - z_end) < 1e-9))
    assert len(m.nsets['all']) == len(m.coords)
    assert np.allclose(m.coords[m.nsets['point_a'][0]], g['point_a_m'], atol=1e-12)
    # Conforming: every face is shared by at most two elements.
    faces = Counter(frozenset(row[list(f)]) for row in m.corners for f in fem.FACES)
    assert set(faces.values()) <= {1, 2}


def test_solid_volume_hex20_exact_hex8_converges():
    g = mesh_n02.load_geometry()
    exact = mesh_n02.section_volume(g)
    err8 = [abs(mesh_n02.summary(mesh_n02.build_solid(s, 'hex8', g))['volume_m3'] / exact - 1) for s in (1, 2)]
    assert err8[1] < err8[0] / 3.5
    err20 = abs(mesh_n02.summary(mesh_n02.build_solid(1, 'hex20', g))['volume_m3'] / exact - 1)
    assert err20 < 1e-4


def test_section_volume_of_a_cylinder():
    g = mesh_n02.load_geometry()
    g['zones'] = [{'name': 'c', 'divisions': 1, 'inner': {'type': 'line', 'from': [1.0, 0.0], 'to': [1.0, 2.0]},
                   'outer': {'type': 'line', 'from': [1.5, 0.0], 'to': [1.5, 2.0]}}]
    assert np.isclose(mesh_n02.section_volume(g), np.pi / 4 * (1.5 ** 2 - 1.0) * 2.0, rtol=1e-12)


def test_geometry_checks_and_file(tmp_path):
    g = mesh_n02.load_geometry()
    assert g['status'] == 'vendor_transcription' and g['axis'] == 'z'
    bad = copy.deepcopy(g)
    bad['status'] = 'confirmed'
    with pytest.raises(ValueError, match='status'):
        mesh_n02.check_geometry(bad)
    bad = copy.deepcopy(g)
    bad['axis'] = 'y'
    with pytest.raises(ValueError, match='axis'):
        mesh_n02.check_geometry(bad)
    bad = copy.deepcopy(g)
    bad['zones'][1]['inner']['from'] = [0.7, 0.6]
    with pytest.raises(ValueError, match='does not start'):
        mesh_n02.check_geometry(bad)
    bad = copy.deepcopy(g)
    bad['point_a_m'] = [1.01, 0.0, 0.0]
    with pytest.raises(ValueError, match='point A'):
        mesh_n02.build_solid(1, 'hex8', bad)
    path = tmp_path / 'g.json'
    g['status'] = 'p18'
    path.write_text(json.dumps(g))
    assert mesh_n02.load_geometry(path)['status'] == 'p18'


def test_le11_transcription_points():
    """The default meridian: base 1.0 to 1.4 on z = 0, inner sphere R 1.0 to 45 degrees, then
    r = 1/sqrt 2; outer sphere R 1.4 to z = 0.7, taper through z = 1.045 to (1.0, 1.39), then
    r = 1.0; top face z = 1.79 from 1/sqrt 2 to 1.0."""
    g = mesh_n02.load_geometry()
    pts = [(mesh_n02.curve_point(z['inner'], 1.0), mesh_n02.curve_point(z['outer'], 1.0)) for z in g['zones']]
    r2 = np.sqrt(0.5)
    want = [((r2, r2), (np.sqrt(1.47), 0.7)), ((r2, 1.045), (0.5 * (np.sqrt(1.47) + 1.0), 1.045)),
            ((r2, 1.39), (1.0, 1.39)), ((r2, 1.79), (1.0, 1.79))]
    assert np.allclose(np.array(pts), np.array(want), atol=1e-12)
    z0 = g['zones'][0]
    assert np.allclose(mesh_n02.curve_point(z0['inner'], 0.0), (1.0, 0.0))
    assert np.allclose(mesh_n02.curve_point(z0['outer'], 0.0), (1.4, 0.0))
    # Taper: one straight line through both bands.
    a, b, c = (np.array(p[1]) for p in pts[:3])
    u, v = b - a, c - a
    assert abs(u[0] * v[1] - u[1] * v[0]) < 1e-12
    m = mesh_n02.build_solid(2, 'hex20', g)
    r = np.hypot(m.coords[:, 0], m.coords[:, 1])
    rho = np.linalg.norm(m.coords, axis=1)
    z = m.coords[:, 2]
    inner_sphere = np.isclose(rho, 1.0, atol=1e-12) & (z <= r2 + 1e-12)
    outer_sphere = np.isclose(rho, 1.4, atol=1e-12) & (z <= 0.7 + 1e-12)
    assert inner_sphere.sum() > 0 and outer_sphere.sum() > 0
    assert np.isclose(r[m.nsets['end_face']].min(), r2) and np.isclose(r[m.nsets['end_face']].max(), 1.0)


@pytest.mark.parametrize('element', ['hex8', 'hex20'])
def test_cube_sets_and_round_trip(tmp_path, element):
    m = mesh_n02.build_cube(2, element)
    x0, L = mesh_n02.CUBE_X0, mesh_n02.CUBE_L
    for name, p in (('corner_o', (x0, 0, 0)), ('corner_x', (x0 + L, 0, 0)), ('corner_y', (x0, L, 0)),
                    ('centre', (x0 + L / 2, L / 2, L / 2))):
        assert len(m.nsets[name]) == 1 and np.allclose(m.coords[m.nsets[name][0]], p)
    with pytest.raises(ValueError, match='even'):
        mesh_n02.build_cube(3, element)
    etype = {'hex8': 'C3D8', 'hex20': 'C3D20'}[element]
    path = mesh_n02.write_inp(tmp_path / 'c.inp', m)
    back = io.read_inp(path, io.brick_type(path))
    assert io.brick_type(path) == etype
    assert np.array_equal(back.coords, m.coords) and np.array_equal(back.conn, m.conn)
    assert {k: list(v) for k, v in back.nsets.items()} == {k: list(v) for k, v in m.nsets.items()}


# Fields and deck

def test_case_formula_and_fields():
    n02.check_case_formula(CASE)
    other = copy.deepcopy(CASE)
    other['parameters']['delta_T_K'] = 'sqrt(x_m**2+z_m**2)+y_m'
    with pytest.raises(ValueError, match='delta_T_K'):
        n02.check_case_formula(other)
    x = np.array([[3.0, 4.0, 0.5], [0.0, 0.0, 0.0]])
    assert np.allclose(n02.prescribed_temperature('le11', x, T_SF), T_SF + np.array([5.5, 0.0]))
    assert np.allclose(n02.prescribed_temperature('free_uniform', x, T_SF), T_SF + n02.UNIFORM_RISE_K)
    c0, g = n02.LINEAR_FIELD
    assert np.allclose(n02.linear_rise(x), c0 + x @ np.array(g))


@pytest.mark.parametrize('variant', n02.VARIANTS)
def test_configure_variant(variant):
    d = run_n02.configure(deck('N02'), '/abs/mesh.inp', 'hex20', variant, 'total_lagrangian', rtol=1e-11)
    assert d['mesh']['file'] == '/abs/mesh.inp' and 'integration' not in d['mesh']
    assert d['physics']['mechanics']['formulation'] == 'total_lagrangian'
    assert d['physics']['mechanics']['eigenstrains'] == ['thermal'] and d['physics']['thermal']['enabled']
    bcs = d['boundary_conditions']['dirichlet']
    assert [b for b in bcs if b['field'] == 'temperature'] == [dict(field='temperature', region='all', value=T_SF)]
    regions = {b['region']: b['components'] for b in bcs if b['field'] == 'displacement'}
    want = {'le11': {'plane_x': ['x'], 'plane_y': ['y'], 'plane_z': ['z'], 'end_face': ['z']},
            'free_uniform': {'plane_x': ['x'], 'plane_y': ['y'], 'plane_z': ['z']},
            'free_linear': {'corner_o': ['x', 'y', 'z'], 'corner_x': ['y', 'z'], 'corner_y': ['z']},
            'clamped': {'all': ['x', 'y', 'z']}}[variant]
    assert regions == want and d['solver']['mechanical']['rtol'] == 1e-11


def test_deck_matches_the_case():
    d = deck('N02')
    mat = d['materials'][0]
    assert (mat['Elastic']['E'], mat['Elastic']['nu']) == (E, NU)
    assert (mat['Thermal']['thermal_expansion'], mat['Thermal']['stress_free_temperature']) == (ALPHA, T_SF)
    assert d['physics']['thermal']['initial_temperature'] == T_SF
    assert d['physics']['mechanics']['formulation'] == 'small_strain'
    assert 'temperature' in d['output']['fields'] and d['output']['format'] == 'npz'
    bad = deck('N02')
    bad['boundary_conditions']['dirichlet'] = [b for b in bad['boundary_conditions']['dirichlet']
                                                if b['field'] != 'temperature']
    with pytest.raises(ValueError, match='temperature condition'):
        run_n02.configure(bad, 'm.inp', 'hex8', 'le11')


# Injection with stand-in solver fields

class Field:
    def __init__(self, a):
        self.a = np.array(a, dtype=float)

    def to_numpy(self):
        return self.a.copy()

    def from_numpy(self, v):
        self.a[...] = v


class Stand:
    """Manager stand-in: a temperature constraint (mask, xD), Temperature, Temperature0 and the
    mechanical operator's sim."""

    def __init__(self, n, held=None):
        mask = np.ones(n) if held is None else held
        self.constraint = type('C', (), {})()
        self.constraint.mask, self.constraint.xD = Field(mask), Field(np.full(n, T_SF))
        self.Temperature, self.Temperature0 = Field(np.full(n, T_SF)), Field(np.full(n, T_SF))
        ctx = type('B', (), {'get_constraints': lambda _, f: self.constraint if f == 'temperature' else None})()
        op = type('O', (), {'sim': self})()
        self.components = type('K', (), {'bc_context': ctx, 'time_bcs': [], 'fe_operators': {'mechanical': op}})()


def test_inject_writes_every_field_and_reapplies_before_steps():
    m = mesh_n02.build_cube(2, 'hex8')
    values = n02.prescribed_temperature('clamped', m.coords, T_SF)
    s = Stand(len(values))
    updater, diff = run_n02.inject(s, values)
    assert diff == 0.0 and s.components.time_bcs == [updater]
    for f in (s.constraint.xD, s.Temperature, s.Temperature0):
        assert np.array_equal(f.to_numpy(), values)
    s.constraint.xD.from_numpy(np.zeros(len(values)))
    updater(1.0)
    assert np.array_equal(s.constraint.xD.to_numpy(), values)


def test_inject_refuses_a_partial_temperature_condition():
    held = np.ones(27)
    held[3] = 0
    with pytest.raises(RuntimeError, match='every node'):
        run_n02.inject(Stand(27, held), np.full(27, T_SF))


def test_check_order():
    m = mesh_n02.build_cube(2, 'hex8')
    assert run_n02.check_order(m.coords, m.coords) == ''
    assert 'differ' in run_n02.check_order(m.coords[::-1], m.coords)


# Extractor on synthetic runs

def _run(tmp_path, variant, element='hex8', u=None, stress=None, T=None, geometry=None, conv=None,
         formulation='small_strain', name=None):
    """Synthetic run folder of a variant: mesh, resolved.yaml, one npz step and run_info.json.
    Defaults: the exact discrete solution of the variant (le11: zero displacement, the rebuilt
    stress of that state)."""
    body = n02.BODY[variant]
    g = mesh_n02.load_geometry() if geometry is None else geometry
    m = mesh_n02.build_solid(1, element, g) if body == 'solid' else mesh_n02.build_cube(2, element)
    folder = tmp_path / (name or f'{variant}_{element}')
    folder.mkdir(parents=True)
    path = mesh_n02.write_inp(folder / 'mesh.inp', m)
    c = resolve(conv)
    xi = gauss_xi(c, element)
    T = n02.prescribed_temperature(variant, m.coords, T_SF) if T is None else T
    if u is None:
        u = {'free_uniform': ALPHA * n02.UNIFORM_RISE_K * m.coords}.get(variant, np.zeros_like(m.coords))
    if stress is None:
        if variant in ('free_uniform', 'free_linear'):
            sig = np.zeros((len(m.conn), 8, 3, 3))
        else:
            sig = n02.rebuilt_stress(m, u, T, xi, E, NU, ALPHA, T_SF)
    else:
        sig = stress(m, xi)
    fields = {'displacement': u, 'stress': fem.tensor_to_voigt(sig, c['stress_components']), 'temperature': T}

    def edit(d):
        run_n02.configure(d, str(path), element, variant, formulation)

    run = make_run(folder, 'N02', [io.Step(0, 1.0, 1.0, fields)], mesh_file=path, edit=edit)
    info = dict(variant=variant, geometry=g if body == 'solid' else None, axis='z')
    (run / 'run_info.json').write_text(json.dumps(info))
    return run, m


def _rows(out):
    return {(r['quantity'], r['variant']): r for r in out['metrics']}


@pytest.mark.parametrize('element', ['hex8', 'hex20'])
def test_clamped_patch_passes_and_a_shuffled_field_fails(tmp_path, element):
    run, m = _run(tmp_path, 'clamped', element)
    rows = _rows(n02.extract(run, CASE))
    for q in ('clamped_stress', 'temperature_nodal', 'stress_rebuilt'):
        assert rows[(q, 'solver' if q != 'stress_rebuilt' else 'solver_vs_displacement')]['within_limit'] is True
    centre = rows[('clamped_sigma_zz_centre', 'solver_extrapolated')]
    # Percent; on HEX20 the trilinear fit through the 8 points does not reproduce the quadratic field.
    assert centre['threshold'] is None and abs(centre['error']) < (1e-9 if element == 'hex8' else 2.0)

    # Stress computed from the field with the node order reversed, as a wrong mapping would give.
    T = n02.prescribed_temperature('clamped', m.coords, T_SF)

    def shuffled(mm, xi):
        return n02.rebuilt_stress(mm, np.zeros_like(mm.coords), T[::-1].copy(), xi, E, NU, ALPHA, T_SF)

    run, _ = _run(tmp_path, 'clamped', element, stress=shuffled, name='shuffled')
    assert _rows(n02.extract(run, CASE))[('clamped_stress', 'solver')]['within_limit'] is False


def test_clamped_patch_reads_the_gauss_order_of_the_conventions(tmp_path):
    from synth import TEST_CONV
    run, _ = _run(tmp_path, 'clamped', conv=TEST_CONV)
    assert _rows(n02.extract(run, CASE, TEST_CONV))[('clamped_stress', 'solver')]['within_limit'] is True
    assert _rows(n02.extract(run, CASE))[('clamped_stress', 'solver')]['within_limit'] is False


def test_temperature_error_is_caught(tmp_path):
    m = mesh_n02.build_cube(2, 'hex8')
    T = n02.prescribed_temperature('clamped', m.coords, T_SF)
    T[5] += 1e-5
    run, _ = _run(tmp_path, 'clamped', T=T)
    rows = _rows(n02.extract(run, CASE))
    assert rows[('temperature_nodal', 'solver')]['within_limit'] is False
    assert np.isclose(rows[('temperature_nodal', 'solver')]['observed'], 1e-5, rtol=1e-6)


def test_free_uniform_patch(tmp_path):
    run, _ = _run(tmp_path, 'free_uniform')
    rows = _rows(n02.extract(run, CASE))
    assert rows[('free_expansion_stress', 'solver')]['within_limit'] is True
    assert rows[('free_expansion_displacement', 'solver')]['within_limit'] is True
    assert rows[('dirichlet_residual_displacement', '')]['observed'] == 0.0
    bad, _ = _run(tmp_path, 'free_uniform', stress=lambda mm, xi: np.full((len(mm.conn), 8, 3, 3), 1e3),
                  name='stressed')
    assert _rows(n02.extract(bad, CASE))[('free_expansion_stress', 'solver')]['within_limit'] is False


@pytest.mark.parametrize('element', ['hex8', 'hex20'])
def test_free_linear_patch_judged_on_hex20_only(tmp_path, element):
    run, _ = _run(tmp_path, 'free_linear', element)
    row = _rows(n02.extract(run, CASE))[('free_expansion_stress', 'solver')]
    assert row['observed'] == 0.0
    assert (row['threshold'] is None) == (element == 'hex8')


def _uniform_axial(value):
    def stress(m, xi):
        s = np.zeros((len(m.conn), len(xi), 3, 3))
        s[..., 2, 2] = value
        return s
    return stress


def test_le11_axial_stress_at_a_judged_by_geometry_status(tmp_path):
    target = PAR['target_Pa']
    run, _ = _run(tmp_path, 'le11', stress=_uniform_axial(1.03 * target))
    out = n02.extract(run, CASE)
    rows = _rows(out)
    for v in ('solver_extrapolated', 'solver_nearest_gp'):
        r = rows[('sigma_axial', v)]
        assert np.isclose(r['observed'], 1.03 * target, rtol=1e-12) and np.isclose(r['error'], 3.0)
        assert r['threshold'] == 5 and r['within_limit'] is True
        assert 'Abaqus sigma_zz, ESRD sigma_y' in r['note'] and 'provisional' in r['note']
    assert any('P18 original must confirm' in w for w in out['warnings'])
    assert rows[('finest_pair_change', '')]['note'].startswith('blocked')
    assert rows[('temperature_at_A', 'solver')]['error'] < 1e-9

    run, _ = _run(tmp_path, 'le11', stress=_uniform_axial(1.06 * target), name='outside')
    assert _rows(n02.extract(run, CASE))[('sigma_axial', 'solver_extrapolated')]['within_limit'] is False

    for status, threshold in (('p18', 5), ('placeholder', None)):
        g = mesh_n02.load_geometry()
        g['status'], g['source'] = status, 'test'
        run, _ = _run(tmp_path, 'le11', stress=_uniform_axial(target), geometry=g, name=status)
        out = n02.extract(run, CASE)
        r = _rows(out)[('sigma_axial', 'solver_extrapolated')]
        assert r['threshold'] == threshold and 'provisional' not in r['note']
        assert any('placeholder geometry' in w for w in out['warnings']) == (status == 'placeholder')


def test_le11_component_follows_the_recorded_axis(tmp_path):
    def stress(m, xi):
        s = np.zeros((len(m.conn), len(xi), 3, 3))
        s[..., 1, 1] = -7.0e6
        s[..., 2, 2] = -105.0e6
        return s
    run, _ = _run(tmp_path, 'le11', stress=stress)
    assert np.isclose(_rows(n02.extract(run, CASE))[('sigma_axial', 'solver_extrapolated')]['observed'], -105e6)
    info = json.loads((run / 'run_info.json').read_text())
    info['axis'] = 'y'
    (run / 'run_info.json').write_text(json.dumps(info))
    assert np.isclose(_rows(n02.extract(run, CASE))[('sigma_axial', 'solver_extrapolated')]['observed'], -7e6)


def test_le11_rebuilt_stress_and_from_displacement(tmp_path):
    run, m = _run(tmp_path, 'le11', 'hex8')
    rows = _rows(n02.extract(run, CASE))
    assert rows[('stress_rebuilt', 'solver_vs_displacement')]['within_limit'] is True
    a = rows[('sigma_axial', 'solver_extrapolated')]['observed']
    b = rows[('sigma_axial', 'from_displacement')]['observed']
    assert np.isclose(a, b, rtol=1e-12)
    # u = 0 and the field interpolated at the corner node A: the restrained thermal stress there.
    T_A = float(n02.case_rise(np.array(mesh_n02.load_geometry()['point_a_m'])))
    assert np.isclose(a, -SCALE * T_A, rtol=1e-9)


def test_total_lagrangian_run_has_no_rebuilt_limit(tmp_path):
    run, _ = _run(tmp_path, 'clamped', formulation='total_lagrangian')
    out = n02.extract(run, CASE)
    assert _rows(out)[('stress_rebuilt', 'solver_vs_displacement')]['threshold'] is None
    assert any('total_lagrangian' in w for w in out['warnings'])


def test_refusals(tmp_path):
    run, _ = _run(tmp_path, 'clamped')
    (run / 'run_info.json').unlink()
    with pytest.raises(FileNotFoundError, match='run_n02'):
        n02.extract(run, CASE)
    (run / 'run_info.json').write_text(json.dumps({'variant': 'other'}))
    with pytest.raises(ValueError, match='variant'):
        n02.extract(run, CASE)
    run, _ = _run(tmp_path, 'clamped', name='alpha')
    d = yaml.safe_load((run / 'resolved.yaml').read_text())
    d['materials'][0]['Thermal']['thermal_expansion'] = 1.2e-5
    (run / 'resolved.yaml').write_text(yaml.safe_dump(d))
    with pytest.raises(ValueError, match='thermal_expansion'):
        n02.extract(run, CASE)


def test_evaluate_command(tmp_path, capsys):
    run, _ = _run(tmp_path, 'le11', stress=_uniform_axial(PAR['target_Pa']))
    evaluate.main(['N02', str(run)])
    out = capsys.readouterr().out
    assert 'sigma_axial' in out and 'status NOT_RUN' in out and 'provisional pilot judgement' in out
    m = json.loads((run / 'manifest.json').read_text())
    assert m['case_id'] == 'N02' and {'DEV-030', 'DEV-031', 'DEV-032', 'DEV-033', 'DEV-034'} <= set(m['deviation_ids'])


def test_size_aware_atol_scales_with_the_square_root_of_the_node_count():
    d = {'solver': {'mechanical': {'atol': 1e-12}}}
    assert run_n02.size_aware_atol(d, 400, ref_nodes=100) == pytest.approx(2e-12, rel=1e-15)
    assert d['solver']['mechanical']['atol'] == pytest.approx(2e-12, rel=1e-15)
    d = {'solver': {'mechanical': {'atol': 1e-12}}}
    assert run_n02.size_aware_atol(d, 50, ref_nodes=100) == 1e-12  # never tighter than the deck


def test_direct_solver_sets_no_preconditioner_and_allows_experimental():
    import pathlib
    d = yaml.safe_load((pathlib.Path(__file__).resolve().parents[1] / 'inputs' / 'N02.yaml').read_text())
    out = run_n02.configure(d, '/tmp/m.inp', 'hex20', 'le11', linear_solver='direct', preconditioner='hp_multigrid')
    mech = out['solver']['mechanical']
    assert (mech['linear_solver'], mech['preconditioner'], out['allow_experimental']) == ('direct', 'none', True)
    assert 'hp_multigrid' not in mech
