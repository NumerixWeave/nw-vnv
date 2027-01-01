"""N08 punch block mesh, driver variants, probe file, reference curve hook and extractor on
synthetic run folders. No TiFEM solver is involved: the force curves are prescribed functions, and
the elastic reference is the independent NumPy/SciPy assembly checked against the closed-form
plane-strain strip."""
import json
import math

import numpy as np
import pytest
import yaml

import evaluate
import mesh_n08
import run_n08
from synth import case, deck, find as find_all
from vvlib import fem, io, limit_load, n08

CASE = case('N08')
PAR = CASE['parameters']
W, H, A = PAR['half_width_m'], PAR['height_m'], PAR['punch_half_width_m']
E, NU, S0 = PAR['E_Pa'], PAR['nu'], PAR['sigma0_Pa']
D_END = PAR['punch_displacement_m']


def find(out, quantity):
    """The single metric row of a quantity."""
    rows = find_all(out, quantity)
    assert len(rows) == 1, quantity
    return rows[0]


def p_norm(d):
    """Synthetic normalised punch force: elastic slope, then a knee to a hardening line."""
    return 3.0 * (1.0 - np.exp(-np.asarray(d) / 3e-7)) + 2e5 * np.asarray(d)


# Mesh ------------------------------------------------------------------------------------------

def test_graded_spacing():
    x = mesh_n08.graded(5, 2.0, 4.0, toward_end=True)
    h = np.diff(x)
    assert abs(x[-1] - 2.0) < 1e-15 and abs(h[0] / h[-1] - 4.0) < 1e-12 and np.all(np.diff(h) < 0)
    assert np.allclose(np.diff(mesh_n08.graded(4, 1.0, 1.0, False)), 0.25)
    with pytest.raises(ValueError):
        mesh_n08.graded(3, 1.0, 0.5, True)


@pytest.mark.parametrize('element,nodes', [('hex8', 8), ('hex20', 20)])
def test_block_sets_and_geometry(tmp_path, element, nodes):
    m, info = mesh_n08.block(W, H, A, ratio=2, grading=3.0, element=element)
    n_p, n_o, n_y = (2 * c for c in mesh_n08.BASE_CELLS)
    assert m.conn.shape == ((n_p + n_o) * n_y, nodes)
    assert (info['n_punch'], info['n_out'], info['n_y']) == (n_p, n_o, n_y)
    fem.check_jacobians(m.coords, m.conn)
    x, y, z = m.coords.T
    assert abs(np.ptp(x) - W) < 1e-15 and abs(np.ptp(y) - H) < 1e-15 and abs(np.ptp(z) - info['depth_m']) < 1e-18
    assert abs(fem.volume(m.coords, m.conn) - W * H * info['depth_m']) < 1e-12 * W * H * info['depth_m']
    p = m.nsets['punch']
    assert np.all(np.abs(y[p] - H) < 1e-15) and abs(x[p].max() - A) < 1e-15
    assert set(m.nsets['punch_edge']) <= set(p) and np.all(np.abs(x[m.nsets['punch_edge']] - A) < 1e-15)
    assert np.all(x[m.nsets['top_free']] > A) and len(m.nsets['all']) == len(m.coords)
    assert np.all(x[m.nsets['sym_x']] == 0) and np.all(y[m.nsets['bottom']] == 0)
    # Smallest cells sit at the punch edge and under the top surface.
    xs, ys, _ = mesh_n08.lines(W, H, A, 2, 3.0)
    hx = np.diff(xs)
    assert hx[n_p - 1] == hx[:n_p].min() and hx[n_p] == hx[n_p:].min()
    assert np.diff(ys)[-1] == np.diff(ys).min() and info['h_min_m'] == min(hx.min(), np.diff(ys).min())
    path = mesh_n08.write_inp(tmp_path / 'b.inp', m)
    r = io.read_inp(path, io.brick_type(path))
    assert np.array_equal(r.conn, m.conn) and np.abs(r.coords - m.coords).max() < 1e-18
    assert all(np.array_equal(np.sort(r.nsets[k]), np.sort(m.nsets[k])) for k in mesh_n08.NODE_SETS)


# Driver ----------------------------------------------------------------------------------------

def test_apply_variant():
    base = deck('N08')
    d = run_n08.apply_variant(base, 80)
    assert d['solver']['time']['n_steps'] == 80 and d['solver']['time']['dt'] == 1.0 / 80
    assert d['mesh']['element_type'] == 'hex20' and 'integration' not in d['mesh']
    assert d['output'] == {**base['output'], 'format': 'npz', 'frequency': 1}
    h8 = run_n08.apply_variant(base, 20, element='hex8')
    assert (h8['mesh']['element_type'], h8['mesh']['integration']) == ('hex8', 'full')
    hg = run_n08.apply_variant(base, 20, element='hex8_hg')
    assert hg['mesh']['hourglass_control'] == 'deviatoric_fluctuation' and hg['mesh']['integration'] == 'reduced'
    pp = run_n08.apply_variant(base, 20, material='perfect', displacement=4e-6)
    assert pp['materials'][0]['Plastic'] == dict(sigma0=S0, Q_inf=0.0, b=0.0, m=0.0, edot0=1.0, alpha=0.0, T_ref=293.0)
    assert run_n08.punch_drive(pp)['value']['end'] == -4e-6
    el = run_n08.apply_variant(base, 4, material='elastic', interface='smooth')
    assert el['materials'][0]['type'] == 'Elastic' and 'peeq' not in el['output']['fields']
    assert not [b for b in el['boundary_conditions']['dirichlet'] if b['region'] == 'punch' and b['components'] == ['x']]
    assert base['solver']['time']['n_steps'] == 20 and base['materials'][0]['type'] == 'PowerLawSimp'
    with pytest.raises(ValueError):
        run_n08.apply_variant(base, 20, displacement=-1e-6)


def test_deck_matches_case(tmp_path):
    d = deck('N08')
    assert run_n08.punch_drive(d)['value']['end'] == -D_END
    m, _ = mesh_n08.block(W, H, A)
    n08.check_case_values(d, PAR, m)
    d['materials'][0]['Plastic']['K'] *= 1.001
    with pytest.raises(ValueError, match='K'):
        n08.check_case_values(d, PAR, m)


def test_plastic_zone():
    vol = np.array([2.0, 4.0])
    pq = np.zeros((2, 8))
    pq[0, :2] = 1e-4
    pq[1, 0] = 3e-4
    v, n, mx = run_n08.plastic_zone(pq, vol)
    assert (v, n, mx) == (2 * 2.0 / 8 + 4.0 / 8, 3, 3e-4)
    assert run_n08.plastic_zone(np.array([1e-3, 0.0]), vol)[:2] == (2.0, 1)
    assert run_n08.plastic_zone(np.zeros(3), vol) == (None, None, None)


def test_probe_round_trip(tmp_path):
    n08.append_probe(tmp_path / 'p.csv', dict(probe=1, time_s=0.5, newton_status='converged'))
    p = n08.read_probes(tmp_path / 'p.csv')
    assert p['time_s'][0] == 0.5 and math.isnan(p['plastic_volume_m3'][0]) and p['newton_status'] == ['converged']


def test_reference_curve_reader(tmp_path):
    good = tmp_path / 'ref.csv'
    good.write_text('# R0026 NL5A digitised\npunch_displacement_m,reaction_normalized\n0,0\n1e-6,2.5\n2e-6,3.0\n')
    d, p = n08.read_reference_curve(good)
    assert np.array_equal(d, [0, 1e-6, 2e-6]) and np.array_equal(p, [0, 2.5, 3.0])
    for text in ('punch_displacement_m,reaction_normalized\n0,0\n', 'd,p\n0,0\n1,1\n',
                 'punch_displacement_m,reaction_normalized\n1e-6,1\n0,0\n'):
        bad = tmp_path / 'bad.csv'
        bad.write_text(text)
        with pytest.raises(ValueError):
            n08.read_reference_curve(bad)


# Independent elastic solve ---------------------------------------------------------------------

@pytest.mark.parametrize('element', ['hex8', 'hex20'])
def test_elastic_assembly_reproduces_the_plane_strain_strip(element):
    """Smooth platen over the whole top surface: uniaxial plane strain in y with x free, so the
    force per depth is E / (1 - nu^2) (delta / H) W, whatever the mesh."""
    m, info = mesh_n08.block(W, H, A, ratio=1, grading=2.0, element=element)
    m.nsets['punch'] = np.flatnonzero(np.abs(m.coords[:, 1] - H) < 1e-15)
    d = run_n08.apply_variant(deck('N08'), 1, element=element, material='elastic', interface='smooth')
    f = n08.elastic_internal_force(m, d, E, NU, 1.0)
    P = -f[m.nsets['punch'], 1].sum() / info['depth_m']
    assert abs(P - E / (1 - NU ** 2) * D_END / H * W) < 1e-10 * abs(P)
    assert abs(f[m.nsets['punch'], 1].sum() + f[m.nsets['bottom'], 1].sum()) < 1e-10 * abs(P)


# Extractor on synthetic runs -------------------------------------------------------------------

def make_run(tmp, material='bilinear', element='hex8', n=10, curve=p_norm, edit_probes=None, complete=True,
             stress=None, elastic_reaction=False):
    """Run folder with the resolved deck, the mesh, npz steps and probes.csv. The displacement field
    is a plane-strain field identical on both faces of the layer."""
    run = tmp / f'cpu-synthetic-{material}-{element}'
    run.mkdir(parents=True)
    m, info = mesh_n08.block(W, H, A, ratio=1, element=element)
    mesh_n08.write_inp(run / 'mesh.inp', m)
    d = run_n08.apply_variant(deck('N08'), n, element=element, material=material)
    d['mesh']['file'] = str(run / 'mesh.inp')
    d['output']['directory'] = str(run / 'results')
    (run / 'resolved.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    t_depth = info['depth_m']
    x, y, _ = m.coords.T
    f_el = n08.elastic_internal_force(m, d, E, NU, 1.0) if elastic_reaction else None
    ngp = 8
    for k in range(1, n + 1):
        t = k / n
        dk = D_END * t
        if f_el is not None:
            Ry = t * f_el[m.nsets['punch'], 1].sum()
        else:
            Ry = -float(curve(dk)) * 2 * A * S0 * t_depth * 0.5
        u = np.stack([1e-3 * dk * x / W, -dk * y / H, 0 * x], axis=1)
        fields = {'displacement': u}
        if stress is not None:
            fields['stress'] = stress(len(m.conn), ngp, t)
        io.write_npz_step(run / 'results', k - 1, t, 1.0 / n, fields)
        n08.append_probe(run / 'probes.csv', dict(
            probe=k, step=k, time_s=t, dt_s=1.0 / n, u_punch_m=-dk, u_punch_target_m=-dk, reaction_punch_y_N=Ry,
            reaction_bottom_y_N=-Ry * (1 + 1e-9), reaction_punch_x_N=0.1 * Ry, reaction_sym_x_N=-0.1 * Ry,
            free_residual_max_N=1e-12 * abs(Ry), plastic_volume_m3=None if material == 'elastic' else 1e-9 * k,
            plastic_points=None if material == 'elastic' else k, max_peeq=None, newton_status='converged',
            newton_iterations=3))
    if edit_probes is not None:
        edit_probes(run / 'probes.csv')
    (run / 'run_status.json').write_text(json.dumps(dict(completed=complete)))
    return run


def test_extract_without_reference(tmp_path):
    out = n08.extract(make_run(tmp_path), CASE)
    assert out['variant'] == 'bilinear-hex8-rough-n10'
    rows = [r for r in out['metrics'] if r['quantity'] == 'reaction_normalized']
    assert len(rows) == len(PAR['displacement_stations_m'])
    for r, s in zip(rows, PAR['displacement_stations_m']):
        d = np.linspace(0, D_END, 11)
        assert abs(r['observed'] - np.interp(s, d, p_norm(d))) < 1e-12
        assert r['reference'] is None and r['note'].startswith('blocked: reference curve not supplied')
    assert abs(find(out, 'force_balance')['observed'] - 1e-9) < 1e-15
    assert find(out, 'force_balance')['within_limit'] is True
    assert find(out, 'force_balance_x')['observed'] < 1e-15
    assert find(out, 'plastic_zone_monotonic')['observed'] == 0.0
    assert find(out, 'plane_strain_kinematics')['observed'] == 0.0
    assert find(out, 'unconverged_load_steps')['observed'] == 0.0
    assert find(out, 'punch_displacement_residual')['observed'] == 0.0
    assert len(out['series']['reaction_curve']) == 10


def test_extract_with_reference(tmp_path):
    run = make_run(tmp_path)
    d = np.linspace(0, D_END, 201)
    ref = tmp_path / 'ref.csv'
    ref.write_text('punch_displacement_m,reaction_normalized\n' +
                   ''.join(f'{float(a)!r},{float(b)!r}\n' for a, b in zip(d, 1.02 * p_norm(d))))
    out = n08.extract(run, CASE, reference_curve=ref)
    peak = 1.02 * p_norm(D_END)
    for r in (r for r in out['metrics'] if r['quantity'] == 'reaction_normalized'):
        assert r['reference'] is not None and r['threshold'] == 3
        assert abs(r['error'] - 100 * abs(r['observed'] - r['reference']) / peak) < 1e-9
    last = [r for r in out['metrics'] if r['quantity'] == 'reaction_normalized'][-1]
    assert abs(last['error'] - 100 * 0.02 / 1.02) < 1e-6 and last['within_limit'] is True
    assert 'reference_curve' in out['series']


def test_extract_detects_shrinking_plastic_zone_and_imbalance(tmp_path):
    def edit(path):
        lines = path.read_text().splitlines()
        cells = lines[5].split(',')
        cols = n08.PROBE_COLUMNS
        cells[cols.index('plastic_volume_m3')] = repr(1e-9)
        cells[cols.index('reaction_bottom_y_N')] = repr(-0.5 * float(cells[cols.index('reaction_punch_y_N')]))
        lines[5] = ','.join(cells)
        path.write_text('\n'.join(lines) + '\n')

    out = n08.extract(make_run(tmp_path, edit_probes=edit), CASE)
    assert find(out, 'plastic_zone_monotonic')['within_limit'] is False
    assert abs(find(out, 'force_balance')['observed'] - 0.5) < 1e-12
    assert find(out, 'force_balance')['within_limit'] is False


def test_extract_incomplete_run_blocks_late_stations(tmp_path):
    def edit(path):
        lines = path.read_text().splitlines()
        path.write_text('\n'.join(lines[:6]) + '\n')

    out = n08.extract(make_run(tmp_path, edit_probes=edit, complete=False), CASE)
    rows = [r for r in out['metrics'] if r['quantity'] == 'reaction_normalized']
    assert rows[0]['observed'] is not None and rows[-1]['note'].startswith('blocked: station beyond')
    assert any('run incomplete' in w for w in out['warnings'])


def test_extract_elastic_checks(tmp_path):
    def stress(ne, ngp, t):
        rng = np.random.default_rng(1)
        s = rng.normal(size=(ne, ngp, 6)) * 1e6 * t
        s[..., 2] = NU * (s[..., 0] + s[..., 1])
        return s

    out = n08.extract(make_run(tmp_path, material='elastic', n=4, stress=stress, elastic_reaction=True), CASE)
    assert out['variant'].startswith('elastic-hex8')
    k = find(out, 'elastic_stiffness')
    assert k['error'] < 1e-12 and k['within_limit'] is True
    assert find(out, 'elastic_linearity')['observed'] < 1e-12
    assert find(out, 'plane_strain_stress')['observed'] < 1e-15
    assert find(out, 'plastic_zone_monotonic')['note'].startswith('blocked')
    ref = tmp_path / 'ref.csv'
    ref.write_text('punch_displacement_m,reaction_normalized\n0,0\n1,1\n')
    r = [r for r in n08.extract(tmp_path / 'cpu-synthetic-elastic-hex8', CASE, reference_curve=ref)['metrics']
         if r['quantity'] == 'reaction_normalized'][0]
    assert 'not the reference model' in r['note']


def test_extract_perfect_limit_ratio(tmp_path):
    lo, hi = n08.LIMIT_BOUNDS[(4.0, 4.0)]
    for i, (pressure, error) in enumerate((((lo + hi) / 2, 0.0), (1.1 * hi, 10.0), (lo - 0.1 * hi, 10.0))):
        run = make_run(tmp_path / str(i), material='perfect', curve=lambda d: pressure / math.sqrt(3.0) + 0 * d)
        r = find(n08.extract(run, CASE), 'limit_pressure_ratio')
        assert r['observed'] == pytest.approx(pressure, rel=1e-12) and r['reference'] == [lo, hi]
        assert r['error'] == pytest.approx(error, abs=1e-9) and r['threshold'] is None


def test_extract_perfect_blocks_without_bounds(tmp_path, monkeypatch):
    monkeypatch.setattr(n08, 'LIMIT_BOUNDS', {})
    r = find(n08.extract(make_run(tmp_path, material='perfect', curve=lambda d: 2.0 + 0 * d), CASE),
             'limit_pressure_ratio')
    assert r['note'].startswith('blocked') and 'bounds_n08.py' in r['note']


# Limit analysis --------------------------------------------------------------------------------

def test_limit_bounds_bracket_the_deck_block():
    lo, hi = limit_load.lower_bound(4, 4, 5, 1.4), limit_load.upper_bound(4, 4, 5, 1.4)
    table = n08.LIMIT_BOUNDS[(4.0, 4.0)]
    assert lo <= table[0] < table[1] <= hi and hi / lo < 1.15


def test_limit_bounds_bracket_prandtl_on_a_large_block():
    prandtl = 2 + math.pi
    assert limit_load.lower_bound(10, 10, 5, 1.5) < prandtl < limit_load.upper_bound(10, 10, 5, 1.5)


def test_extract_refuses_other_material(tmp_path):
    run = make_run(tmp_path)
    d = yaml.safe_load((run / 'resolved.yaml').read_text())
    d['materials'][0]['Elastic']['E'] = 2e11
    (run / 'resolved.yaml').write_text(yaml.safe_dump(d))
    with pytest.raises(ValueError, match='E'):
        n08.extract(run, CASE)


def test_evaluate_cli(tmp_path, capsys):
    run = make_run(tmp_path)
    ref = tmp_path / 'ref.csv'
    ref.write_text('punch_displacement_m,reaction_normalized\n0,0\n2e-6,3.4\n')
    evaluate.main(['N08', str(run), '--reference-curve', str(ref)])
    assert (run / 'metrics.csv').exists() and (run / 'series_reaction_curve.csv').exists()
    m = json.loads((run / 'manifest.json').read_text())
    assert m['case_id'] == 'N08' and m['status'] == 'NOT_RUN'
    assert {'DEV-070', 'DEV-071'} <= set(m['deviation_ids'])
    with pytest.raises(SystemExit):
        evaluate.main(['V07', str(run), '--reference-curve', str(ref)])


def test_stations_are_step_ends_of_the_increment_study():
    for n in (20, 40, 80):
        steps = D_END * np.arange(1, n + 1) / n
        assert all(n08.on_step(steps, float(s)) == '' for s in PAR['displacement_stations_m']), n
    assert n08.on_step(np.array([1e-7, 2e-7]), 1.5e-7).startswith('; interpolated')
