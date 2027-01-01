"""V02 cylinder mesh, rotation boundary values, end resultants, finite-difference sweep and the
extractor on synthetic runs. No solver."""
import csv
import json
import math
from collections import Counter

import numpy as np
import pytest
import yaml

import compare_v02
import evaluate
import mesh_v02
import run_v02
from synth import case, deck
from vvlib import fem, io, v02

PAR = case('V02')['parameters']
R, L, MU = PAR['radius_m'], PAR['length_m'], PAR['mu_Pa']


# Mesh

@pytest.mark.parametrize('element', ['hex8', 'hex20'])
@pytest.mark.parametrize('level', [1, 2])
def test_mesh_counts_jacobians_and_sets(element, level):
    m = mesh_v02.build(level, element, R, L)
    assert (len(m.coords), len(m.conn)) == mesh_v02.expected_counts(level, element)
    fem.check_jacobians(m.coords, m.conn)
    # No two nodes coincide.
    order = np.lexsort(m.coords.T)
    gaps = np.linalg.norm(np.diff(m.coords[order], axis=0), axis=1)
    assert gaps.min() > 1e-6 * R
    r = np.hypot(m.coords[:, 0], m.coords[:, 1])
    z = m.coords[:, 2]
    assert set(m.nsets['fixed_end']) == set(np.flatnonzero(z == 0.0))
    assert set(m.nsets['rotated_end']) == set(np.flatnonzero(np.isclose(z, L, rtol=0, atol=1e-12 * L)))
    assert np.allclose(r[m.nsets['side']], R, rtol=1e-14)
    assert len(m.nsets['side']) == np.sum(r > R * (1 - 1e-9))
    assert np.all(np.isclose(z[m.nsets['mid_side']], L / 2))
    assert len(m.nsets['axis']) == len(np.unique(z))  # one axis node per node plane
    n_c, n_r, n_z = mesh_v02.divisions(level)
    ring = n_c * (1 if element == 'hex8' else 2)
    assert len(m.nsets['mid_side']) == 4 * ring


@pytest.mark.parametrize('element', ['hex8', 'hex20'])
def test_mesh_is_conforming(element):
    """Every element face is shared by two elements, except the boundary faces: both ends and the side."""
    m = mesh_v02.build(1, element, R, L)
    faces = Counter(frozenset(row[list(f)]) for row in m.corners for f in fem.FACES)
    assert set(faces.values()) <= {1, 2}
    n_c, n_r, n_z = mesh_v02.divisions(1)
    assert sum(1 for v in faces.values() if v == 1) == 2 * (n_c * n_c + 4 * n_r * n_c) + 4 * n_c * n_z


def test_mesh_volume_converges_and_hex20_edges_lie_on_the_circle():
    v8 = [mesh_v02.summary(mesh_v02.build(s, 'hex8', R, L), R, L)['volume_rel_error'] for s in (1, 2)]
    assert v8[0] < v8[1] < 0 and abs(v8[1]) < abs(v8[0]) / 3.5  # chordal section, second order
    m = mesh_v02.build(1, 'hex20', R, L)
    assert abs(mesh_v02.summary(m, R, L)['volume_rel_error']) < 1e-4
    # The outer mid-edge nodes are on the circle too: the side set holds corner and mid-edge nodes.
    n_c, n_r, n_z = mesh_v02.divisions(1)
    assert len(m.nsets['side']) == 4 * n_c * (n_z + 1) + 4 * n_c * (n_z + 1) + 4 * n_c * n_z


def test_mesh_round_trip(tmp_path):
    for element, etype in (('hex8', 'C3D8'), ('hex20', 'C3D20')):
        m = mesh_v02.build(1, element, R, L)
        path = mesh_v02.write_inp(tmp_path / f'{element}.inp', m)
        assert io.brick_type(path) == etype
        back = io.read_inp(path, etype)
        assert np.array_equal(back.coords, m.coords) and np.array_equal(back.conn, m.conn)
        assert {k: list(v) for k, v in back.nsets.items()} == {k: list(m.nsets[k]) for k in mesh_v02.NODE_SETS}
        assert list(back.elsets['bulk']) == list(range(len(m.conn)))


def test_levels_halve_the_element_size():
    for s in (1, 2, 4):
        n_c, n_r, n_z = mesh_v02.divisions(s)
        assert (n_c, n_r, n_z) == (4 * s, 2 * s, 8 * s)
    with pytest.raises(ValueError):
        mesh_v02.divisions(0)
    with pytest.raises(ValueError):
        mesh_v02.build(1, 'tet4')


# Rotation boundary values

def test_theta_path_and_legs():
    path = PAR['theta_rad']
    for t, want in ((0, 0), (0.5, 0.5), (1, 1), (1.25, 0.75), (2, 0), (2.5, -0.5), (3, -1), (4, -1)):
        assert v02.theta_path(t, path) == pytest.approx(want, abs=1e-15)
    assert [v02.leg_of(t, 3) for t in (0, 0.01, 1, 1.0 + 1e-6, 2, 2.5, 3)] == [0, 1, 1, 2, 2, 3, 3]


def test_rotation_displacement_is_a_rigid_rotation():
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.uniform(-R, R, 50), rng.uniform(-R, R, 50), np.full(50, L)])
    for theta in (1e-7, 0.3, 1.0, -1.0, math.pi):
        u = v02.rotation_displacement(X, theta)
        x = X + u
        assert np.allclose(np.hypot(x[:, 0], x[:, 1]), np.hypot(X[:, 0], X[:, 1]), rtol=1e-14, atol=1e-18)
        turn = np.angle((x[:, 0] + 1j * x[:, 1]) / (X[:, 0] + 1j * X[:, 1]))
        assert np.allclose(np.mod(turn - theta + math.pi, 2 * math.pi) - math.pi, 0.0, atol=1e-13)
        assert np.all(u[:, 2] == 0.0)
    # Small angles keep full relative accuracy: u = theta (-y, x) + O(theta^2).
    th = 1e-9
    u = v02.rotation_displacement(X, th)
    assert np.allclose(u[:, 0], -th * X[:, 1], rtol=1e-8) and np.allclose(u[:, 1], th * X[:, 0], rtol=1e-8)


def test_rotating_end_values_follow_the_path():
    end = object.__new__(run_v02.RotatingEnd)
    m = mesh_v02.build(1)
    rows = m.nsets['rotated_end']
    end.X, end.path = m.coords[rows], tuple(PAR['theta_rad'])
    theta, u = end.values(1.5)
    assert theta == pytest.approx(0.5)
    assert np.array_equal(u, v02.rotation_displacement(m.coords[rows], 0.5)[:, :2])


# End resultants and references

def test_end_resultants_use_current_lever_arms():
    rng = np.random.default_rng(2)
    X = np.column_stack([rng.uniform(-R, R, 30), rng.uniform(-R, R, 30), np.full(30, L)])
    c, fz = 3.0, rng.normal(size=30)
    f = np.column_stack([-c * X[:, 1], c * X[:, 0], fz])
    T, N = v02.end_resultants(X, f)
    assert T == pytest.approx(c * np.sum(X[:, 0] ** 2 + X[:, 1] ** 2)) and N == pytest.approx(fz.sum())
    # Rotating positions and forces together leaves the torque unchanged.
    th = 0.8
    rot = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
    T2, N2 = v02.end_resultants(X @ rot.T, f @ rot.T)
    assert T2 == pytest.approx(T, rel=1e-13) and N2 == pytest.approx(N, rel=1e-13)
    # With reference lever arms the rotated forces give a different torque.
    assert abs(v02.end_resultants(X, f @ rot.T)[0] - T) > 1e-3 * abs(T)


def test_reference_limits_integrate_the_shear_and_axial_stress():
    """T = int r tau dA with tau = mu k r; N = int sigma_zz dA with the incompressible neo-Hookean
    sigma_zz = sigma_rr = mu k^2 (r^2 - R^2) / 2 (traction-free side), which integrates to -pi mu R^4 k^2 / 4."""
    k = 1.0 / L
    r, w = np.polynomial.legendre.leggauss(20)
    r, w = 0.5 * R * (r + 1), 0.5 * R * w
    T = np.sum(w * 2 * math.pi * r * r * MU * k * r)
    N = np.sum(w * 2 * math.pi * r * MU * k * k * (r * r - R * R) / 2)
    assert v02.reference_torque(MU, R, k) == pytest.approx(T, rel=1e-13)
    assert v02.reference_axial(MU, R, k) == pytest.approx(N, rel=1e-13)
    assert v02.reference_axial(MU, R, -k) == v02.reference_axial(MU, R, k) < 0


# Finite-difference sweep

def _cubic():
    rng = np.random.default_rng(3)
    n = 12
    B = rng.normal(size=(n, n))
    A = B @ B.T + n * np.eye(n)
    free = np.ones(n, dtype=bool)
    free[:3] = False

    def residual(u):
        return A @ u + 0.5 * u ** 3

    u0 = rng.normal(size=n)
    return A, free, residual, u0


def test_fd_sweep_reaches_round_off_with_the_exact_tangent():
    A, free, residual, u0 = _cubic()
    v = v02.fd_direction(free, seed=4)
    assert np.all(v[~free] == 0.0) and np.abs(v).max() == 1.0
    kv = A @ v + 1.5 * u0 ** 2 * v
    rows = v02.fd_sweep(residual, u0, v, kv, PAR['epsilon_relative'], free, np.abs(u0).max())
    errs = [r['rel_error'] for r in rows]
    assert min(errs) < 1e-9
    # Truncation error falls as eps^2 at large eps; round-off rises at the smallest eps.
    assert errs[0] > 100 * errs[1] and errs[-1] > min(errs)
    assert rows[0]['step_m'] == pytest.approx(PAR['epsilon_relative'][0] * np.abs(u0).max())


def test_fd_sweep_detects_a_wrong_tangent_and_ignores_held_rows():
    A, free, residual, u0 = _cubic()
    v = v02.fd_direction(free, seed=5)
    wrong = A @ v  # the nonlinear term is missing
    rows = v02.fd_sweep(residual, u0, v, wrong, [1e-4, 1e-6], free, 1.0)
    assert min(r['rel_error'] for r in rows) > 1e-3
    exact = A @ v + 1.5 * u0 ** 2 * v
    exact[~free] += 1e6  # held entries are not compared
    assert min(r['rel_error'] for r in v02.fd_sweep(residual, u0, v, exact, [1e-5], free, 1.0)) < 1e-8


def test_fd_sweep_starts_every_probe_from_the_stored_state():
    seen = []
    u0 = np.array([1.0, 2.0])

    def residual(u):
        seen.append(u.copy())
        return 2 * u

    v02.fd_sweep(residual, u0, np.array([0.0, 1.0]), np.array([0.0, 2.0]), [1e-2, 1e-4], [False, True], 1.0)
    assert np.allclose([s[1] for s in seen], [2.01, 1.99, 2.0001, 1.9999]) and all(s[0] == 1.0 for s in seen)


def test_fd_times():
    assert run_v02.fd_times('auto', 40, 3) == [1 / 40, 1.0, 1.5, 3.0]
    assert run_v02.fd_times('none', 40, 3) == []
    assert run_v02.fd_times('1,20,20', 20, 3) == [0.05, 1.0]
    with pytest.raises(ValueError):
        run_v02.fd_times('0', 20, 3)


# Deck and driver helpers

def test_configure_sets_the_variant():
    d = run_v02.configure(deck('V02'), '/tmp/m.inp', 'hex20', 1e4, 80, 3, preconditioner='hp_multigrid', max_cuts=0)
    assert d['mesh']['element_type'] == 'hex20' and 'integration' not in d['mesh']
    he = d['materials'][0]['HyperElastic']
    assert he['kappa'] == pytest.approx(1e4 * he['mu']) and he['mu'] == MU
    t = d['solver']['time']
    assert (t['total'], t['n_steps']) == (3.0, 240) and t['dt'] == pytest.approx(3.0 / 240)
    assert d['solver']['mechanical']['hp_multigrid'] == {} and t['cutback'] == {'enabled': False}
    d = run_v02.configure(deck('V02'), '/tmp/m.inp', 'hex8', 100, 20, 3)
    assert d['mesh']['integration'] == 'full' and 'hp_multigrid' not in d['solver']['mechanical']


def test_deck_holds_the_rotated_end_and_the_case_values():
    d = deck('V02')
    held = {(b['region'], c) for b in d['boundary_conditions']['dirichlet'] for c in b['components']}
    assert held == {('fixed_end', 'x'), ('fixed_end', 'y'), ('fixed_end', 'z'), ('rotated_end', 'x'),
                    ('rotated_end', 'y'), ('rotated_end', 'z')}
    assert all(b['value'] == 0.0 for b in d['boundary_conditions']['dirichlet'])
    assert d['materials'][0]['HyperElastic']['mu'] == MU
    assert d['physics']['mechanics']['formulation'] == 'total_lagrangian'


def test_check_order():
    m = mesh_v02.build(1)
    assert run_v02.check_order(m.coords.copy(), m) == ''
    assert 'differ' in run_v02.check_order(m.coords[::-1], m)


# Extractor on synthetic runs

def make_run(tmp, name='cuda-synthetic-V02', kappa_ratio=1000, level=1, spl=4, t_scale=1.0, n_scale=1.0,
             fd_best=1e-9, total=None, branch='neo_hookean', tangent='deck', flips=None):
    """Synthetic run folder. Neo-Hookean: torque and axial force are the case limits times t_scale
    and n_scale. Plastic: the torque is the small-strain reference times t_scale and the axial
    force n_scale - 1 times 1 N. flips(j) gives branch_flips of sweep row j (default 0)."""
    run = tmp / name
    (run / 'results').mkdir(parents=True)
    mesh = mesh_v02.build(level)
    mesh_file = mesh_v02.write_inp(run / 'mesh' / 'v02.inp', mesh)
    plastic = branch == 'plastic'
    d = run_v02.configure(deck(v02.BRANCHES[branch]), mesh_file, 'hex8', None if plastic else kappa_ratio, spl, 3,
                          tangent=tangent)
    (run / 'resolved.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    info = dict(branch=branch, tangent=v02.tangent_of(d), level=level, element='hex8', radius_m=R, length_m=L,
                steps_per_leg=spl, theta_path_rad=PAR['theta_rad'])
    if plastic:
        info['material'] = v02.plastic_material(d)
    else:
        info.update(mu_Pa=MU, kappa_over_mu=kappa_ratio)
    (run / 'run_info.json').write_text(json.dumps(info))
    rows = [dict(step=-1, time_s=0.0, leg=0, theta_rad=0.0, converged=True)]
    n = 3 * spl if total is None else total
    times = [(s + 1) / spl for s in range(n)]
    if plastic:
        T_ss = v02.small_strain_torque_path(times, PAR['theta_rad'], R, L, **info['material'], substeps=40)
    for s, t in enumerate(times):
        th = v02.theta_path(t, PAR['theta_rad'])
        k = th / L
        if plastic:
            T_ref, N_ref = T_ss[s], 0.0
            T, N = t_scale * T_ref, n_scale - 1.0
        else:
            T_ref, N_ref = v02.reference_torque(MU, R, k), v02.reference_axial(MU, R, k)
            T, N = t_scale * T_ref, n_scale * N_ref
        rows.append(dict(step=s, time_s=t, leg=v02.leg_of(t, 3), theta_rad=th, twist_per_m=k, torque_Nm=T, axial_N=N,
                         torque_fixed_Nm=-T, axial_fixed_N=-N, torque_ref_Nm=T_ref, axial_ref_N=N_ref, bc_error_m=1e-19,
                         residual_free_N=1e-9, reaction_norm_N=1.0, radial_mid_rel=-1e-3 * th * th, converged=True,
                         iterations=3, newton_residual=1e-9, substeps=1, cuts=0, peeq_max=0.1 * t if plastic else 0.0))
    with open(run / 'probes.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(v02.PROBE_COLUMNS)
        for r in rows:
            w.writerow([repr(float(r.get(c, 0.0))) if isinstance(r.get(c, 0.0), float) else str(r.get(c, 0.0))
                        for c in v02.PROBE_COLUMNS])
    with open(run / 'fd_check.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(v02.FD_COLUMNS)
        for p, t in enumerate((1 / spl, 1.0), start=1):
            for j, eps in enumerate(PAR['epsilon_relative']):
                err = fd_best * 10 ** abs(j - 4)
                w.writerow([p, int(t * spl) - 1, t, v02.theta_path(t, PAR['theta_rad']), eps, eps * 1e-3, err, 1.0,
                            1.0, 1e-3, p - 1, 0 if flips is None else flips(j), 1])
    return run


def rows_by(ext):
    return {(r['quantity'], r['variant']): r for r in ext['metrics']}


def test_extract_exact_limits_pass(tmp_path):
    ext = v02.extract(make_run(tmp_path), case('V02'))
    rows = rows_by(ext)
    for theta, leg in ((1, 1), (-1, 3)):
        var = f'theta={theta:g} rad (end of leg {leg})'
        assert rows[('limit_torque', var)]['error'] == pytest.approx(0.0, abs=1e-12)
        assert rows[('limit_torque', var)]['within_limit'] is True
        assert rows[('limit_axial_force', var)]['within_limit'] is True
    assert rows[('torque_after_return', 'theta=0 rad (end of leg 2)')]['observed'] == 0.0
    assert rows[('torque_reversal_asymmetry', 'theta=+1 against -1 rad')]['error'] == pytest.approx(0.0, abs=1e-12)
    fd = rows[('consistent_min_relative_Kv_error', 'largest over the probed states')]
    assert fd['observed'] == pytest.approx(1e-9) and fd['within_limit'] is True
    assert ext['warnings'] == []
    assert len(ext['series']['probes']) == 12 and len(ext['series']['fd_check']) == 14


def test_extract_flags_limit_errors_and_a_poor_tangent(tmp_path):
    ext = v02.extract(make_run(tmp_path, t_scale=1.03, n_scale=0.9, fd_best=1e-5), case('V02'))
    rows = rows_by(ext)
    var = 'theta=1 rad (end of leg 1)'
    assert rows[('limit_torque', var)]['error'] == pytest.approx(3.0)
    assert rows[('limit_torque', var)]['within_limit'] is False
    assert rows[('limit_axial_force', var)]['error'] == pytest.approx(10.0)
    assert rows[('limit_axial_force', var)]['within_limit'] is False
    assert rows[('consistent_min_relative_Kv_error', 'largest over the probed states')]['within_limit'] is False


def test_extract_refuses_a_partial_run_and_warns_on_other_kappa(tmp_path):
    with pytest.raises(ValueError, match='partial'):
        v02.extract(make_run(tmp_path, total=5), case('V02'))
    ext = v02.extract(make_run(tmp_path, name='cuda-k', kappa_ratio=500), case('V02'))
    assert any('kappa / mu = 500' in w for w in ext['warnings'])


def test_extract_without_fd_rows_blocks_the_tangent_check(tmp_path):
    run = make_run(tmp_path)
    (run / 'fd_check.csv').unlink()
    rows = rows_by(v02.extract(run, case('V02')))
    assert rows[('consistent_min_relative_Kv_error', '')]['note'].startswith('blocked')


def test_evaluate_writes_metrics(tmp_path, capsys):
    run = make_run(tmp_path)
    evaluate.main(['V02', str(run)])
    assert (run / 'metrics.csv').exists() and (run / 'series_probes.csv').exists()
    manifest = json.loads((run / 'manifest.json').read_text())
    assert manifest['status'] == 'NOT_RUN' and manifest['case_id'] == 'V02'
    assert 'status NOT_RUN' in capsys.readouterr().out


def test_trend_table_and_changes(tmp_path):
    runs = []
    for name, lev, kr, ts in (('a', 1, 100, 1.05), ('b', 2, 100, 1.02), ('c', 2, 1000, 1.01)):
        run = make_run(tmp_path, name=f'cuda-{name}', level=lev, kappa_ratio=kr, t_scale=ts)
        runs.append((name, v02.extract(run, case('V02')), json.loads((run / 'run_info.json').read_text())))
    rows = {r['run']: r for r in compare_v02.add_changes(v02.trend_table(runs))}
    assert rows['b']['change_torque_err_pct'] == pytest.approx(2.0 - 5.0)
    assert rows['a']['change_torque_err_pct'] is None
    assert rows['c']['kappa_change_torque_err_pct'] == pytest.approx(1.0 - 2.0)
    assert rows['c']['change_torque_err_pct'] is None


# Plastic branch

CARD = dict(E=200.0e9, nu=0.29, sigma0=250.0e6, K=500.0e6, n=0.25)


def test_plastic_deck_is_demo_10_on_the_rotating_end():
    d = deck('V02_plastic')
    assert d['name'] == 'V02_plastic' and v02.branch_of(d) == 'plastic'
    assert v02.plastic_material(d) == {**CARD, 'p0': 1e-4}
    m = d['materials'][0]
    assert m['type'] == 'PowerLawSimp' and m['Elastic']['rho'] == 7850.0 and m['Thermal']['QT_factor'] == 0.0
    mech = d['physics']['mechanics']
    assert (mech['formulation'], mech['analysis_type'], mech['geometric_stiffness'], mech['tl_tangent']) == (
        'total_lagrangian', 'quasi_static', True, 'consistent')
    assert d['solver']['mechanical']['linear_solver'] == 'fgmres'
    held = {(b['region'], c) for b in d['boundary_conditions']['dirichlet'] for c in b['components']}
    assert held == {(e, c) for e in ('fixed_end', 'rotated_end') for c in 'xyz'}
    assert d['boundary_conditions']['dirichlet'] == deck('V02')['boundary_conditions']['dirichlet']


def test_configure_plastic_sets_the_tangent_and_refuses_kappa():
    for tangent in v02.TANGENTS:
        d = run_v02.configure(deck('V02_plastic'), '/tmp/m.inp', 'hex8', None, 20, 3, tangent=tangent)
        assert d['physics']['mechanics']['tl_tangent'] == tangent
        assert d['solver']['mechanical']['linear_solver'] == 'fgmres'
        assert d['solver']['mechanical']['preconditioner'] == 'hp_multigrid'
        assert d['solver']['time']['n_steps'] == 60
    with pytest.raises(ValueError, match='HyperElastic'):
        run_v02.configure(deck('V02_plastic'), '/tmp/m.inp', 'hex8', 100, 20, 3)
    d = run_v02.configure(deck('V02'), '/tmp/m.inp', 'hex8', None, 20, 3)
    assert d['materials'][0]['HyperElastic']['kappa'] == deck('V02')['materials'][0]['HyperElastic']['kappa']


def test_driver_refuses_kappa_on_the_plastic_branch():
    with pytest.raises(SystemExit):
        run_v02.main(['--branch', 'plastic', '--kappa-ratio', '100', '--dry-run'])


# Solver settings of the plastic branch

def plastic(**kw):
    return run_v02.configure(deck('V02_plastic'), '/tmp/m.inp', 'hex8', None, 20, 3, **kw)


DEV051 = dict(type='newton_krylov', linear_solver='gmres', preconditioner='diagonal', rtol=1e-10, atol=1e-8,
              maxiter=40, line_search='armijo', nk_eta_choice='constant', nk_eta_constant=1e-4,
              nk_krylov_maxiter=2000, nk_krylov_restart=100, load_predictor='tangent')


def test_plastic_deck_uses_multigrid_and_diagonal_restores_the_first_block():
    mech = deck('V02_plastic')['solver']['mechanical']
    assert (mech['linear_solver'], mech['preconditioner'], mech['hp_multigrid']) == ('fgmres', 'hp_multigrid', {})
    changed = ('linear_solver', 'preconditioner', 'line_search')
    assert mech['line_search'] == 'none'
    assert {k: v for k, v in mech.items() if k not in (*changed, 'hp_multigrid')} == {
        k: v for k, v in DEV051.items() if k not in changed}
    assert plastic(preconditioner='diagonal', linear_solver='gmres',
                   mechanical_options=[('line_search', 'armijo')])['solver']['mechanical'] == DEV051


def test_parse_option():
    assert run_v02.parse_option('nk_eta_constant=1e-6') == ('nk_eta_constant', 1e-6)
    assert isinstance(run_v02.parse_option('nk_eta_constant=1e-6')[1], float)
    assert run_v02.parse_option('maxiter=60') == ('maxiter', 60)
    assert run_v02.parse_option('nk_krylov_restart=50') == ('nk_krylov_restart', 50)
    assert run_v02.parse_option('line_search=none') == ('line_search', 'none')
    assert run_v02.parse_option(' hp_multigrid.flag = TRUE ') == ('hp_multigrid.flag', True)
    for bad in ('maxiter', '=3', 'maxiter=', 'a..b=1', 'rtol=1e-8', 'nk_krylov_maxiter=50', 'preconditioner.x=1'):
        with pytest.raises(ValueError):
            run_v02.parse_option(bad)


def test_configure_mechanical_options():
    m = plastic(mechanical_options=[('nk_eta_choice', 'eisenstat_walker'), ('line_search', 'none'),
                                    ('maxiter', 60)])['solver']['mechanical']
    assert (m['nk_eta_choice'], m['line_search'], m['maxiter']) == ('eisenstat_walker', 'none', 60)
    # The option name is passed on unchecked; the solver's ConfigLoader judges it.
    m = plastic(mechanical_options=[('hp_multigrid.levels', 3)])['solver']['mechanical']
    assert m['preconditioner'] == 'hp_multigrid' and m['hp_multigrid'] == {'levels': 3}
    with pytest.raises(ValueError, match='hp_multigrid'):
        plastic(preconditioner='diagonal', mechanical_options=[('hp_multigrid.levels', 3)])
    assert 'hp_multigrid' not in plastic(preconditioner='block_jacobi')['solver']['mechanical']
    with pytest.raises(ValueError, match='--rtol'):
        plastic(mechanical_options=[('rtol', 1e-8)])
    with pytest.raises(ValueError, match='not a block'):
        plastic(mechanical_options=[('line_search.x', 1)])


def test_three_tangents_share_the_solver_settings():
    opts = [('line_search', 'none'), ('hp_multigrid.levels', 3)]
    decks = [plastic(tangent=t, mechanical_options=opts) for t in v02.TANGENTS]
    assert len({v02.solver_digest(d['solver']['mechanical']) for d in decks}) == 1
    assert [v02.tangent_of(d) for d in decks] == list(v02.TANGENTS)
    for d in decks[1:]:  # the tangent flag changes nothing else
        d['physics']['mechanics']['tl_tangent'] = decks[0]['physics']['mechanics']['tl_tangent']
        assert d == decks[0]


def test_driver_refuses_bad_solver_options():
    for argv in (['--mechanical-option', 'rtol=1e-8'], ['--mechanical-option', 'line_search'],
                 ['--mechanical-option', 'preconditioner=diagonal'], ['--linear-solver', 'bicgstab']):
        with pytest.raises(SystemExit):
            run_v02.main(['--branch', 'plastic', '--dry-run'] + argv)


def test_solver_digest_and_mismatches():
    m = deck('V02_plastic')['solver']['mechanical']
    assert v02.solver_digest(m) == v02.solver_digest(dict(reversed(list(m.items()))))
    assert v02.solver_digest(m) != v02.solver_digest(dict(m, nk_krylov_restart=50))
    assert v02.solver_digest(m) != v02.solver_digest(dict(m, hp_multigrid={'levels': 3}))
    row = dict(branch='plastic', element='hex8', level=1, steps_per_leg=20)
    rows = [dict(row, run='c', tangent='consistent', solver_id='aaa'),
            dict(row, run='s', tangent='symmetric', solver_id='aaa'),
            dict(row, run='c40', tangent='consistent', steps_per_leg=40, solver_id='bbb')]
    assert v02.solver_mismatches(rows) == []
    rows[1]['solver_id'] = 'bbb'
    (msg,) = v02.solver_mismatches(rows)
    assert 'different solver settings' in msg and 's (symmetric, bbb)' in msg and 'level 1, 20 steps' in msg
    rows[1]['solver_id'] = None
    assert 'not recorded for s' in v02.solver_mismatches(rows)[0]


def test_small_strain_torque_elastic_and_reverse_elastic():
    G = v02.shear_modulus(CARD['E'], CARD['nu'])
    J = math.pi * R ** 4 / 2
    gamma_y = CARD['sigma0'] / math.sqrt(3) / G
    th_y = gamma_y * L / R  # first yield at the surface
    T = v02.small_strain_torque_path([0.5 * th_y], (0.0, 1.0), R, L, **CARD)[0]
    assert T == pytest.approx(G * J * 0.5 * th_y / L, rel=1e-12)
    # Load to twice the first-yield twist, unload by a small amount: the unloading is elastic.
    path = (0.0, 2 * th_y, 1.9 * th_y)
    T1, T2 = v02.small_strain_torque_path([1.0, 2.0], path, R, L, **CARD)
    assert T1 < G * J * 2 * th_y / L
    assert T1 - T2 == pytest.approx(G * J * 0.1 * th_y / L, rel=1e-9)


def test_small_strain_torque_perfect_plastic_limit_and_step_independence():
    card = dict(CARD, K=0.0)
    T = v02.small_strain_torque_path([1.0], (0.0, 1.0), R, L, **card, n_radius=400)[0]
    T_fp = 2 * math.pi * R ** 3 * CARD['sigma0'] / (3 * math.sqrt(3))
    assert T == pytest.approx(T_fp, rel=1e-3) and T < T_fp
    times = [1.0, 2.0, 3.0]
    a = v02.small_strain_torque_path(times, PAR['theta_rad'], R, L, **CARD, substeps=10)
    b = v02.small_strain_torque_path(times, PAR['theta_rad'], R, L, **CARD, substeps=300)
    assert np.allclose(a, b, rtol=1e-10)
    # Isotropic hardening of the first leg: the reverse torque is larger in magnitude; a residual
    # torque of the opposite sign remains at theta = 0.
    assert a[2] < 0 < a[0] and abs(a[2]) > abs(a[0]) and a[1] < 0
    with pytest.raises(ValueError):
        v02.small_strain_torque_path([2.0, 1.0], PAR['theta_rad'], R, L, **CARD)


def test_shear_return_lands_on_the_yield_surface():
    G = v02.shear_modulus(CARD['E'], CARD['nu'])
    tau_tr = np.array([1e8, 3e8, -6e8, 2e9])
    pe_n = np.array([0.0, 0.0, 0.01, 0.2])
    tau, pe = v02._shear_return(tau_tr, pe_n, G, CARD['sigma0'], CARD['K'], CARD['n'])
    assert tau[0] == tau_tr[0] and pe[0] == 0.0  # elastic
    flow = v02.flow_stress(pe[1:], CARD['sigma0'], CARD['K'], CARD['n'])
    assert np.allclose(math.sqrt(3) * np.abs(tau[1:]), flow, rtol=1e-12)
    assert np.all(np.sign(tau) == np.sign(tau_tr)) and np.all(pe >= pe_n)


def test_fd_sweep_counts_branch_flips():
    n = 6
    A = np.eye(n) * 2.0
    last = {}

    def residual(u):
        last['u'] = u.copy()
        return A @ u + 5.0 * np.maximum(u - 1.0, 0.0)

    def branch():
        return last['u'] > 1.0

    u0 = np.array([1.0 + 1e-6, 0.5, 0.2, 0.3, 0.1, 0.4])  # first entry just past the kink
    v = np.ones(n)
    kv = A @ v + 5.0 * (u0 > 1.0) * v
    rows = v02.fd_sweep(residual, u0, v, kv, [1e-2, 1e-8], np.ones(n, dtype=bool), 1.0, branch)
    assert rows[0]['branch_flips'] == 1 and rows[0]['rel_error'] > 1e-2
    assert rows[1]['branch_flips'] == 0 and rows[1]['rel_error'] < 1e-7
    assert all(r['branch_flips'] == 0 for r in v02.fd_sweep(residual, u0, v, kv, [1e-2], np.ones(n, bool), 1.0))


def test_extract_plastic_consistent(tmp_path):
    run = make_run(tmp_path, name='cuda-plastic', branch='plastic', t_scale=1.02, n_scale=3.0, fd_best=1e-9,
                   flips=lambda j: int(j < 2))
    ext = v02.extract(run, case('V02'))
    assert ext['variant'] == 'plastic' and ext['warnings'] == []
    rows = rows_by(ext)
    assert not any(q.startswith('limit_') for q, _ in rows)
    for leg, th in ((1, 1), (3, -1)):
        r = rows[('small_strain_torque', f'theta={th:g} rad (end of leg {leg})')]
        assert r['threshold'] is None and r['within_limit'] is None
        assert r['observed'] == pytest.approx(1.02 * r['reference'])
    peak = max(abs(rows[('small_strain_torque', v)]['reference']) for v in
               ('theta=1 rad (end of leg 1)', 'theta=0 rad (end of leg 2)', 'theta=-1 rad (end of leg 3)'))
    r1 = rows[('small_strain_torque', 'theta=1 rad (end of leg 1)')]
    assert r1['error'] == pytest.approx(100 * 0.02 * abs(r1['reference']) / peak)
    assert rows[('axial_force', 'theta=1 rad (end of leg 1)')]['observed'] == pytest.approx(2.0)
    assert rows[('peeq_max', 'theta=-1 rad (end of leg 3)')]['observed'] == pytest.approx(0.3)
    ratio = rows[('reverse_to_forward_torque_ratio', 'theta=-1 against +1 rad')]
    assert ratio['observed'] == pytest.approx(ratio['reference']) and ratio['reference'] > 1
    fd = rows[('consistent_min_relative_Kv_error', 'largest over the probed states')]
    # The rows across a yield transition (j = 0, 1: errors 1e-5, 1e-6) are left out; best at j = 4.
    assert fd['observed'] == pytest.approx(1e-9) and fd['threshold'] == 1e-7 and fd['within_limit'] is True
    assert 'left out across a yield transition' in rows[('consistent_min_relative_Kv_error',
                                                         'probe 1: step 0, theta=0.25 rad')]['note']
    assert rows[('newton_iterations_total', '')]['observed'] == 36


def test_extract_plastic_other_tangent_has_no_limit_and_all_flips_block(tmp_path):
    run = make_run(tmp_path, name='cuda-plastic-sym', branch='plastic', tangent='symmetric', fd_best=1e-4)
    rows = rows_by(v02.extract(run, case('V02')))
    fd = rows[('tangent_min_relative_Kv_error', 'largest over the probed states')]
    assert fd['threshold'] is None and fd['within_limit'] is None and 'tl_tangent symmetric' in fd['note']
    assert ('consistent_min_relative_Kv_error', 'largest over the probed states') not in rows
    run = make_run(tmp_path, name='cuda-plastic-flip', branch='plastic', flips=lambda j: 1)
    rows = rows_by(v02.extract(run, case('V02')))
    assert rows[('consistent_min_relative_Kv_error', 'probe 1: step 0, theta=0.25 rad')]['note'].startswith(
        'blocked: every step')


def test_evaluate_and_trend_table_plastic(tmp_path, capsys):
    runs = []
    for name, tangent, spl in (('c20', 'consistent', 4), ('c40', 'consistent', 8), ('s20', 'symmetric', 4)):
        run = make_run(tmp_path, name=f'cuda-{name}', branch='plastic', tangent=tangent, spl=spl)
        runs.append((name, v02.extract(run, case('V02')), json.loads((run / 'run_info.json').read_text())))
    evaluate.main(['V02', str(tmp_path / 'cuda-c20')])
    manifest = json.loads((tmp_path / 'cuda-c20' / 'manifest.json').read_text())
    assert manifest['status'] == 'NOT_RUN' and manifest['case_id'] == 'V02'
    assert 'small_strain_torque' in (tmp_path / 'cuda-c20' / 'metrics.csv').read_text()
    rows = compare_v02.add_changes(v02.trend_table(runs))
    assert [r['run'] for r in rows] == ['c20', 'c40', 's20']
    c20 = rows[0]
    assert c20['torque_p1_Nm'] > 0 > c20['torque_m1_Nm'] and c20['newton_total'] == 36
    assert rows[1]['spl_change_torque_p1_Nm'] == pytest.approx(rows[1]['torque_p1_Nm'] - c20['torque_p1_Nm'])
    assert c20['spl_change_torque_p1_Nm'] is None
    assert c20['solver_id'] is None  # run_info without mechanical_solver_sha256
    neo = make_run(tmp_path, name='cuda-neo')
    with pytest.raises(ValueError, match='separately'):
        v02.trend_table(runs + [('neo', v02.extract(neo, case('V02')), json.loads((neo / 'run_info.json')
                                                                                  .read_text()))])


def test_compare_warns_when_tangents_differ_in_solver_settings(tmp_path, capsys):
    a = make_run(tmp_path, name='cuda-c', branch='plastic', tangent='consistent')
    b = make_run(tmp_path, name='cuda-s', branch='plastic', tangent='symmetric')
    compare_v02.main([str(a), str(b)])
    out = capsys.readouterr().out
    assert 'solver settings' not in out
    want = v02.solver_digest(yaml.safe_load((a / 'resolved.yaml').read_text())['solver']['mechanical'])[:12]
    assert want in out  # solver_id column, from resolved.yaml
    d = yaml.safe_load((b / 'resolved.yaml').read_text())
    d['solver']['mechanical']['preconditioner'] = 'diagonal'
    del d['solver']['mechanical']['hp_multigrid']
    (b / 'resolved.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    compare_v02.main([str(a), str(b)])
    assert 'tangents run with different solver settings' in capsys.readouterr().out


def test_flow_stress_is_the_card_with_its_strain_shift():
    s0, K, n = CARD['sigma0'], CARD['K'], CARD['n']
    assert v02.flow_stress(0.0, s0, K, n) == s0
    assert v02.flow_stress(0.1, s0, K, n) == pytest.approx(s0 + K * ((0.1 + 1e-4) ** n - 0.1), rel=1e-14)  # 1e-4 ** 0.25 = 0.1
    assert v02.flow_stress(0.1, s0, K, 1.0) == pytest.approx(s0 + 0.1 * K, rel=1e-14)
    assert v02.flow_stress(0.1, s0, K, n, p0=1e-30) == pytest.approx(s0 + K * 0.1 ** n, rel=1e-6)


def test_plastic_reference_reproduces_the_converged_solver_torque():
    """HEX20 level 2, 40 steps per leg, GB10: torque in N m at 1, 0 and -1 rad."""
    T = v02.small_strain_torque_path([1.0, 2.0, 3.0], (0.0, 1.0, 0.0, -1.0), R, L, **CARD)
    assert T == pytest.approx([73.0156, -80.9561, -86.5112], rel=1e-4)
