"""V06a mesh writer, probe layout and extractor on synthetic runs built from beam theory. No solver."""
import csv
import importlib.util
import json
import math
import subprocess
import sys
import types

import numpy as np
import pytest
import yaml

import compare_v06a
import mesh_v06a
import run_v06a
from synth import case, deck, find
from vvlib import fem, io, v06a

PAR = case('V06a')['parameters']
DIMS = PAR['proposed_dimensions_m']
E, GIC = PAR['E_Pa'], PAR['GIc_J_m2']
B, H, A0 = DIMS['width'], DIMS['arm_thickness'], DIMS['initial_crack']
EI = E * B * H ** 3 / 12
C0 = 2 * A0 ** 3 / (3 * EI)
S = math.sqrt(GIC * B * EI)
PC = S / A0
DX = 0.005


def history(n=400, fac=2.0, pz=8.0, onset=0.5, p_scale_elastic=1.0, d_full_scale=1.0, model_err=0.0, p_scale=1.0,
            zone=0.0):
    """Probe rows (half-width values) of an ideal DCB: linear up to P_c, then the beam-theory
    propagation branch P = sqrt(G_Ic b E I) / a with the energy of the new crack dissipated.
    `zone` (m^2, half width) is a partly separated equivalent area ahead of the crack during
    propagation, dissipated at G_Ic but not fully separated."""
    nan = float('nan')
    rows = [dict(step=-1, time_s=0.0, opening_m=0.0, a_m=A0, a_row_min_m=A0, x_damage_tip_m=nan,
                 converged=True, iterations=0, substeps=0, cuts=0)]
    for k in range(n):
        t = (k + 1) / n
        d = 0.003 * t
        a = max(A0, math.sqrt(3 * EI * d / (2 * S)))
        prop = a > A0
        P = (S / a if prop else p_scale_elastic * d / C0) * p_scale
        area = (a - A0) * B / fac
        e_bulk = 0.5 * P * d / fac
        diss = GIC * area
        extra = zone if prop else 0.0
        dmg = 0.0 if d < onset * PC * C0 else (1.0 if prop else 0.5)
        hot = dmg > 0
        rows.append(dict(step=k, time_s=t, opening_m=d, P_upper_N=P / fac, P_lower_N=-P / fac, Rx_upper_N=0.0,
                         Rx_lower_N=0.0, residual_free_N=1e-9, W_ext_J=e_bulk + diss + GIC * extra, E_bulk_J=e_bulk,
                         E_coh_J=0.0, W_coh_J=diss + GIC * extra, D_local_J=diss + GIC * extra,
                         D_full_J=d_full_scale * diss, A_full_m2=area, A_eq_m2=area + extra,
                         damage_model_err=model_err, damage_max=dmg, a_m=a, a_row_min_m=a,
                         x_damage_tip_m=a + pz * DX if hot else nan, pz_elements=pz if hot else 0.0,
                         pz_elements_row_min=pz if hot else 0.0, converged=True, iterations=3,
                         newton_residual=1e-9, substeps=1, cuts=0))
    return rows


def make_dcb_run(tmp, name='cpu-synthetic-V06a', rows=None, mesh_kw=None, written=(0, 99, 199, 299, 399), edit=None):
    run = tmp / name
    (run / 'results').mkdir(parents=True)
    m = mesh_v06a.build(DX, nz=2, ny=1, **(mesh_kw or {}))
    mesh_file = mesh_v06a.write_inp(run / 'mesh' / 'dcb.inp', m)
    d = deck('V06a')
    d['mesh']['file'] = str(mesh_file)
    if edit is not None:
        edit(d)
    (run / 'resolved.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    rows = history() if rows is None else rows
    with open(run / 'probes.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(run_v06a.COLUMNS)
        for r in rows:
            w.writerow([repr(float(r.get(c, 0.0))) if isinstance(r.get(c, 0.0), float) else str(r.get(c, 0.0))
                        for c in run_v06a.COLUMNS])
    n = len(m['coords'])
    by_step = {int(r['step']): r for r in rows}
    for k in written:
        if k not in by_step:
            continue
        u = np.zeros((n, 3))
        u[n // 2:, 2] = by_step[k]['opening_m']
        io.write_npz_step(run / 'results', k, by_step[k]['time_s'], 1.0 / 400, {'displacement': u})
    (run / 'run_info.json').write_text(json.dumps(dict(dx_m=DX, n_steps=400, K_Pa_m=1e14,
                                                       damage_full=run_v06a.DAMAGE_FULL)))
    return run


def bilinear_point(delta, K):
    """Bilinear law under monotone opening delta (m): secant damage, traction (Pa), work done and
    energy held (J/m^2), from sigma_n, G_Ic and K of the case."""
    s = PAR['sigma_n_Pa']
    d0, df = s / K, 2 * GIC / s
    if delta <= d0:
        return 0.0, K * delta, 0.5 * K * delta ** 2, 0.5 * K * delta ** 2
    T = s * max(df - delta, 0.0) / (df - d0)
    dd = min(delta, df)
    W = 0.5 * s * d0 + s / (df - d0) * (df * (dd - d0) - (dd ** 2 - d0 ** 2) / 2)
    return 1.0 - T / (K * delta), T, W, 0.5 * T * delta


def no_nonfinite_rows(out):
    """Every row with a value has finite observed, reference and error values."""
    for r in out['metrics'] if isinstance(out, dict) else out:
        if r['observed'] is not None:
            for k in ('observed', 'reference', 'error'):
                assert r[k] is None or math.isfinite(r[k]), (r['quantity'], r['variant'], k)


# Mesh -------------------------------------------------------------------------------------------

def test_mesh_counts_of_the_study_levels():
    assert [mesh_v06a.sizes(dx)['nodes'] for dx in (5e-4, 2.5e-4, 1.25e-4)] == [4338, 8658, 17298]
    assert [mesh_v06a.sizes(dx)['cohesive'] for dx in (5e-4, 2.5e-4, 1.25e-4)] == [320, 640, 1280]
    with pytest.raises(ValueError):
        mesh_v06a.build(7e-4)
    with pytest.raises(ValueError):
        mesh_v06a.build(5e-4, nz=3)


def test_mesh_file_cohesive_block_and_sets(tmp_path):
    m = mesh_v06a.build(5e-4)
    mesh, q, qsets = v06a.read_mesh(mesh_v06a.write_inp(tmp_path / 'dcb.inp', m))
    nc = len(m['coh_bottom'])
    assert len(mesh.coords) == 4338 and len(mesh.conn) == 2 * 240 * 2 * 2 and len(q) == 2 * nc
    assert np.array_equal(qsets['COHESIVE_QUAD4'], np.arange(nc))
    assert np.array_equal(qsets['COHESIVE_QUAD4_top'], np.arange(nc, 2 * nc))
    assert np.array_equal(mesh.elsets['region_0'], np.arange(len(mesh.conn)))
    fem.check_jacobians(mesh.coords, mesh.conn)
    X = mesh.coords
    bot, top = q[:nc], q[nc:]
    assert np.array_equal(X[bot], X[top]) and not np.intersect1d(bot, top).size
    n = np.cross(X[bot[:, 1]] - X[bot[:, 0]], X[bot[:, 3]] - X[bot[:, 0]])
    assert np.all(n[:, 2] > 0)
    assert np.allclose(X[bot][..., 2], 0.0) and np.isclose(X[bot][..., 0].min(), A0)
    for name, z in (('lower_line', -H / 2), ('upper_line', H / 2)):
        rows = mesh.nsets[name]
        assert np.allclose(X[rows, 0], 0.0) and np.allclose(X[rows, 2], z) and len(rows) == 3
    assert np.allclose(X[mesh.nsets['side_sym'], 1], 0.0) and np.isclose(np.ptp(X[:, 1]), B / 2)
    # Lower faces belong to the lower arm, upper faces to the upper arm.
    lower_nodes = np.unique(mesh.conn[np.all(X[mesh.conn][..., 2] <= 0, axis=1)])
    assert np.isin(bot, lower_nodes).all() and not np.isin(top, lower_nodes).any()


def test_constrained_mask_follows_the_deck():
    m = mesh_v06a.build(0.01, ny=1)
    mask = run_v06a.constrained_mask(len(m['coords']), deck('V06a'), m['nsets'])
    lo, up, sym = (m['nsets'][k] for k in ('lower_line', 'upper_line', 'side_sym'))
    assert mask[lo][:, [0, 2]].all() and mask[up][:, [0, 2]].all() and mask[sym, 1].all()
    # The line conditions hold x and z, the symmetry plane y, so no DOF is counted twice.
    assert mask.sum() == 2 * len(lo) + 2 * len(up) + len(sym)


def schema_accepts(d, path):
    """Exit state of the solver's ConfigLoader on deck `d`, written to `path`, in a process of its own."""
    path.write_text(yaml.safe_dump(d, sort_keys=False))
    code = ('import sys, yaml\nfrom tifem.Sim_managers.config.loader import ConfigLoader\n'
            'm = ConfigLoader.from_dict(yaml.safe_load(open(sys.argv[1]))).solver.mechanical\n'
            'print("solver", m.linear_solver, m.preconditioner)\n')
    return subprocess.run([sys.executable, '-c', code, str(path)], capture_output=True, text=True, check=False)


@pytest.mark.parametrize('case', ['V06a', 'V06b', 'V06c'])
def test_direct_solver_takes_no_preconditioner(case):
    plain = run_v06a.configure(deck(case), 2.5e-4, 400)
    d = deck(case)
    d.pop('allow_experimental')
    d = run_v06a.configure(d, 2.5e-4, 400, linear_solver='direct')
    assert d['allow_experimental'] is True
    mech = d['solver']['mechanical']
    assert (mech['linear_solver'], mech['preconditioner']) == ('direct', 'none')
    # Nothing else of the deck changes.
    mech.update(linear_solver='cg', preconditioner='diagonal')
    assert d == plain


@pytest.mark.skipif(importlib.util.find_spec('tifem') is None, reason='TiFEM not installed')
@pytest.mark.parametrize('case', ['V06a', 'V06b', 'V06c'])
def test_direct_solver_passes_the_solver_schema(case, tmp_path):
    d = run_v06a.configure(deck(case), 2.5e-4, 400, linear_solver='direct')
    run = schema_accepts(d, tmp_path / 'deck.yaml')
    assert run.returncode == 0, run.stderr[-2000:]
    assert 'solver direct none' in run.stdout


def test_drivers_pass_the_direct_option_on(monkeypatch):
    """run_v06a, run_v06b and run_v06c read the option and give it to configure."""
    import run_v06b
    import run_v06c

    class Seen(Exception):
        pass

    def stop(d, dx, n_steps, **options):
        raise Seen(options['linear_solver'])

    for module in (run_v06a, run_v06b):     # run_v06c runs through run_v06b.drive
        monkeypatch.setattr(module, 'configure', stop)
    for name in ('taichi', 'tifem', 'tifem.Sim_managers', 'tifem.Sim_managers.config',
                 'tifem.Sim_managers.config.loader', 'tifem.Sim_managers.unified_manager'):
        module = types.ModuleType(name)
        module.ConfigLoader = module.UnifiedSimManager = None
        monkeypatch.setitem(sys.modules, name, module)
    for main, options in ((run_v06a.main, []), (run_v06b.main, []),
                          (run_v06c.main, ['--lever', 'beam', '--load-path', 'refined'])):
        with pytest.raises(Seen, match='direct'):
            main(['--dx', '5e-3', '--ny', '1', '--linear-solver', 'direct', *options])


def test_deck_solver_settings_and_variant_options():
    d = run_v06a.configure(deck('V06a'), 5e-4, 800)
    mech, tm = d['solver']['mechanical'], d['solver']['time']
    assert mech['linear_solver'] == 'cg' and mech['preconditioner'] == 'diagonal'
    assert mech['nk_krylov_maxiter'] == 20000 and 'nk_krylov_restart' not in mech
    assert tm['n_steps'] == 800 and tm['dt'] == pytest.approx(1 / 800)
    assert tm['cutback']['enabled'] is True and tm['cutback']['max_cuts'] == 2
    # Backtracking search: full Newton steps can jump to the fully debonded solution.
    assert mech['line_search'] == 'armijo'
    fine = run_v06a.configure(deck('V06a'), 1.25e-4, 400, K=1e15, linear_solver='gmres', rtol=1e-6, max_cuts=0,
                              line_search='none')
    m = fine['solver']['mechanical']
    assert m['nk_krylov_maxiter'] == 80000 and m['nk_krylov_restart'] == 100 and m['rtol'] == 1e-6
    assert m['line_search'] == 'none'
    assert fine['solver']['time']['cutback']['enabled'] is False
    card = next(x['Cohesive'] for x in fine['materials'] if x.get('Cohesive'))
    assert card['K_n'] == card['K_s'] == 1e15
    # bk_eta acts only with law 'bk' and stays out. The viscous regularization (DEV-016) is an
    # experimental option, so the deck has to opt in.
    assert card['law'] == 'bilinear' and 'bk_eta' not in card and card['eta_visc'] == 1.25e-4
    assert fine['allow_experimental'] is True
    assert run_v06a.scaled_krylov_maxiter(20000, 1e-3) == 20000
    assert run_v06a.scaled_krylov_maxiter(20000, 2.5e-4) == 40000
    assert run_v06a.scaled_krylov_maxiter(20000, 2.5e-4, override=500) == 500


def test_stop_classification():
    class CutbackBudgetExhausted(RuntimeError):
        pass

    assert run_v06a.classify_stop(run_v06a.StopAfter('x'))[:2] == ('stopped_after', 0)
    assert run_v06a.classify_stop(CutbackBudgetExhausted('Step 1: ...'))[:2] == ('cutback_budget_exhausted', 2)
    assert run_v06a.classify_stop(RuntimeError('Implicit step failed at step 1'))[:2] == ('step_failed', 2)
    assert run_v06a.classify_stop(KeyboardInterrupt())[:2] == ('interrupted', 130)
    status, code, msg = run_v06a.classify_stop(ValueError('bad'))
    assert (status, code) == ('error', 1) and 'ValueError' in msg


# Extractor -------------------------------------------------------------------------------------

def test_beam_theory_run_meets_the_limits(tmp_path):
    out = v06a.extract(make_dcb_run(tmp_path), case('V06a'))
    c = find(out, 'initial_compliance', '')[0]
    assert c['error'] < 1e-9 and c['within_limit'] is True and abs(c['reference'] - C0) < 1e-15
    corr = find(out, 'initial_compliance', 'corrected_beam')[0]
    assert corr['threshold'] is None and corr['reference'] > C0
    pk = find(out, 'peak_force', '')[0]
    assert pk['error'] < 0.1 and abs(pk['reference'] - PC) < 1e-9
    for v in ('local_fully_separated', 'global_equivalent_area'):
        r = find(out, 'dissipated_energy', v)[0]
        assert r['error'] < 1e-9 and r['within_limit'] is True, v
    r = find(out, 'dissipated_energy', 'global_fully_separated')[0]
    assert r['error'] < 1e-9 and r['threshold'] is None and r['within_limit'] is None
    g = find(out, 'energy_release_rate', '')[0]
    assert g['error'] < 1e-9
    assert find(out, 'process_zone_elements', 'at_peak')[0]['within_limit'] is True
    assert find(out, 'force_balance')[0]['observed'] < 1e-12
    assert find(out, 'dirichlet_residual_displacement')[0]['observed'] < 1e-15
    assert find(out, 'probe_opening_mismatch')[0]['observed'] < 1e-15
    assert find(out, 'crack_length_end')[0]['error'] < 1e-9
    assert find(out, 'peak_force_change')[0]['note'].startswith('blocked')
    assert len(out['series']['probes']) == 400


def test_stiff_arms_and_missing_work_fail(tmp_path):
    out = v06a.extract(make_dcb_run(tmp_path, rows=history(p_scale_elastic=1.1, d_full_scale=1.05)), case('V06a'))
    c = find(out, 'initial_compliance', '')[0]
    assert abs(c['error'] - 100 * (1 - 1 / 1.1)) < 1e-6 and c['within_limit'] is False
    w = find(out, 'dissipated_energy', 'local_fully_separated')[0]
    assert abs(w['error'] - 5.0) < 1e-6 and w['within_limit'] is False


def test_short_process_zone_and_unknown_damage_model(tmp_path):
    out = v06a.extract(make_dcb_run(tmp_path, rows=history(pz=3.0, model_err=0.1)), case('V06a'))
    r = find(out, 'process_zone_elements', 'at_peak')[0]
    assert r['error'] == 2.0 and r['within_limit'] is False
    eq = find(out, 'dissipated_energy', 'global_equivalent_area')[0]
    assert eq['observed'] is None and 'linear-softening' in eq['note']


def test_partial_run_refused_unless_allowed(tmp_path):
    run = make_dcb_run(tmp_path, rows=history()[:300])
    with pytest.raises(ValueError, match='before the total time'):
        v06a.extract(run, case('V06a'))
    out = v06a.extract(run, case('V06a'), allow_partial=True)
    assert any('before the total time' in w for w in out['warnings'])


def test_mesh_geometry_must_match_the_case(tmp_path):
    with pytest.raises(ValueError, match='geometry'):
        v06a.extract(make_dcb_run(tmp_path, mesh_kw=dict(a0=0.05)), case('V06a'))
    # The cohesive face set is the one the deck names.
    other = make_dcb_run(tmp_path, 'cpu-other-block', edit=lambda d: d['mesh'].update(cohesive_block='OTHER'))
    with pytest.raises(ValueError, match='OTHER'):
        v06a.extract(other, case('V06a'))


def test_global_work_includes_the_partly_separated_zone(tmp_path):
    # A process zone of 2.5 mm (full width) dissipating at G_Ic: the global balance exceeds
    # G_Ic A_full by about 16 % for an exact model, so only the equivalent-area check is limited.
    out = v06a.extract(make_dcb_run(tmp_path, rows=history(zone=2.5e-3 * B / 2)), case('V06a'))
    full = find(out, 'dissipated_energy', 'global_fully_separated')[0]
    assert full['error'] > 10 and full['threshold'] is None and full['within_limit'] is None
    eq = find(out, 'dissipated_energy', 'global_equivalent_area')[0]
    assert eq['error'] < 1e-9 and eq['within_limit'] is True
    assert find(out, 'dissipated_energy', 'local_fully_separated')[0]['within_limit'] is True


def test_nan_process_zone_is_blocked(tmp_path):
    rows = history()
    for r in rows[1:]:
        r['pz_elements_row_min'] = float('nan')
    out = v06a.extract(make_dcb_run(tmp_path, rows=rows), case('V06a'))
    for v in ('at_peak', 'propagation_min'):
        r = find(out, 'process_zone_elements', v)[0]
        assert r['observed'] is None and r['within_limit'] is None and r['note'].startswith('blocked'), v
    no_nonfinite_rows(out)


def test_nan_force_blocks_compliance_peak_and_balance(tmp_path):
    rows = history()
    rows[11]['P_upper_N'] = float('nan')  # a pre-onset step
    out = v06a.extract(make_dcb_run(tmp_path, rows=rows), case('V06a'))
    for q in ('initial_compliance', 'peak_force', 'force_balance', 'free_residual'):
        for r in find(out, q):
            assert r['observed'] is None and r['note'].startswith('blocked'), q
    assert find(out, 'process_zone_elements', 'at_peak')[0]['observed'] is None
    no_nonfinite_rows(out)


def test_nan_damage_check_and_convergence_flag(tmp_path):
    rows = history()
    rows[300]['damage_model_err'] = float('nan')
    rows[200]['converged'] = float('nan')
    out = v06a.extract(make_dcb_run(tmp_path, rows=rows), case('V06a'))
    eq = find(out, 'dissipated_energy', 'global_equivalent_area')[0]
    assert eq['observed'] is None and 'linear-softening' in eq['note']
    assert find(out, 'unconverged_steps')[0]['observed'] == 1.0
    no_nonfinite_rows(out)


def test_nan_at_the_last_step_blocks_the_energy_rows(tmp_path):
    rows = history()
    rows[-1]['E_bulk_J'] = float('nan')
    out = v06a.extract(make_dcb_run(tmp_path, rows=rows), case('V06a'))
    for v in ('global_fully_separated', 'global_equivalent_area'):
        r = find(out, 'dissipated_energy', v)[0]
        assert r['observed'] is None and r['within_limit'] is None and 'non-finite' in r['note'], v
    no_nonfinite_rows(out)


def test_no_matching_written_step_is_a_blocked_row(tmp_path):
    rows = history()
    run = make_dcb_run(tmp_path, rows=rows)
    for r in rows[1:]:
        r['step'] += 1000  # probe rows that match no written step
    with open(run / 'probes.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(run_v06a.COLUMNS)
        for r in rows:
            w.writerow([repr(float(r.get(c, 0.0))) if isinstance(r.get(c, 0.0), float) else str(r.get(c, 0.0))
                        for c in run_v06a.COLUMNS])
    out = v06a.extract(run, case('V06a'))
    r = find(out, 'probe_opening_mismatch')[0]
    assert r['observed'] is None and r['note'].startswith('blocked')
    assert any('no written step' in w for w in out['warnings'])


# Driver probe ----------------------------------------------------------------------------------

def test_full_separation_means_zero_traction():
    K = 1e15
    s = PAR['sigma_n_Pa']
    d0, df = s / K, 2 * GIC / s
    deltas = np.array([df, 0.62 * df, 0.1 * df])
    pts = np.array([bilinear_point(d, K) for d in deltas])
    # With secant damage a point at 0.62 df still carries 38 % of sigma_n yet has damage >= 0.999.
    assert pts[1, 0] >= 0.999 and pts[1, 1] > 0.3 * s
    area = np.full((3, 1), 2.5e-7)
    x = np.array([[0.040], [0.0405], [0.041]])
    st = run_v06a.cohesive_state(x, [np.ones((3, 1), dtype=bool)], area, pts[:, [0]], deltas[:, None],
                                 pts[:, [2]] * area, pts[:, [3]] * area, d0, df, 5e-4, A0)
    assert st['A_full_m2'] == pytest.approx(2.5e-7, rel=1e-12)
    assert st['D_full_J'] == pytest.approx(GIC * 2.5e-7, rel=1e-9)
    assert st['a_m'] == 0.040 and st['x_damage_tip_m'] == 0.041
    lam = (deltas - d0) / (df - d0)
    assert st['D_local_J'] == pytest.approx(GIC * 2.5e-7 * lam.sum(), rel=1e-9)
    assert st['A_eq_m2'] == pytest.approx(2.5e-7 * lam.sum(), rel=1e-12)
    assert st['damage_model_err'] < 1e-9


def test_undamaged_width_row_has_no_process_zone():
    x = np.tile([0.040, 0.0405, 0.041, 0.0415], 2)[:, None]
    rows = [np.arange(8)[:, None] < 4, np.arange(8)[:, None] >= 4]
    damage = np.array([1.0, 0.5, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0])[:, None]
    z = np.zeros((8, 1))
    st = run_v06a.cohesive_state(x, rows, z + 1e-7, damage, z, z, z, 3e-7, 1.9e-5, 5e-4, A0)
    assert st['pz_elements'] == pytest.approx(2.0) and st['pz_elements_row_min'] == 0.0
    damage[7, 0] = float('nan')
    st = run_v06a.cohesive_state(x, rows, z + 1e-7, damage, z, z, z, 3e-7, 1.9e-5, 5e-4, A0)
    assert all(math.isnan(st[k]) for k in ('a_m', 'pz_elements', 'pz_elements_row_min', 'damage_max'))


class Field:
    """Stand-in for a Taichi field: a numpy array with to_numpy and fill."""

    def __init__(self, a):
        self.a = np.array(a)

    def to_numpy(self):
        return self.a.copy()

    def fill(self, v):
        self.a[...] = v


def stand_in_probe(tmp_path, monkeypatch, residual):
    """A Probe on the coarse mesh with stand-ins for taichi, the solver fields and the cohesive
    element (nodal rule, zero history); returns (probe, sim, coh, mesh)."""
    fake_ti = types.SimpleNamespace(f64='f64', Vector=types.SimpleNamespace(
        field=lambda n, dtype, shape: Field(np.zeros((shape, n)))))
    monkeypatch.setitem(sys.modules, 'taichi', fake_ti)
    m = mesh_v06a.build(0.01, ny=1)
    n, nc = len(m['coords']), len(m['coh_bottom'])
    corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    dN = np.array([[[xk * (1 + eg * ek) / 4, ek * (1 + xg * xk) / 4] for xk, ek in corners] for xg, eg in corners])
    sim = types.SimpleNamespace(Nnodes=n, position=Field(m['coords']), Displacement=Field(np.zeros((n, 3))))
    coh = types.SimpleNamespace(
        connectivity=Field(np.concatenate([m['coh_bottom'], m['coh_top']], axis=1)), nface=4,
        N_qp=Field(np.eye(4)), dN_qp=Field(dN), gp_w=Field(np.ones(4)), damage=Field(np.zeros((nc, 4))),
        max_delta=Field(np.zeros((nc, 4))), damage_new=Field(np.zeros((nc, 4))),
        max_delta_new=Field(np.zeros((nc, 4))), f_elem=Field(np.zeros((nc, 8, 3))),
        Calc_Inner_Force_Cohesive=lambda X, U, F, dt, commit: None)
    probe = run_v06a.Probe(sim, types.SimpleNamespace(assemble_residual=residual), coh, m, deck('V06a'),
                           tmp_path / 'probes.csv')
    return probe, sim, coh, m


def test_probe_integrates_over_cutback_substeps(tmp_path, monkeypatch):
    c = 1e6  # internal force c u^2 on every DOF (N), a nonlinear path

    def residual(x, sim, out):
        out.a[...] = c * x.a ** 2

    probe, sim, coh, m = stand_in_probe(tmp_path, monkeypatch, residual)
    up = m['nsets']['upper_line']
    s = 1e-3

    def state(z, converged, time):
        sim.Displacement.a[up, 2] = z
        return types.SimpleNamespace(converged=converged, time=time, iterations=1, residual_norm=0.0, metadata={})

    # Load step 0 cut into two sub-steps, the first kept unconverged; step 1 without a sub-step.
    probe.accumulate(state(s / 2, False, 0.25))
    probe.accumulate(state(s, True, 0.5))
    probe.record(0, types.SimpleNamespace(converged=True, time=0.5, iterations=2, residual_norm=0.0,
                                          metadata={'cutback': {'substeps': 2, 'cuts': 1}}))
    probe.record(1, state(2 * s, True, 1.0))
    probe.close(tmp_path / 'cohesive_final.npz')
    pr = v06a.read_probes(tmp_path / 'probes.csv')
    k = len(up)
    w0 = k * c * (0.5 * (s / 2) ** 2 * (s / 2) + 0.5 * ((s / 2) ** 2 + s ** 2) * (s / 2))
    w1 = w0 + k * c * 0.5 * (s ** 2 + (2 * s) ** 2) * s
    assert pr['W_ext_J'][1] == pytest.approx(w0, rel=1e-12) and pr['W_ext_J'][2] == pytest.approx(w1, rel=1e-12)
    assert pr['converged'].tolist() == [1.0, 0.0, 1.0]
    assert pr['substeps'][1] == 2 and pr['cuts'][1] == 1
    assert pr['P_upper_N'][2] == pytest.approx(k * c * (2 * s) ** 2, rel=1e-12)


def test_branch_counts_partition_and_boundaries():
    d0, df = 3e-7, 2 * GIC / PAR['sigma_n_Pa']
    dn = np.array([-1e-9, 1e-7, 5e-6, 2e-6, 2e-5, d0, 4e-6, 1e-11, 1e-7])
    md = np.array([0.0, 0.0, 4e-6, 4e-6, 1.9e-5, 0.0, 4e-6, 4e-6, float('nan')])
    c = run_v06a.branch_counts(dn, md, d0, df)
    assert (c['penetration'], c['elastic'], c['softening'], c['unloading'], c['separated']) == (1, 2, 1, 3, 1)
    # Each finite point is on exactly one branch; the point with a NaN history is on none.
    assert sum(c[k] for k in run_v06a.BRANCHES) == len(dn) - 1
    assert (c['near_onset'], c['near_history'], c['near_full'], c['near_closure']) == (1, 1, 0, 1)
    assert run_v06a.branch_counts([df * (1 + 1e-4)], [df], d0, df)['near_full'] == 1


def test_failed_attempt_state_is_written(tmp_path, monkeypatch):
    probe, sim, coh, m = stand_in_probe(tmp_path, monkeypatch, lambda x, s, out: None)
    sim.Displacement.a[np.unique(m['coh_top']), 2] = 5e-6
    result = types.SimpleNamespace(step=241, time=0.605, iterations=20, residual_norm=0.77, solver_failed=True)
    folder = tmp_path / 'failed_attempts'
    c = probe.dump_failed(result, 6.25e-4, folder)
    probe.dump_failed(result, 3.125e-4, folder)
    n_points = coh.max_delta.a.size
    assert c['softening'] == n_points and sum(c[k] for k in run_v06a.BRANCHES) == n_points
    with open(folder / 'failed_attempts.csv') as f:
        rows = list(csv.DictReader(f))
    assert [int(r['attempt']) for r in rows] == [1, 2] and float(rows[1]['dt_s']) == 3.125e-4
    assert int(rows[0]['step']) == 241 and int(rows[0]['softening']) == n_points
    z = np.load(folder / 'attempt_001.npz')
    assert z['delta'].shape == coh.max_delta.a.shape + (3,)
    assert np.allclose(z['delta'][..., 2], 5e-6) and np.allclose(z['delta'][..., :2], 0.0)
    assert float(z['t_end']) == 0.605 and probe.failed == 2
    probe.close(tmp_path / 'cohesive_final.npz')


def test_peak_change_between_two_runs(tmp_path):
    ref = make_dcb_run(tmp_path, 'cpu-ref')
    near = make_dcb_run(tmp_path, 'cpu-near', rows=history(p_scale=1.02))
    far = make_dcb_run(tmp_path, 'cpu-far', rows=history(p_scale=1.05))
    r = v06a.compare_peaks(near, ref, case('V06a'))[0]
    assert abs(r['observed'] - 2.0) < 1e-9 and r['within_limit'] is True
    r = v06a.compare_peaks(far, ref, case('V06a'))[0]
    assert abs(r['observed'] - 5.0) < 1e-9 and r['within_limit'] is False


def test_peak_change_refuses_bad_runs(tmp_path):
    ref = make_dcb_run(tmp_path, 'cpu-ref')
    other = make_dcb_run(tmp_path, 'cpu-other-E', edit=lambda d: d['materials'][0]['Elastic'].update(E=210e9))
    with pytest.raises(ValueError, match='differs from the case'):
        v06a.compare_peaks(other, ref, case('V06a'))
    rows = history()
    rows[50]['converged'] = False  # before the peak
    loose = make_dcb_run(tmp_path, 'cpu-unconverged', rows=rows)
    r = v06a.compare_peaks(loose, ref, case('V06a'))[0]
    assert r['observed'] is None and 'unconverged' in r['note']
    rows = history()
    rows[300]['P_upper_N'] = float('nan')
    broken = make_dcb_run(tmp_path, 'cpu-nan', rows=rows)
    r = v06a.compare_peaks(ref, broken, case('V06a'))[0]
    assert r['observed'] is None and 'non-finite' in r['note']
    rows = history()
    for row in rows[1:]:
        row['P_upper_N'] = 0.0
    flat = make_dcb_run(tmp_path, 'cpu-zero', rows=rows)
    r = v06a.compare_peaks(ref, flat, case('V06a'))[0]
    assert r['observed'] is None and 'not positive' in r['note']


def test_compare_script_writes_the_rows(tmp_path):
    ref = make_dcb_run(tmp_path, 'cpu-ref')
    near = make_dcb_run(tmp_path, 'cpu-near', rows=history(p_scale=1.02))
    out = tmp_path / 'compare.csv'
    compare_v06a.main([str(near), str(ref), '--out', str(out)])
    with open(out, newline='') as f:
        got = list(csv.DictReader(f))
    assert [r['quantity'] for r in got] == ['peak_force_change', 'peak_opening']
    assert got[0]['case_id'] == 'V06a' and got[0]['run_id'] == 'cpu-near|cpu-ref'


def test_prescribed_ramp_and_root_rotation():
    ramp = {'type': 'ramp', 'start': 0.0, 'end': 0.003, 't_start': 0.0, 't_end': 1.0}
    assert v06a.prescribed(ramp, 0.5) == pytest.approx(0.0015)
    assert v06a.prescribed(ramp, 2.0) == pytest.approx(0.003)
    assert v06a.prescribed(0.0, 0.3) == 0.0
    assert 0.6 < v06a.root_rotation_chi(E, PAR['nu']) < 0.7
