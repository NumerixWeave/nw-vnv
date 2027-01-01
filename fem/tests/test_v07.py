"""V07 column mesh, probe trace analysis and extractor on synthetic run folders. No solver is
involved: the free-face trace is a piecewise-linear two-wave profile built from hand-computed
1-D estimates, and the damage field is a triangular band whose height grows with time."""
import csv
import json

import numpy as np
import pytest

import compare_v07
import mesh_v07
from run_v07 import PROBE_COLUMNS, write_probes
from synth import FEM, case, find, make_run
from vvlib import fem, io, v07

H = 20e-6
CASE = case('V07')
PAR = CASE['parameters']
DV = 75.0
NS = 1e-9

# 1-D estimates computed by hand from the deck (rho 8924, C0 3910, S1 1.51, E 125.5e9, nu 0.347,
# Y 0.23e9, f_t 1.3e9) and the case (V 246, t_f 0.42e-3, L 0.82e-3), SI units, to about 1e-6:
# G = E / 2.694 = 46.5850037e9; U_s = C0 + S1 V/2; c_L^2 = C0^2 + 4G/(3 rho) = 22248357.5;
# sigma_HEL = (rho C0^2 + 4G/3) Y / (2G) = 2.1309899 Y; t_release = t_f/U_s + (t_f + L)/c_L.
PINNED = dict(U_s=4095.73, c_L=4716.816, sigma_hel=4.901277e8, precursor_velocity=23.28792,
              arrival=2.002085e-7, precursor_arrival=1.738461e-7, release_arrival=3.654350e-7,
              ring=2.148338e-7, pullback_acoustic=74.51385)


def _ref():
    inp = v07.deck_inputs(io.read_yaml(FEM / 'inputs' / 'V07.yaml'))
    ref = v07.references(inp['rho'], inp['C0'], inp['S1'], inp['E'], inp['nu'], inp['Y'], inp['ft'], PAR['V_m_s'],
                         PAR['flyer_m'], PAR['target_m'])
    return ref, inp


def column_mass_ke(h):
    """Mass (kg) and initial kinetic energy (J) of the one-element-wide column at element size h,
    in closed form: row-sum lumping gives a node 1/8 of each adjacent cube, so the flyer (n_f cells,
    nodes z < 0 at V) and the interface layer (V/2) hold 1/2 V^2 rho h^3 (n_f - 1/4)."""
    rho, V = 8924.0, PAR['V_m_s']
    n_f = int(round(PAR['flyer_m'] / h))
    return rho * h * h * (PAR['flyer_m'] + PAR['target_m']), 0.5 * V * V * rho * h ** 3 * (n_f - 0.25)


def trace(t, delay=0.0, scale=1.0):
    """Free-face velocity: precursor at L/c_L, shock at L/U_s, release at the estimate, then a pullback
    of DV and a partial recompression, all shifted by `delay` (s) and scaled by `scale`."""
    V = PAR['V_m_s']
    tp, ta, tr = (PINNED[k] + delay for k in ('precursor_arrival', 'arrival', 'release_arrival'))
    vh = PINNED['precursor_velocity']
    knots = [0.0, tp - NS, tp + NS, ta - NS, ta + NS, tr, tr + 50 * NS, tr + 150 * NS, 1.0]
    vals = [0.0, 0.0, vh, vh, V, V, V - DV, V - DV / 2, V - DV / 2]
    return scale * np.interp(t, knots, vals)


def damage(t, z, zc):
    """Triangular damage band of half-width 3 H centred at zc, height rising from 0 at 0.35 us to 1 at 0.45 us."""
    a = np.clip((t - 3.5e-7) / 1e-7, 0.0, 1.0)
    return a * np.clip(1.0 - np.abs(z - zc) / (3 * H), 0.0, 1.0)


def build_run(tmp, zc=4e-4, t_end=1e-6, delay=0.0, scale=1.0, probe=True, edit=None, cfl=0.6, steps_edit=None,
              probe_edit=None, completed=True):
    tmp.mkdir(parents=True, exist_ok=True)
    m = mesh_v07.column(H)
    path = mesh_v07.write_inp(tmp / 'v07.inp', m)
    z, N = m['coords'][:, 2], len(m['coords'])
    steps = []
    for k in range(1, 41):
        t = 2.5e-8 * k
        steps.append(io.Step(1000 * k, t, 1e-10, {'displacement': np.zeros((N, 3)), 'velocity': np.zeros((N, 3)),
                                                  'phase_field': damage(t, z, zc)}))
    if steps_edit is not None:
        steps_edit(steps, m)
    run = make_run(tmp, 'V07', steps, mesh_file=path, edit=edit)
    mass, ke0 = column_mass_ke(H)
    if probe:
        t = np.linspace(0.0, t_end, int(round(t_end / 1e-10)) + 1)
        v = trace(t, delay, scale)
        phi = np.clip((t - 3.5e-7) / 1e-7, 0.0, 1.0)
        rows = [[i, 10 * i, float(t[i]), float('nan') if i == 0 else 1e-10, float(v[i]), float(phi[i]), 4e-4, 0.0,
                 0.0, float('nan') if i == 0 else 0.0, ke0, 0.0] for i in range(len(t))]
        if probe_edit is not None:
            probe_edit(rows, t)
        write_probes(run / 'probes.csv', rows)
    (run / 'probe.json').write_text(json.dumps(dict(h_m=H, cfl_factor=cfl, n_nodes=N, lumped_mass_total_kg=mass,
                                                    completed=completed)))
    return run


def set_probe(column, value, after_s):
    """probe_edit setting `column` of probes.csv to `value` at every sample after `after_s` (s)."""
    j = PROBE_COLUMNS.index(column)

    def edit(rows, t):
        for r, ti in zip(rows, t):
            if ti > after_s:
                r[j] = value
    return edit


# Mesh -------------------------------------------------------------------------------------------

def test_mesh_v07_column_round_trip(tmp_path):
    m = mesh_v07.column(4e-6)
    assert (m['n_f'], m['n_t']) == (105, 205)
    assert m['coords'].shape == (4 * 311, 3) and m['conn'].shape == (310, 8)
    r = io.read_inp(mesh_v07.write_inp(tmp_path / 'c.inp', m))
    assert np.array_equal(r.coords, m['coords']) and np.array_equal(r.conn, m['conn'])
    for k in mesh_v07.NODE_SETS:
        assert np.array_equal(np.sort(r.nsets[k]), m['nsets'][k]), k
    assert np.array_equal(r.elsets['0'], np.arange(310))
    fem.check_jacobians(r.coords, r.conn)
    z = r.coords[:, 2]
    assert len(r.nsets['free_face']) == 4 and np.allclose(z[r.nsets['free_face']], 0.82e-3, rtol=1e-12)
    assert len(r.nsets['interface']) == 4 and np.all(z[r.nsets['interface']] == 0.0)
    assert len(r.nsets['flyer_back']) == 4 and np.allclose(z[r.nsets['flyer_back']], -0.42e-3, rtol=1e-12)
    assert len(r.nsets['flyer']) == 420 and len(r.nsets['target']) == 820
    assert all(len(r.nsets[k]) == len(z) // 2 for k in ('x_min', 'x_max', 'y_min', 'y_max'))
    assert fem.volume(r.coords, r.conn) == pytest.approx(16e-12 * 1.24e-3, rel=1e-9)


@pytest.mark.parametrize('h, n_f, n_t', [(2e-6, 210, 410), (1e-6, 420, 820)])
def test_mesh_v07_case_sizes(h, n_f, n_t):
    m = mesh_v07.column(h)
    assert (m['n_f'], m['n_t']) == (n_f, n_t) and len(m['coords']) == 4 * (n_f + n_t + 1)


# Trace analysis ---------------------------------------------------------------------------------

def test_v07_references_match_case():
    ref, _ = _ref()
    assert ref['arrival'] == pytest.approx(PAR['nominal_arrival_s'], rel=1e-12)
    assert ref['plane_z'] == pytest.approx(PAR['plane_z_m'], rel=1e-12)
    assert 1.7e-7 < ref['precursor_arrival'] < ref['arrival'] < ref['release_arrival']


@pytest.mark.parametrize('key', sorted(PINNED))
def test_v07_references_pinned(key):
    ref, _ = _ref()
    assert ref[key] == pytest.approx(PINNED[key], rel=1e-5), key


def test_v07_column_mass_closed_form():
    m = mesh_v07.column(H)
    mass, ke0 = column_mass_ke(H)
    lm = fem.lumped_mass(m['coords'], m['conn'], 8924.0)
    v0 = np.zeros(len(lm))
    v0[m['nsets']['flyer']] = PAR['V_m_s']
    v0[m['nsets']['interface']] = PAR['V_m_s'] / 2
    assert lm.sum() == pytest.approx(mass, rel=1e-12)
    assert 0.5 * float(np.sum(lm * v0 ** 2)) == pytest.approx(ke0, rel=1e-12)


def test_v07_crossing():
    assert v07.crossing([0.0, 1.0, 2.0], [0.0, 0.0, 2.0], 1.0) == pytest.approx(1.5)
    assert v07.crossing([0.0, 1.0, 2.0], [0.0, 0.5, 0.9], 1.0) is None


def test_v07_pullback_minimum_at_window_edge_blocked():
    ref, _ = _ref()
    t = np.linspace(0, 1e-6, 10001)
    v = trace(t)
    v[t > ref['release_arrival']] = PAR['V_m_s'] - 1e9 * (t[t > ref['release_arrival']] - ref['release_arrival'])
    tr = v07.analyse_trace(t, v, ref)
    assert tr['plateau'] == pytest.approx(PAR['V_m_s'], rel=1e-12)
    assert tr['pullback'] is None and 'edge' in tr['pullback_why']


# Extractor --------------------------------------------------------------------------------------

def test_v07_synthetic_run_within_limits(tmp_path):
    out = v07.extract(build_run(tmp_path), CASE)
    arr = find(out, 'free_face_arrival')[0]
    assert arr['error'] < 0.1 and arr['within_limit'] is True and arr['threshold'] == 5
    pl = find(out, 'free_face_plateau', 'window_mean')[0]
    assert pl['observed'] == pytest.approx(PAR['V_m_s'], rel=1e-12) and pl['within_limit'] is True
    assert find(out, 'free_face_plateau', 'window_peak')[0]['within_limit'] is None
    pb = find(out, 'pullback_velocity', '')[0]
    assert pb['observed'] == pytest.approx(DV, abs=0.2) and pb['threshold'] is None
    meas = find(out, 'pullback_velocity', 'measured')[0]
    assert meas['observed'] is None and meas['threshold'] == 5
    pre = find(out, 'elastic_precursor_arrival')[0]
    assert pre['observed'] == pytest.approx(PINNED['precursor_arrival'], rel=1e-6) and pre['within_limit'] is None
    assert pre['error'] < 1e-3
    pv = find(out, 'elastic_precursor_velocity')[0]
    assert pv['observed'] == pytest.approx(PINNED['precursor_velocity'], rel=1e-9) and pv['error'] < 1e-3
    assert find(out, 'spall_onset_time')[0]['observed'] == pytest.approx(4e-7, rel=1e-6)
    plane = find(out, 'spall_plane_z')[0]
    assert plane['error'] < 1e-6 and plane['within_limit'] is True
    for v in ('written_steps', 'probe'):
        dec = find(out, 'damage_decrease', v)[0]
        assert dec['observed'] == 0.0 and dec['within_limit'] is True, v
        assert find(out, 'flyer_damage_max', v)[0]['observed'] == 0.0
    assert find(out, 'damage_bounds_excess')[0]['observed'] == 0.0
    assert find(out, 'initial_kinetic_energy')[0]['error'] < 1e-9
    assert find(out, 'lumped_mass_total')[0]['error'] < 1e-9
    assert find(out, 'energy_balance')[0]['note'].startswith('blocked')
    assert find(out, 'dirichlet_residual_displacement')[0]['observed'] == 0.0
    assert len(out['series']['probe']) == 10001 and len(out['series']['damage_profile']) == 63
    assert out['warnings'] == []


def test_v07_late_arrival_fails(tmp_path):
    out = v07.extract(build_run(tmp_path, delay=15e-9), CASE)
    arr = find(out, 'free_face_arrival')[0]
    assert arr['error'] > 5 and arr['within_limit'] is False
    assert find(out, 'free_face_plateau', 'window_mean')[0]['within_limit'] is True


def test_v07_low_plateau_fails(tmp_path):
    out = v07.extract(build_run(tmp_path, scale=0.95), CASE)
    pl = find(out, 'free_face_plateau', 'window_mean')[0]
    assert pl['error'] == pytest.approx(5.0, rel=1e-9) and pl['within_limit'] is False
    assert find(out, 'free_face_arrival')[0]['within_limit'] is True


def test_v07_wrong_plane_fails(tmp_path):
    out = v07.extract(build_run(tmp_path, zc=4e-4 + 4 * H), CASE)
    plane = find(out, 'spall_plane_z')[0]
    assert plane['error'] == pytest.approx(4.0, rel=1e-6) and plane['within_limit'] is False


def test_v07_damage_decrease_and_flyer_damage(tmp_path):
    def edit(steps, m):
        z = m['coords'][:, 2]
        k = int(np.argmin(np.abs(z - 4e-4)))
        steps[30].fields['phase_field'][k] -= 1e-6
        steps[-1].fields['phase_field'][m['nsets']['flyer'][0]] = 0.2
    out = v07.extract(build_run(tmp_path, steps_edit=edit), CASE)
    dec = find(out, 'damage_decrease', 'written_steps')[0]
    assert dec['observed'] == pytest.approx(1e-6, rel=1e-6) and dec['within_limit'] is False
    assert find(out, 'flyer_damage_max', 'written_steps')[0]['observed'] == pytest.approx(0.2)


def test_v07_no_spall_blocks_plane(tmp_path):
    def edit(steps, m):
        for s in steps:
            s.fields['phase_field'] *= 0.3
    out = v07.extract(build_run(tmp_path, steps_edit=edit), CASE)
    plane = find(out, 'spall_plane_z')[0]
    assert plane['observed'] is None and 'damage' in plane['note']


def test_v07_missing_probe_blocks_trace(tmp_path):
    out = v07.extract(build_run(tmp_path, probe=False), CASE)
    for q in ('free_face_arrival', 'pullback_velocity', 'initial_kinetic_energy'):
        r = find(out, q)[0]
        assert r['observed'] is None and 'probes.csv' in r['note'], q
    assert find(out, 'spall_plane_z')[0]['within_limit'] is True


def test_v07_unsettled_velocity_time_blocks_trace(tmp_path):
    out = v07.extract(build_run(tmp_path), CASE, dict(velocity_time_shift_dt=None))
    r = find(out, 'free_face_arrival')[0]
    assert r['observed'] is None and 'velocity_time_shift_dt' in r['note']
    # Damage is sampled at the step end time, so onset needs no velocity time convention.
    assert find(out, 'spall_onset_time')[0]['observed'] == pytest.approx(4e-7, rel=1e-9)


def test_v07_onset_ignores_velocity_time_shift(tmp_path):
    out = v07.extract(build_run(tmp_path), CASE, dict(velocity_time_shift_dt=-0.5))
    assert find(out, 'spall_onset_time')[0]['observed'] == pytest.approx(4e-7, rel=1e-9)


def test_v07_truncated_probe_refused(tmp_path):
    with pytest.raises(ValueError, match='total time'):
        v07.extract(build_run(tmp_path, t_end=5e-7), CASE)


def test_v07_truncated_output_refused_without_probe(tmp_path):
    def edit(steps, m):
        del steps[20:]
    with pytest.raises(ValueError, match='due up to'):
        v07.extract(build_run(tmp_path, probe=False, steps_edit=edit), CASE)


def test_v07_incomplete_run_refused(tmp_path):
    with pytest.raises(ValueError, match='did not complete'):
        v07.extract(build_run(tmp_path, completed=False), CASE)


# Non-finite data: every affected quantity is a blocked row, none passes a limit.

def _no_pass(out, quantity, variant=None):
    for r in find(out, quantity, variant):
        assert r['observed'] is None and r['within_limit'] is None and r['note'].startswith('blocked'), r
        assert 'NaN' in r['note'], r


@pytest.mark.parametrize('first', [False, True])
def test_v07_nan_damage_field_blocks_written_rows(tmp_path, first):
    def edit(steps, m):
        z = m['coords'][:, 2]
        k = int(np.argmin(np.abs(z - 4e-4)))
        steps[0 if first else -1].fields['phase_field'][k] = np.nan
    out = v07.extract(build_run(tmp_path, steps_edit=edit), CASE)
    _no_pass(out, 'spall_plane_z')
    _no_pass(out, 'damage_decrease', 'written_steps')
    _no_pass(out, 'flyer_damage_max', 'written_steps')
    _no_pass(out, 'damage_bounds_excess')
    assert any('phase_field' in w for w in out['warnings'])
    assert find(out, 'damage_decrease', 'probe')[0]['within_limit'] is True


@pytest.mark.parametrize('after', [6e-7, 0.0])
def test_v07_nan_probe_damage_decrease_blocked(tmp_path, after):
    out = v07.extract(build_run(tmp_path, probe_edit=set_probe('phi_decrease_max', float('nan'), after)), CASE)
    _no_pass(out, 'damage_decrease', 'probe')
    assert find(out, 'damage_decrease', 'written_steps')[0]['within_limit'] is True


def test_v07_nan_free_face_velocity_blocks_trace(tmp_path):
    out = v07.extract(build_run(tmp_path, probe_edit=set_probe('v_free_face_m_s', float('nan'), 9e-7)), CASE)
    for q in ('free_face_arrival', 'free_face_plateau', 'elastic_precursor_arrival', 'elastic_precursor_velocity'):
        _no_pass(out, q)
    _no_pass(out, 'pullback_velocity', '')


def test_v07_nan_probe_damage_blocks_onset_and_flyer(tmp_path):
    def edit(rows, t):
        set_probe('phi_max', float('nan'), 9e-7)(rows, t)
        set_probe('phi_max_flyer', float('nan'), 9e-7)(rows, t)
        set_probe('kinetic_energy_J', float('nan'), -1.0)(rows, t)
    out = v07.extract(build_run(tmp_path, probe_edit=edit), CASE)
    _no_pass(out, 'spall_onset_time')
    _no_pass(out, 'flyer_damage_max', 'probe')
    _no_pass(out, 'initial_kinetic_energy')


def test_v07_nan_roller_displacement_blocked(tmp_path):
    def edit(steps, m):
        steps[5].fields['displacement'][m['nsets']['x_min'][0], 0] = np.nan
    out = v07.extract(build_run(tmp_path, steps_edit=edit), CASE)
    _no_pass(out, 'dirichlet_residual_displacement')


def test_v07_spall_plane_nan_layer_not_reported_as_damage():
    z = np.repeat(np.arange(5) * H, 4)
    phi = np.zeros(20)
    phi[8] = np.nan
    zp, dmax = v07.spall_plane(z, phi, H)
    assert not dmax >= v07.ONSET_DAMAGE


def test_v07_deck_velocity_mismatch_refused(tmp_path):
    def edit(d):
        next(b for b in d['boundary_conditions']['initial_velocity'] if b['region'] == 'flyer')['value'] = 250.0
    with pytest.raises(ValueError, match='V'):
        v07.extract(build_run(tmp_path, edit=edit), CASE)


# Two-run comparison -----------------------------------------------------------------------------

def test_v07_compare_two_runs(tmp_path):
    a = build_run(tmp_path / 'a')
    b = build_run(tmp_path / 'b', delay=2e-9, cfl=0.3)
    outs = [v07.extract(a, CASE), v07.extract(b, CASE)]
    table = {r[0]: r for r in compare_v07.compare(*outs)}
    assert table['free_face_arrival'][3] == pytest.approx(2e-9, rel=1e-3)
    assert table['free_face_plateau:window_mean'][3] == pytest.approx(0.0, abs=1e-9)
    infos = [compare_v07.run_info(a), compare_v07.run_info(b)]
    assert compare_v07.family(*infos) == 'cfl' and infos[0]['dt_median_s'] == pytest.approx(1e-10)
    path = compare_v07.write_convergence(tmp_path / 'conv.csv', [a, b], outs, infos, 'cfl')
    lines = path.read_text().splitlines()
    assert lines[0].startswith('case_id,run_id,family') and len(lines) == 7


def test_v07_convergence_finest_change_on_finer_run(tmp_path):
    a = build_run(tmp_path / 'a')
    b = build_run(tmp_path / 'b', delay=2e-9, cfl=0.3)
    outs = [v07.extract(b, CASE), v07.extract(a, CASE)]
    infos = [compare_v07.run_info(b), compare_v07.run_info(a)]
    path = compare_v07.write_convergence(tmp_path / 'conv.csv', [b, a], outs, infos, 'cfl')
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    assert [r['notes'].split(';')[0] for r in rows] == ['cfl_factor 0.6'] * 3 + ['cfl_factor 0.3'] * 3
    assert all(r['finest_change'] == '' for r in rows[:3])
    arr_fine = find(outs[0], 'free_face_arrival')[0]['observed']
    assert float(rows[3]['finest_change']) == pytest.approx(100 * 2e-9 / arr_fine, rel=1e-3)
    fam = compare_v07.family(*infos)
    assert fam == 'cfl' and compare_v07.write_convergence(tmp_path / 'other.csv', [b, a], outs, infos, 'other')
    with open(tmp_path / 'other.csv', newline='') as f:
        assert all(r['finest_change'] == '' for r in csv.DictReader(f))
