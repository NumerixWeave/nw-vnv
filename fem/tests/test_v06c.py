"""V06c lever mesh, deck, lever calibration and extractor on synthetic runs built from the independent
compliance. No solver."""
import argparse
import copy
import importlib.util
import json
import math
import subprocess
import sys

import numpy as np
import pytest
import yaml

import compare_v06c
import mesh_v06b
import mesh_v06c
import run_v06a
import run_v06b
import run_v06c
from synth import case, deck, find
from test_v06b import A0, DX, E, GIC, GIIC, ETA, NU, B, H, L, S, history, ramp_end, write_probes
from vvlib import fem, flexure, io, v06a, v06b, v06c

PAR = case('V06c')['parameters']
MIX = 0.5
LAW = (GIC, GIIC, ETA)
C_HALF = 0.05072433786583454  # lever arm calibrated for mode fraction 0.5 at dx 0.5 mm (GB10 runs)


@pytest.fixture(scope='module')
def mmb_ref(tmp_path_factory):
    """Lever arm calibrated for MIX on the coarse synthetic mesh, the independent model and its reference."""
    m = mesh_v06c.build(DX, mesh_v06c.lever_c_beam(MIX, L), nz=2, ny=1)
    model = run_v06c.reference_model(m, E, NU)
    c, mix = flexure.calibrate_lever(model, A0, L, MIX)
    m = mesh_v06c.build(DX, c, nz=2, ny=1)
    path = mesh_v06b.write_inp(tmp_path_factory.mktemp('mmb') / 'mmb.inp', m)
    mesh, q, qs = v06a.read_mesh(path)
    model = flexure.Model.from_mesh(mesh, q, qs, E, NU)
    return c, mix, model, v06b.reference('V06c', model, A0, L, c)


def make_mmb_run(tmp, rows, c, name='cpu-synthetic-V06c', written=(0, 49, 99), target=MIX, edit=None):
    run = tmp / name
    (run / 'results').mkdir(parents=True)
    m = mesh_v06c.build(DX, c, nz=2, ny=1)
    mesh_file = mesh_v06b.write_inp(run / 'mesh' / 'mmb.inp', m)
    d = deck('V06c')
    d['mesh']['file'] = str(mesh_file)
    run_v06b.set_ramp_end(d, 'lever_load', -ramp_end(rows, 'lever_disp_m'))
    if edit is not None:
        edit(d)
    (run / 'resolved.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    write_probes(run / 'probes.csv', run_v06c.COLUMNS, rows)
    by_step = {int(r['step']): r for r in rows}
    for k in written:
        u = np.zeros((len(m['coords']), 3))
        u[m['nsets']['lever_load'], 2] = -by_step[k]['lever_disp_m']
        io.write_npz_step(run / 'results', k, by_step[k]['time_s'], 1.0 / 200, {'displacement': u})
    (run / 'run_info.json').write_text(json.dumps(dict(dx_m=DX, n_steps=200, K_Pa_m=1e14, c_m=c,
                                                       mode_fraction_target=target,
                                                       damage_full=run_v06b.DAMAGE_FULL)))
    return run


def mmb_history(ref, c, mix=MIX, **kw):
    return history(ref, Gc=flexure.bk(mix, GIC, GIIC, ETA), mix=mix, disp='w_lever_rigid_m', lever=c, **kw)


# Lever geometry --------------------------------------------------------------------------------

def test_beam_theory_lever_arm():
    assert mesh_v06c.lever_c_beam(1.0, L) == pytest.approx(L / 3)
    for m in PAR['mode_fractions']:
        c = mesh_v06c.lever_c_beam(m, L)
        assert flexure.mmb_beam(1.0, A0, c, L, E, B, H)['mix'] == pytest.approx(m, rel=1e-12)
    assert flexure.mmb_split(L / 3, L)[0] == pytest.approx(0.0)
    with pytest.raises(ValueError):
        mesh_v06c.lever_c_beam(0.0, L)


def test_lever_mesh(tmp_path):
    c = 0.05
    m = mesh_v06c.build(5e-4, c)
    mesh, q, qs = v06a.read_mesh(mesh_v06b.write_inp(tmp_path / 'mmb.inp', m))
    fem.check_jacobians(mesh.coords, mesh.conn)
    X, ns = mesh.coords, mesh.nsets
    lever = np.unique(m['hex8'][m['region'] == mesh_v06c.LEVER_REGION])
    arms = np.unique(m['hex8'][m['region'] == 0])
    # The hinge is the only node line the lever shares with the arms.
    shared = np.intersect1d(lever, arms)
    assert np.array_equal(np.sort(shared), np.sort(ns['hinge_upper']))
    assert np.allclose(X[ns['hinge_upper'], 0], 0.0) and np.allclose(X[ns['hinge_upper'], 2], H / 2)
    assert np.allclose(X[ns['hinge_lower'], 2], -H / 2) and np.allclose(X[ns['support_right'], [0]], S)
    assert np.allclose(X[ns['lever_load'], 0], L + c) and len(ns['lever_load']) == 3
    # Saddle faces: after the notch faces in the failed set, on the upper face at midspan.
    nn = m['n_crack_faces']
    sb, st = m['pre_bottom'][nn:], m['pre_top'][nn:]
    assert len(sb) == m['n_saddle_faces'] == 4 and np.allclose(X[sb], X[st], rtol=0, atol=1e-15)
    assert np.allclose(X[sb][..., 2], H) and np.isclose(X[sb][..., 0].min(), L - 5e-4)
    assert np.isclose(X[sb][..., 0].max(), L + 5e-4)
    assert np.isin(sb, arms).all() and np.isin(st, lever).all() and not np.isin(st, arms).any()
    assert np.allclose(X[ns['side_sym'], 1], 0.0) and np.isin(lever, ns['side_sym']).any()
    assert len(qs['PRECRACK_QUAD4']) == nn + 4
    with pytest.raises(ValueError):
        mesh_v06c.build(5e-4, 1e-4)


def test_calibrated_lever_reaches_the_target(mmb_ref):
    c, mix, model, ref = mmb_ref
    assert mix == pytest.approx(MIX, abs=1e-6) and abs(ref['mix_a0'] - MIX) < 1e-3
    r = flexure.mmb(model, A0, c, L)
    assert r['contact_pairs'] == 0 and r['min_gap'] > 0
    assert abs(c / mesh_v06c.lever_c_beam(MIX, L) - 1) < 0.1
    # A longer lever opens the crack more: the mode II share falls.
    assert flexure.mmb(model, A0, 1.2 * c, L)['mix'] < r['mix']
    assert np.all(np.diff(ref['C_grid']) > 0) and ref['fit']['residual'] < 1e-3


def test_deck_settings():
    d = deck('V06c')
    card = next(x['Cohesive'] for x in d['materials'] if x.get('Cohesive'))
    bulk = [x for x in d['materials'] if x.get('Elastic')]
    assert card['law'] == 'bk' and card['bk_eta'] == ETA and card['eta_visc'] == 1.25e-4
    # One bulk card for the arms and the lever: the solver takes one with a cohesive interface.
    assert len(bulk) == 1 and bulk[0]['regions'] == [0, mesh_v06c.LEVER_REGION]
    assert d['mesh']['precrack_block'] == mesh_v06b.PRECRACK_BLOCK and d['allow_experimental'] is True
    m = mesh_v06c.build(0.01, 0.05, ny=1)
    mask = run_v06a.constrained_mask(len(m['coords']), d, m['nsets'])
    assert mask[m['nsets']['hinge_lower']][:, [0, 2]].all() and mask[m['nsets']['lever_load'], 2].all()
    assert not mask[m['nsets']['hinge_upper']][:, [0, 2]].any()


@pytest.mark.skipif(importlib.util.find_spec('tifem') is None, reason='TiFEM not installed')
def test_deck_passes_the_solver_schema(tmp_path):
    d = copy.deepcopy(deck('V06c'))
    d['mesh']['file'] = str(mesh_v06b.write_inp(tmp_path / 'mmb.inp', mesh_v06c.build(5e-3, 0.05, ny=1)))
    (tmp_path / 'deck.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    code = ('import sys, yaml\n'
            'from tifem.Sim_managers.config.loader import ConfigLoader\n'
            'c = ConfigLoader.from_dict(yaml.safe_load(open(sys.argv[1])))\n'
            'print("materials", len(c.materials))\n')
    run = subprocess.run([sys.executable, '-c', code, str(tmp_path / 'deck.yaml')], capture_output=True, text=True,
                         check=False)
    assert run.returncode == 0, run.stderr[-2000:]
    assert 'materials 2' in run.stdout


@pytest.mark.skipif(importlib.util.find_spec('tifem') is None, reason='TiFEM not installed')
def test_refined_path_passes_the_solver_schema(tmp_path):
    d = copy.deepcopy(deck('V06c'))
    d['mesh']['file'] = str(mesh_v06b.write_inp(tmp_path / 'mmb.inp', mesh_v06c.build(5e-3, 0.05, ny=1)))
    run_v06b.apply_load_path(d, 'lever_load', -3e-3, path_options(), 2.4e-3)
    (tmp_path / 'deck.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    code = ('import sys, yaml\n'
            'from tifem.Sim_managers.config.loader import ConfigLoader\n'
            'c = ConfigLoader.from_dict(yaml.safe_load(open(sys.argv[1])))\n'
            'print("materials", len(c.materials))\n')
    run = subprocess.run([sys.executable, '-c', code, str(tmp_path / 'deck.yaml')], capture_output=True, text=True,
                         check=False)
    assert run.returncode == 0, run.stderr[-2000:]


# End of the ramp and load path -----------------------------------------------------------------

def path_options(load_path='refined', knee=0.8, knee_time=0.3, n_steps=400):
    return argparse.Namespace(load_path=load_path, knee=knee, knee_time=knee_time, n_steps=n_steps)


def test_beam_branch_and_the_end_short_of_the_saddle():
    for m in PAR['mode_fractions']:
        c = mesh_v06c.lever_c_beam(m, L)
        bt = flexure.mmb_beam(1.0, A0, c, L, E, B, H)
        pk = flexure.mmb_lefm(A0, c, L, E, B, H, *LAW)
        assert pk['P'] == pytest.approx(math.sqrt(flexure.bk(bt['mix'], *LAW) / (bt['G_I'] + bt['G_II'])))
        assert pk['deflection'] == pytest.approx(bt['C'] * pk['P']) and pk['mix'] == pytest.approx(m)
        # Below the saddle the mix stays and the load falls as 1 / a.
        for a in (0.045, 0.05, L):
            r = flexure.mmb_lefm(a, c, L, E, B, H, *LAW)
            assert r['P'] * a == pytest.approx(pk['P'] * A0) and r['mix'] == pytest.approx(m)
        # The former end, 2.5 times the peak deflection, takes the beam crack past the saddle.
        assert flexure.mmb_lefm(L, c, L, E, B, H, *LAW)['deflection'] < 2.5 * pk['deflection']
        end, rec = run_v06c.end_deflection(c, A0, L, E, B, H, LAW)
        assert rec['end_rule'] == 'end_crack' and rec['a_end_beam_m'] == pytest.approx(A0 + 0.7 * (L - A0))
        assert rec['lever_load_end_beam_N'] == pytest.approx(pk['P'] * A0 / rec['a_end_beam_m'])
        # Past the peak with margin: deflection above it, load down to a0 / a_end of it.
        assert 1.1 * pk['deflection'] < end < flexure.mmb_lefm(L, c, L, E, B, H, *LAW)['deflection']
    with pytest.raises(ValueError):
        flexure.mmb_lefm(1.01 * L, c, L, E, B, H, *LAW)
    pk = flexure.mmb_lefm(A0, C_HALF, L, E, B, H, *LAW)
    end, rec = run_v06c.end_deflection(C_HALF, A0, L, E, B, H, LAW, end_factor=2.5)
    assert end == pytest.approx(2.5 * pk['deflection']) and rec['end_rule'] == 'end_factor'
    assert end == pytest.approx(0.00609164585016443, rel=1e-9)  # the end of the GB10 runs
    assert run_v06c.end_deflection(C_HALF, A0, L, E, B, H, LAW, end=-4e-3)[0] == 4e-3
    with pytest.raises(ValueError):
        run_v06c.end_deflection(C_HALF, A0, L, E, B, H, LAW, end_crack=1.0)
    # The deck carries the default end of mode fraction 0.5 at dx 0.5 mm.
    end, _ = run_v06c.end_deflection(C_HALF, A0, L, E, B, H, LAW)
    assert -run_v06b.driven(deck('V06c'), 'lever_load')['value']['end'] == pytest.approx(end, rel=2e-3)


def test_refined_load_path():
    d = deck('V06c')
    rec = run_v06b.apply_load_path(d, 'lever_load', -3e-3, path_options(), 2.4e-3)
    value = run_v06b.driven(d, 'lever_load')['value']
    assert value['type'] == 'tabular' and value['table'] == [[0.0, 0.0], [0.3, pytest.approx(-1.92e-3)],
                                                             [1.0, -3e-3]]
    assert v06a.prescribed(value, 0.15) == pytest.approx(-0.96e-3)
    assert v06a.prescribed(value, 0.65) == pytest.approx(-2.46e-3)
    assert rec['increment_after_knee_m'] == pytest.approx(1.08e-3 / 280)
    assert rec['increment_after_knee_m'] < rec['increment_ramp_m'] < rec['increment_before_knee_m']
    assert rec['end_over_peak_deflection'] == pytest.approx(1.25)
    with pytest.raises(ValueError, match='not a ramp'):
        run_v06b.set_ramp_end(d, 'lever_load', -1e-3)
    with pytest.raises(ValueError, match='knee'):
        run_v06b.apply_load_path(deck('V06c'), 'lever_load', -3e-3, path_options(knee=1.3), 2.4e-3)
    d = deck('V06c')
    rec = run_v06b.apply_load_path(d, 'lever_load', -3e-3, path_options('ramp'), 2.4e-3)
    assert rec['load_path'] == 'ramp' and 'knee_deflection_m' not in rec
    assert run_v06b.driven(d, 'lever_load')['value']['end'] == -3e-3


def test_mmb_driver_records_the_end_rule_and_path(monkeypatch):
    got = {}

    def fake_drive(case_id, a, d, mesh, name, write, sizes, extra, columns, channels):
        got.update(d=d, extra=extra)
        return 0

    monkeypatch.setattr(run_v06b, 'drive', fake_drive)
    args = ['--mode-fraction', '0.75', '--lever', 'beam', '--dx', '0.01', '--ny', '1']
    assert run_v06c.main(args + ['--load-path', 'refined', '--eta-visc', '2.5e-4']) == 0
    d, ex = got['d'], got['extra']
    assert ex['end_rule'] == 'end_crack' and ex['load_path'] == 'refined' and ex['end_over_peak_deflection'] > 1.1
    table = run_v06b.driven(d, 'lever_load')['value']['table']
    assert table[-1][1] == pytest.approx(-ex['end_lever_deflection_m'])
    assert table[1] == [0.3, pytest.approx(-0.8 * ex['deflection_peak_beam_m'])]
    assert run_v06b.set_eta_visc(d, None) == 2.5e-4
    assert run_v06c.main(args + ['--end-factor', '2.5']) == 0
    ex = got['extra']
    assert ex['end_rule'] == 'end_factor' and ex['load_path'] == 'ramp'
    assert ex['end_over_peak_deflection'] == pytest.approx(2.5)
    assert run_v06b.driven(got['d'], 'lever_load')['value']['end'] == pytest.approx(-ex['end_lever_deflection_m'])
    with pytest.raises(SystemExit):
        run_v06c.main(args + ['--end-crack', '1.2'])


def test_lever_channels():
    import types
    m = mesh_v06c.build(0.01, 0.05, ny=1)
    n = len(m['coords'])
    U, f = np.zeros((n, 3)), np.zeros((n, 3))
    ns = m['nsets']
    U[ns['hinge_upper'], 2], U[ns['hinge_lower'], 2] = 1e-4, -2e-4
    U[ns['saddle_center'], 2], U[ns['lever_load'], 2] = -3e-4, -5e-4
    f[ns['lever_load'], 2] = -10.0 / 2
    nf, n_int, n_crack = 4, len(m['coh_bottom']), m['n_crack_faces']
    rows = n_int + len(m['pre_bottom'])
    F = np.zeros((rows, 8, 3))
    F[n_int + n_crack:, :4, 2] = 30.0 / (4 * m['n_saddle_faces'])
    probe = types.SimpleNamespace(nf=nf, n_int=n_int, n_crack=n_crack, info=dict(c_m=0.05, L_m=L), nodal_rule=True,
                                  sep=np.zeros((rows, 4, 3)), nrm=np.tile([0.0, 0.0, 1.0], (rows, 4, 1)))
    ch = run_v06c.mmb_channels(U, f, np.zeros_like(f), F, ns, probe)
    assert ch['P_N'] == pytest.approx(10.0) and ch['F_saddle_N'] == pytest.approx(30.0)
    assert ch['F_hinge_N'] == pytest.approx(20.0) and ch['opening_end_m'] == pytest.approx(3e-4)
    assert ch['w_lever_rigid_m'] == pytest.approx(3e-4 + 0.05 / L * (3e-4 + 1e-4))
    assert ch['lever_disp_m'] == pytest.approx(5e-4)


# Extractor -------------------------------------------------------------------------------------

def test_ideal_run_meets_the_limits(tmp_path, mmb_ref):
    c, _, model, ref = mmb_ref
    out = v06c.extract(make_mmb_run(tmp_path, mmb_history(ref, c), c), case('V06c'), model=model)
    comp = find(out, 'initial_compliance', '')[0]
    assert comp['error'] < 1e-9 and comp['within_limit'] is True
    assert find(out, 'initial_compliance', 'beam_theory')[0]['threshold'] is None
    w = find(out, 'dissipated_energy', 'local_fully_separated')[0]
    assert w['error'] < 1e-9 and w['threshold'] is None
    path = find(out, 'dissipated_energy', 'local_path_integral')[0]
    assert path['threshold'] == 2 and path['note'].startswith('blocked: cohesive_final.npz')
    assert w['reference'] == pytest.approx(find(out, 'dissipated_energy', 'local_bk_target_mix')[0]['reference'])
    g = find(out, 'energy_release_rate', 'compliance_crack')[0]
    assert g['error'] < 1e-6 and g['reference'] == pytest.approx(flexure.bk(MIX, GIC, GIIC, ETA))
    assert find(out, 'front_mode_fraction')[0]['error'] < 1e-12
    assert find(out, 'lever_force_ratio')[0]['observed'] < 1e-9
    assert find(out, 'force_balance')[0]['observed'] < 1e-12
    assert find(out, 'probe_deflection_mismatch')[0]['observed'] < 1e-15
    assert find(out, 'dirichlet_residual_displacement')[0]['observed'] < 1e-15


def test_point_mix_reference_and_wrong_mix(tmp_path, mmb_ref):
    c, _, model, ref = mmb_ref
    rows = mmb_history(ref, c, d_full_scale=1.03)
    out = v06c.extract(make_mmb_run(tmp_path, rows, c), case('V06c'), model=model)
    w = find(out, 'dissipated_energy', 'local_fully_separated')[0]
    assert abs(w['error'] - 3.0) < 1e-6 and w['threshold'] is None
    # The front ran at another mix than the lever was set for.
    rows = mmb_history(ref, c)
    for r in rows[1:]:
        if r['mix_full'] == r['mix_full']:
            r['mix_full'] = 0.6
    out = v06c.extract(make_mmb_run(tmp_path, rows, c, name='cpu-mix'), case('V06c'), model=model)
    assert find(out, 'front_mode_fraction')[0]['error'] == pytest.approx(0.1)


def test_lever_arm_must_be_recorded(tmp_path, mmb_ref):
    c, _, model, ref = mmb_ref
    run = make_mmb_run(tmp_path, mmb_history(ref, c), c)
    (run / 'run_info.json').write_text(json.dumps(dict(dx_m=DX)))
    with pytest.raises(ValueError, match='c_m'):
        v06c.extract(run, case('V06c'), model=model)


def test_peak_change_needs_the_same_mode_fraction(tmp_path, mmb_ref):
    c, _, _, ref = mmb_ref
    a = make_mmb_run(tmp_path, mmb_history(ref, c), c, name='cpu-ref')
    b = make_mmb_run(tmp_path, mmb_history(ref, c, p_scale=1.01), c, name='cpu-near')
    r = v06c.compare_peaks(b, a, case('V06c'))[0]
    assert abs(r['observed'] - 1.0) < 1e-9 and r['within_limit'] is True
    other = make_mmb_run(tmp_path, mmb_history(ref, c), c, name='cpu-other', target=0.25)
    with pytest.raises(ValueError, match='mode fractions'):
        v06c.compare_peaks(other, a, case('V06c'))
    out = tmp_path / 'compare.csv'
    compare_v06c.main([str(b), str(a), '--out', str(out)])
    assert out.read_text().count('V06c') >= 2


def test_load_rising_past_the_saddle_keeps_the_initiation_peak(tmp_path, mmb_ref):
    c, _, model, ref = mmb_ref
    rows = mmb_history(ref, c)
    p_pk = max(r['P_N'] for r in rows[1:])
    # The front passes the saddle and the load rises above the initiation peak.
    for j, r in enumerate(rows[-20:]):
        r['a_m'] = r['a_row_min_m'] = L + (j + 1) * DX / 4
        r['P_N'] = p_pk * (1.05 + 0.01 * j)
    run = make_mmb_run(tmp_path, rows, c)
    assert v06b.peak(v06a.read_probes(run / 'probes.csv'), 2.0)[0] is None
    out = v06c.extract(run, case('V06c'), model=model)
    pk = find(out, 'peak_force')[0]
    assert pk['observed'] == pytest.approx(2 * p_pk) and 'before the crack front reaches x = L' in pk['note']
    assert find(out, 'process_zone_elements', 'at_peak')[0]['within_limit'] is True
    assert find(out, 'energy_release_rate', 'compliance_crack')[0]['observed'] is not None
    # A load still rising when the front reaches the saddle has no peak.
    rows = mmb_history(ref, c)
    for k, r in enumerate(rows[1:]):
        r['P_N'] = 1.0 + k
    for j, r in enumerate(rows[-20:]):
        r['a_m'] = r['a_row_min_m'] = L + (j + 1) * DX / 4
    out = v06c.extract(make_mmb_run(tmp_path, rows, c, name='cpu-rising'), case('V06c'), model=model)
    assert 'no peak before the load introduction' in find(out, 'peak_force')[0]['note']
    assert find(out, 'process_zone_elements', 'at_peak')[0]['note'].startswith('blocked')


def test_lever_ratio_names_the_saddle_position(tmp_path, mmb_ref):
    c, _, model, ref = mmb_ref
    rows = mmb_history(ref, c)
    shift = 5e-4  # saddle resultant at L + shift: F_saddle = P (L + c) / (L + shift)
    for r in rows[1:]:
        r['F_saddle_N'] = r['P_N'] * (L + c) / (L + shift)
        r['F_hinge_N'] = r['F_saddle_N'] - r['P_N']
    row = find(v06c.extract(make_mmb_run(tmp_path, rows, c), case('V06c'), model=model), 'lever_force_ratio')[0]
    ratio = c / (c + L)
    assert row['observed'] == pytest.approx(100 * abs(1 - (L + shift) / (L + c) - ratio) / ratio)
    assert 'x = L +0.0005 m (+0.25 dx' in row['note']


def test_dissipation_extrapolated_to_zero_viscosity(tmp_path, mmb_ref):
    c, _, _, ref = mmb_ref

    def eta(v):
        return lambda d: run_v06b.set_eta_visc(d, v)

    a = make_mmb_run(tmp_path, mmb_history(ref, c, d_full_scale=1.04), c, name='cpu-eta2', edit=eta(2.5e-4))
    b = make_mmb_run(tmp_path, mmb_history(ref, c, d_full_scale=1.02), c, name='cpu-eta1', edit=eta(1.25e-4))
    rows = v06c.compare_viscosity(a, b, case('V06c'))
    assert [round(r['observed'], 9) for r in rows if r['quantity'] == 'dissipation_ratio'] == [1.04, 1.02]
    zero = [r for r in rows if r['variant'] == 'zero_viscosity'][0]
    assert abs(zero['observed'] - 1.0) < 1e-9 and zero['threshold'] is None
    share = [r for r in rows if r['quantity'] == 'viscous_dissipation_share'][0]
    assert share['observed'] == pytest.approx(2.0) and share['threshold'] is None
    with pytest.raises(ValueError, match='both runs'):
        v06c.compare_viscosity(b, b, case('V06c'))
    other = make_mmb_run(tmp_path, mmb_history(ref, c), c, name='cpu-other', target=0.25, edit=eta(2.5e-4))
    with pytest.raises(ValueError, match='differ'):
        v06c.compare_viscosity(other, b, case('V06c'))
    out = tmp_path / 'visc.csv'
    compare_v06c.main([str(a), str(b), '--viscosity', '--out', str(out)])
    assert 'zero_viscosity' in out.read_text()
