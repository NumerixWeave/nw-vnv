"""V06b mesh writer, deck, independent reference, probe layout and extractor on synthetic runs built
from the independent compliance. No solver."""
import copy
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

import compare_v06b
import mesh_v06b
import run_v06a
import run_v06b
from synth import case, deck, find
from vvlib import fem, flexure, io, v06a, v06b

PAR = case('V06b')['parameters']
DIMS = PAR['proposed_dimensions_m']
E, NU, GIC, GIIC, ETA = PAR['E_Pa'], PAR['nu'], PAR['GIc_J_m2'], PAR['GIIc_J_m2'], PAR['bk_eta']
B, H, A0, S = DIMS['width'], DIMS['arm_thickness'], DIMS['initial_crack'], DIMS['span_or_length']
L = S / 2
DX = 2e-3  # coarse synthetic mesh: 60 elements along the span, the notch 20


@pytest.fixture(scope='module')
def enf_ref(tmp_path_factory):
    """Independent model of the coarse synthetic mesh and its reference (compliance sweep and fit)."""
    m = mesh_v06b.build(DX, nz=2, ny=1)
    path = mesh_v06b.write_inp(tmp_path_factory.mktemp('enf') / 'enf.inp', m)
    mesh, q, qs = v06a.read_mesh(path)
    model = flexure.Model.from_mesh(mesh, q, qs, E, NU)
    return model, v06b.reference('V06b', model, A0, L)


def branch(fit, Gc):
    """Full-width load and deflection of the LEFM branch at crack length a for the full-width
    compliance fit: P = sqrt(2 b Gc / (dC/da)), deflection C P."""
    def at(a):
        P = math.sqrt(2 * B * Gc / flexure.compliance_slope(fit, a))
        return P, flexure.compliance_at(fit, a) * P
    return at


def history(ref, n=200, n_el=100, Gc=GIIC, mix=1.0, p_scale_elastic=1.0, d_full_scale=1.0, pz=8.0, fac=2.0,
            disp='deflection_m', p_scale=1.0, lever=None):
    """Probe rows (half-width values) of an ideal specimen with the independent compliance: n_el
    linear steps up to the LEFM load at a0, then n - n_el steps along the LEFM branch with the
    crack growing evenly to 0.9 L. The deflection follows the deck ramp (end = deflection at
    a0 / time of the last linear step) over the linear steps only. `lever` = c (m) adds the MMB
    fixture columns."""
    fit = dict(ref['fit'], p=ref['fit']['p'] / fac)
    C_a0 = ref['C_a0'] / fac
    at = branch(fit, Gc)
    Pc = at(A0)[0]
    dc = C_a0 * Pc
    nan = float('nan')
    rows = [dict(step=-1, time_s=0.0, a_m=A0, a_row_min_m=A0, x_damage_tip_m=nan, converged=True, iterations=0,
                 substeps=0, cuts=0, mix_full=nan, mix_min_full=nan, mix_max_full=nan)]
    for k in range(n):
        t = (k + 1) / n
        if k < n_el:
            a, d = A0, dc * (k + 1) / n_el
            P = p_scale_elastic * d / C_a0
        else:
            a = A0 + (0.9 * L - A0) * (k + 1 - n_el) / (n - n_el)
            P, d = at(a)
        P *= p_scale
        prop = a > A0
        area = (a - A0) * B / fac
        diss = Gc * area
        dmg = 0.0 if k < n_el // 2 else (1.0 if prop else 0.5)
        e_bulk = 0.5 * P * d / fac
        row = dict(step=k, time_s=t, P_N=P / fac, R_left_N=0.5 * P / fac, R_right_N=0.5 * P / fac, Rx_left_N=0.0,
                   residual_free_N=1e-9, W_ext_J=e_bulk + diss, E_bulk_J=e_bulk, E_coh_J=0.0, W_coh_J=diss,
                   D_local_J=diss, D_full_J=d_full_scale * diss, D_I_full_J=(1 - mix) * d_full_scale * diss,
                   D_II_full_J=mix * d_full_scale * diss, A_full_m2=area, Gc_full_J=diss,
                   mix_full=mix if prop else nan, mix_min_full=mix if prop else nan, mix_max_full=mix if prop else nan,
                   D_precrack_J=0.0, contact_force_N=1.0, gap_min_m=-1e-9, damage_max=dmg, a_m=a, a_row_min_m=a,
                   x_damage_tip_m=a + pz * DX if dmg > 0 else nan, pz_elements=pz if dmg > 0 else 0.0,
                   pz_elements_row_min=pz if dmg > 0 else 0.0, converged=True, iterations=3, newton_residual=1e-9,
                   substeps=1, cuts=0)
        row[disp] = d
        if lever is not None:
            Pm = P / fac
            row.update(lever_disp_m=d, F_saddle_N=Pm * (lever + L) / L, F_hinge_N=Pm * lever / L, R_left_N=0.25 * Pm,
                       R_right_N=0.75 * Pm)
        rows.append(row)
    return rows


def ramp_end(rows, disp='deflection_m', n_el=100):
    """Deck ramp end (m) that the linear steps of history() follow."""
    r = rows[n_el]
    return r[disp] / r['time_s']


def write_probes(path, columns, rows):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(columns)
        for r in rows:
            w.writerow([repr(float(r.get(c, 0.0))) if isinstance(r.get(c, 0.0), float) else str(r.get(c, 0.0))
                        for c in columns])


def make_enf_run(tmp, rows, name='cpu-synthetic-V06b', written=(0, 49, 99), mesh_kw=None, edit=None):
    run = tmp / name
    (run / 'results').mkdir(parents=True)
    m = mesh_v06b.build(DX, nz=2, ny=1, **(mesh_kw or {}))
    mesh_file = mesh_v06b.write_inp(run / 'mesh' / 'enf.inp', m)
    d = deck('V06b')
    d['mesh']['file'] = str(mesh_file)
    run_v06b.set_ramp_end(d, 'load_line', -ramp_end(rows))
    if edit is not None:
        edit(d)
    (run / 'resolved.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    write_probes(run / 'probes.csv', run_v06b.COLUMNS, rows)
    by_step = {int(r['step']): r for r in rows}
    for k in written:
        u = np.zeros((len(m['coords']), 3))
        u[m['nsets']['load_line'], 2] = -by_step[k]['deflection_m']
        io.write_npz_step(run / 'results', k, by_step[k]['time_s'], 1.0 / 200, {'displacement': u})
    (run / 'run_info.json').write_text(json.dumps(dict(dx_m=DX, n_steps=200, K_Pa_m=1e14,
                                                       damage_full=run_v06b.DAMAGE_FULL)))
    return run


# Mesh -------------------------------------------------------------------------------------------

def test_mesh_counts_of_the_study_levels():
    s = [mesh_v06b.sizes(dx) for dx in PAR['dx_m']]
    assert [x['nodes'] for x in s] == [4338, 8658, 17298]
    assert [x['cohesive'] for x in s] == [320, 640, 1280] and [x['precrack'] for x in s] == [160, 320, 640]
    with pytest.raises(ValueError):
        mesh_v06b.build(7e-4)
    with pytest.raises(ValueError):
        mesh_v06b.build(5e-4, nz=3)
    with pytest.raises(ValueError, match='odd'):
        mesh_v06b.build(S / 239)


def test_mesh_file_blocks_and_sets(tmp_path):
    m = mesh_v06b.build(5e-4)
    mesh, q, qs = v06a.read_mesh(mesh_v06b.write_inp(tmp_path / 'enf.inp', m))
    nc, npre = len(m['coh_bottom']), len(m['pre_bottom'])
    assert np.array_equal(qs['COHESIVE_QUAD4'], np.arange(nc))
    assert np.array_equal(qs['COHESIVE_QUAD4_top'], np.arange(nc, 2 * nc))
    assert np.array_equal(qs['PRECRACK_QUAD4'], np.arange(2 * nc, 2 * nc + npre))
    assert np.array_equal(qs['PRECRACK_QUAD4_top'], np.arange(2 * nc + npre, 2 * nc + 2 * npre))
    fem.check_jacobians(mesh.coords, mesh.conn)
    X = mesh.coords
    for bot, top in ((m['coh_bottom'], m['coh_top']), (m['pre_bottom'], m['pre_top'])):
        assert np.array_equal(X[bot], X[top]) and not np.intersect1d(bot, top).size
        n = np.cross(X[bot[:, 1]] - X[bot[:, 0]], X[bot[:, 3]] - X[bot[:, 0]])
        assert np.all(n[:, 2] > 0) and np.allclose(X[bot][..., 2], 0.0)
    assert np.isclose(X[m['coh_bottom']][..., 0].min(), A0) and np.isclose(X[m['pre_bottom']][..., 0].max(), A0)
    for name, x, z in (('support_left', 0.0, -H), ('support_right', S, -H), ('load_line', L, H),
                       ('lower_end_mid', 0.0, -H / 2), ('upper_end_mid', 0.0, H / 2)):
        rows = mesh.nsets[name]
        assert np.allclose(X[rows, 0], x) and np.allclose(X[rows, 2], z) and len(rows) == 3, name
    assert np.allclose(X[mesh.nsets['side_sym'], 1], 0.0) and np.isclose(np.ptp(X[:, 1]), B / 2)
    # The solver puts the intact rows first and the failed ones after them.
    conn = mesh_v06b.solver_connectivity(m)
    assert conn.shape == (nc + npre, 8) and np.array_equal(conn[nc:, :4], m['pre_bottom'])


# Deck -------------------------------------------------------------------------------------------

def test_deck_settings_and_variant_options():
    d = run_v06a.configure(deck('V06b'), 2.5e-4, 800, K=1e15)
    mech, tm = d['solver']['mechanical'], d['solver']['time']
    assert mech['linear_solver'] == 'cg' and mech['nk_krylov_maxiter'] == 40000
    assert tm['n_steps'] == 800 and tm['dt'] == pytest.approx(1 / 800)
    card = next(x['Cohesive'] for x in d['materials'] if x.get('Cohesive'))
    assert card['K_n'] == card['K_s'] == 1e15 and card['law'] == 'bk' and card['bk_eta'] == ETA
    assert card['eta_visc'] == 1.25e-4 and d['allow_experimental'] is True
    assert d['mesh']['cohesive_block'] == mesh_v06b.COHESIVE_BLOCK
    assert d['mesh']['precrack_block'] == mesh_v06b.PRECRACK_BLOCK
    old = run_v06b.set_ramp_end(d, 'load_line', -0.004)
    assert old == -0.003 and run_v06b.set_ramp_end(d, 'load_line', -0.003) == -0.004
    m = mesh_v06b.build(0.01, ny=1)
    mask = run_v06a.constrained_mask(len(m['coords']), d, m['nsets'])
    ns = m['nsets']
    assert mask[ns['support_left']][:, [0, 2]].all() and mask[ns['support_right'], 2].all()
    assert mask[ns['load_line'], 2].all() and mask[ns['side_sym'], 1].all()


@pytest.mark.skipif(importlib.util.find_spec('tifem') is None, reason='TiFEM not installed')
def test_deck_passes_the_solver_schema(tmp_path):
    d = copy.deepcopy(deck('V06b'))
    d['mesh']['file'] = str(mesh_v06b.write_inp(tmp_path / 'enf.inp', mesh_v06b.build(5e-3, ny=1)))
    (tmp_path / 'deck.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    code = ('import sys, yaml\n'
            'from tifem.Sim_managers.config.loader import ConfigLoader\n'
            'c = ConfigLoader.from_dict(yaml.safe_load(open(sys.argv[1])))\n'
            'print("blocks", c.mesh.cohesive_block, c.mesh.precrack_block)\n')
    run = subprocess.run([sys.executable, '-c', code, str(tmp_path / 'deck.yaml')], capture_output=True, text=True,
                         check=False)
    assert run.returncode == 0, run.stderr[-2000:]
    assert 'blocks COHESIVE_QUAD4 PRECRACK_QUAD4' in run.stdout


# Independent reference -------------------------------------------------------------------------

def test_stiffness_has_the_rigid_modes():
    m = mesh_v06b.build(5e-3, ny=1)
    K = flexure.stiffness(m['coords'], m['hex8'], E, NU)
    X = m['coords']
    for u in (np.tile([1.0, 0, 0], (len(X), 1)), np.stack([-X[:, 1], X[:, 0], 0 * X[:, 0]], axis=1)):
        assert np.abs(K @ u.ravel()).max() < 1e-6 * abs(K).max()


def test_enf_reference_is_mode_ii_with_contact(enf_ref):
    model, ref = enf_ref
    r = flexure.enf(model, A0)
    gap = r['sol']['u'][model.pairs[r['sol']['crack'], 1], 2] - r['sol']['u'][model.pairs[r['sol']['crack'], 0], 2]
    assert gap.min() > -1e-15 and np.all(r['sol']['contact_force'] >= 0) and r['contact_pairs'] > 0
    assert r['G_I_per_P2'] < 1e-4 * r['G_II_per_P2']
    # Beam theory is asymptotic only: the fully integrated HEX8 arms of this coarse mesh lock in
    # bending and are stiffer than the beam.
    assert 0.7 < r['C'] / 2 / flexure.enf_compliance_beam(A0, L, E, B, H) < 1.0
    assert 0.4 < r['G_II_per_P2'] / 4 / flexure.enf_G_beam(1.0, A0, E, B, H) < 1.0
    # The compliance grows with the crack length like C0 + m a^3.
    assert np.all(np.diff(ref['C_grid']) > 0) and ref['fit']['residual'] < 1e-3 and abs(ref['mix_a0'] - 1) < 1e-4
    # Without contact the notch faces pass through each other and the beam is softer.
    free = model.solve(A0, flexure.enf_dirichlet(1e-4), contact=False)
    assert (free['u'][model.pairs[free['crack'], 1], 2] - free['u'][model.pairs[free['crack'], 0], 2]).min() < 0


def test_bk_endpoints_and_cubic_fit():
    assert flexure.bk(0.0, GIC, GIIC, ETA) == GIC and flexure.bk(1.0, GIC, GIIC, ETA) == GIIC
    assert flexure.bk(0.5, GIC, GIIC, ETA) == pytest.approx(GIC + (GIIC - GIC) * 0.5 ** ETA)
    assert run_v06b.bk(np.array([0.0, 1.0]), GIC, GIIC, ETA).tolist() == [GIC, GIIC]
    a = np.linspace(0.03, 0.057, 8)
    fit = flexure.fit_compliance(a, 2e-6 + 3e-3 * a ** 3)
    assert np.allclose(fit['p'], [2e-6, 0.0, 0.0, 3e-3], rtol=1e-8, atol=1e-12) and fit['residual'] < 1e-10
    assert flexure.compliance_slope(fit, 0.04) == pytest.approx(9e-3 * 0.04 ** 2)
    C = flexure.compliance_at(fit, np.array([0.035, 0.05]))
    assert np.allclose(flexure.crack_from_compliance(fit, C), [0.035, 0.05])
    assert np.isnan(flexure.crack_from_compliance(fit, np.array([1.0]))[0])


def test_line_weights_sum_to_one():
    m = mesh_v06b.build(5e-4)
    w = flexure.line_weights(m['coords'], m['nsets']['load_line'])
    assert w.sum() == pytest.approx(1.0) and np.allclose(sorted(w), [0.25, 0.25, 0.5])


# Driver probe ----------------------------------------------------------------------------------

def test_interface_state_mix_and_front():
    x = np.tile([0.040, 0.0405, 0.041, 0.0415], 2)[:, None]
    rows = [np.arange(8)[:, None] < 4, np.arange(8)[:, None] >= 4]
    damage = np.array([1.0, 1.0, 0.3, 0.0, 1.0, 0.2, 0.0, 0.0])[:, None]
    area = np.full((8, 1), 1e-7)
    work = np.full((8, 1), GIIC * 1e-7)
    work_n = np.where(np.arange(8) == 1, 0.5 * GIIC * 1e-7, 0.0)[:, None]
    z = np.zeros((8, 1))
    st = run_v06b.interface_state(x, rows, area, damage, work, z, work_n, z, 5e-4, A0, (GIC, GIIC, ETA))
    assert st['A_full_m2'] == pytest.approx(3e-7) and st['D_full_J'] == pytest.approx(3 * GIIC * 1e-7)
    assert st['D_I_full_J'] == pytest.approx(0.5 * GIIC * 1e-7) and st['mix_min_full'] == pytest.approx(0.5)
    assert st['mix_full'] == pytest.approx(1 - 0.5 / 3) and st['mix_max_full'] == 1.0
    assert st['Gc_full_J'] == pytest.approx(1e-7 * (2 * GIIC + flexure.bk(0.5, GIC, GIIC, ETA)))
    assert st['a_m'] == 0.0405 and st['a_row_min_m'] == 0.040 and st['x_damage_tip_m'] == 0.041
    assert st['pz_elements'] == pytest.approx(1.0) and st['pz_elements_row_min'] == pytest.approx(1.0)


class Field:
    """Stand-in for a Taichi field: a numpy array with to_numpy and fill."""

    def __init__(self, a):
        self.a = np.array(a)

    def to_numpy(self):
        return self.a.copy()

    def fill(self, v):
        self.a[...] = v


def stand_in_probe(tmp_path, monkeypatch, traction):
    """A Probe on a coarse mesh with stand-ins for taichi, the solver fields and the cohesive
    element (nodal rule). `traction(sep)` gives the top-face nodal force per point from the
    separation (C, 4, 3)."""
    fake_ti = types.SimpleNamespace(f64='f64', Vector=types.SimpleNamespace(
        field=lambda n, dtype, shape: Field(np.zeros((shape, n)))))
    monkeypatch.setitem(sys.modules, 'taichi', fake_ti)
    m = mesh_v06b.build(0.01, ny=1)
    n = len(m['coords'])
    conn = mesh_v06b.solver_connectivity(m)
    nc = len(conn)
    corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    dN = np.array([[[xk * (1 + eg * ek) / 4, ek * (1 + xg * xk) / 4] for xk, ek in corners] for xg, eg in corners])
    sim = types.SimpleNamespace(Nnodes=n, position=Field(m['coords']), Displacement=Field(np.zeros((n, 3))))
    coh = types.SimpleNamespace(connectivity=Field(conn), nface=4, N_qp=Field(np.eye(4)), dN_qp=Field(dN),
                                gp_w=Field(np.ones(4)), damage=Field(np.zeros((nc, 4))),
                                damage_new=Field(np.zeros((nc, 4))), f_elem=Field(np.zeros((nc, 8, 3))))

    def force(X, U, F, dt, commit):
        u = U.a
        sep = u[conn[:, 4:]] - u[conn[:, :4]]
        T = traction(sep)
        coh.f_elem.a[:, 4:] = T
        coh.f_elem.a[:, :4] = -T

    coh.Calc_Inner_Force_Cohesive = force
    probe = run_v06b.Probe(sim, types.SimpleNamespace(assemble_residual=lambda x, s, out: None), coh, m,
                           deck('V06b'), tmp_path / 'probes.csv', run_v06b.COLUMNS, run_v06b.enf_channels)
    return probe, sim, coh, m


def test_probe_splits_the_work_into_normal_and_shear(tmp_path, monkeypatch):
    k = 1e9
    probe, sim, coh, m = stand_in_probe(tmp_path, monkeypatch, lambda sep: k * sep)
    top = np.unique(m['coh_top'])
    s = 1e-6

    def state(ux, uz, time):
        sim.Displacement.a[top, 0] = ux
        sim.Displacement.a[top, 2] = uz
        return types.SimpleNamespace(converged=True, time=time, iterations=1, residual_norm=0.0, metadata={})

    probe.record(0, state(s, 0.0, 0.5))  # pure slip
    probe.record(1, state(s, 2 * s, 1.0))  # then opening at fixed slip
    i = slice(0, probe.n_int)
    pts = probe.W_gp[i].size
    # Linear springs: the work is the held energy; the normal part is 1/2 k (2 s)^2 per point.
    assert np.allclose(probe.W_gp[i], 0.5 * k * (s ** 2 + (2 * s) ** 2))
    assert np.allclose(probe.Wn_gp[i], 0.5 * k * (2 * s) ** 2)
    assert np.allclose(probe.W_gp[i], probe.held_gp[i]) and np.allclose(probe.Wn_gp[i], probe.heldn_gp[i])
    assert pts == 4 * len(m['coh_bottom'])
    probe.close(tmp_path / 'cohesive_final.npz')
    pr = v06a.read_probes(tmp_path / 'probes.csv')
    assert pr['D_local_J'][-1] == pytest.approx(0.0, abs=1e-18)


def test_attempt_counts():
    c = run_v06b.attempt_counts(np.array([-1e-9, 1e-9, 0.0]), np.array([0.0, 1.0, 0.5]), np.array([0.2, 1.0, 0.5]))
    assert c == dict(damaged=2, separated=1, loading=1, contact=1)


# Extractor -------------------------------------------------------------------------------------

def test_ideal_run_meets_the_limits(tmp_path, enf_ref):
    model, ref = enf_ref
    out = v06b.extract(make_enf_run(tmp_path, history(ref)), case('V06b'), model=model)
    c = find(out, 'initial_compliance', '')[0]
    assert c['error'] < 1e-9 and c['within_limit'] is True
    assert c['reference'] == pytest.approx(ref['C_a0'] / 2, rel=1e-12)
    assert find(out, 'initial_compliance', 'beam_theory')[0]['threshold'] is None
    w = find(out, 'dissipated_energy', 'local_fully_separated')[0]
    assert w['error'] < 1e-9 and w['within_limit'] is True and w['threshold'] == 2
    g = find(out, 'energy_release_rate', 'compliance_crack')[0]
    assert g['error'] < 1e-6 and g['threshold'] is None
    assert find(out, 'energy_release_rate', 'front_crack')[0]['error'] < 1e-6
    assert find(out, 'process_zone_elements', 'at_peak')[0]['within_limit'] is True
    assert find(out, 'front_mode_fraction')[0]['error'] < 1e-12
    assert find(out, 'force_balance')[0]['observed'] < 1e-12
    assert find(out, 'dirichlet_residual_displacement')[0]['observed'] < 1e-15
    assert find(out, 'probe_deflection_mismatch')[0]['observed'] < 1e-15
    assert find(out, 'peak_force_change')[0]['note'].startswith('blocked')
    assert find(out, 'peak_force')[0]['error'] < 1e-6
    assert len(out['series']['probes']) == 200 and len(out['series']['compliance_sweep']) == len(ref['a_grid'])


def test_stiff_arms_and_missing_work_fail(tmp_path, enf_ref):
    model, ref = enf_ref
    out = v06b.extract(make_enf_run(tmp_path, history(ref, p_scale_elastic=1.1, d_full_scale=1.05)), case('V06b'),
                       model=model)
    c = find(out, 'initial_compliance', '')[0]
    assert abs(c['error'] - 100 * (1 - 1 / 1.1)) < 1e-6 and c['within_limit'] is False
    w = find(out, 'dissipated_energy', 'local_fully_separated')[0]
    assert abs(w['error'] - 5.0) < 1e-6 and w['within_limit'] is False


def test_short_process_zone_and_mixed_front(tmp_path, enf_ref):
    model, ref = enf_ref
    out = v06b.extract(make_enf_run(tmp_path, history(ref, pz=3.0, mix=0.9)), case('V06b'), model=model)
    r = find(out, 'process_zone_elements', 'at_peak')[0]
    assert r['error'] == 2.0 and r['within_limit'] is False
    assert find(out, 'front_mode_fraction')[0]['error'] == pytest.approx(0.1)


def test_partial_run_and_geometry_refused(tmp_path, enf_ref):
    model, ref = enf_ref
    run = make_enf_run(tmp_path, history(ref)[:150], written=(0, 99))
    with pytest.raises(ValueError, match='before the total time'):
        v06b.extract(run, case('V06b'), model=model)
    out = v06b.extract(run, case('V06b'), model=model, allow_partial=True)
    assert any('before the total time' in w for w in out['warnings'])
    with pytest.raises(ValueError, match='geometry'):
        v06b.extract(make_enf_run(tmp_path, history(ref), name='cpu-a0', mesh_kw=dict(a0=0.05)), case('V06b'),
                     model=model)
    with pytest.raises(ValueError, match='differs from the case'):
        v06b.extract(make_enf_run(tmp_path, history(ref), name='cpu-E',
                                  edit=lambda d: d['materials'][0]['Elastic'].update(E=210e9)), case('V06b'),
                     model=model)


def test_nan_load_is_blocked(tmp_path, enf_ref):
    model, ref = enf_ref
    rows = history(ref)
    rows[5]['P_N'] = float('nan')
    out = v06b.extract(make_enf_run(tmp_path, rows), case('V06b'), model=model)
    for q in ('initial_compliance', 'peak_force', 'force_balance'):
        for r in find(out, q):
            assert r['observed'] is None and r['note'].startswith('blocked'), q


def test_peak_search_stops_where_the_front_reaches_the_load_line():
    t = np.linspace(0.0, 1.0, 7)
    a = np.array([A0, A0, A0, A0, 0.05, L, L + 1e-3])
    pr = dict(step=np.arange(-1.0, 6.0), time_s=t, P_N=np.array([0.0, 1, 2, 3, 2, 4, 5]), a_m=a)
    # Past x = L the load rises again; the global search finds no peak.
    assert v06b.peak(pr, 1.0)[1] == 'the load is largest at the last recorded step (no peak)'
    assert v06b.peak(pr, 2.0, a_limit=L) == ((2, 6.0, t[3]), '')
    # A load that rises until the front reaches x = L has no peak before it.
    rising = dict(pr, P_N=np.arange(7.0))
    pk, why = v06b.peak(rising, 1.0, a_limit=L)
    assert pk is None and 'before the crack front reaches' in why
    assert v06b.peak(rising, 1.0)[1].startswith('the load is largest at the last recorded step')
    pk, why = v06b.peak(dict(pr, a_m=np.full(7, L)), 1.0, a_limit=L)
    assert pk is None and 'from the first load step' in why
    pk, why = v06b.peak(dict(pr, a_m=np.where(t > 0.5, np.nan, A0)), 1.0, a_limit=L)
    assert pk is None and 'crack length' in why


def test_enf_driver_sets_the_path_and_viscosity(monkeypatch):
    got = {}

    def fake_drive(case_id, a, d, mesh, name, write, sizes, extra, columns, channels):
        got.update(d=d, extra=extra)
        return 0

    monkeypatch.setattr(run_v06b, 'drive', fake_drive)
    assert run_v06b.main(['--dx', '0.01', '--ny', '1']) == 0
    d, ex = got['d'], got['extra']
    peak = flexure.enf_compliance_beam(A0, L, E, B, H) * flexure.enf_peak_beam(GIIC, A0, E, B, H)
    assert ex['load_path'] == 'ramp' and ex['end_deflection_m'] == pytest.approx(0.003)
    assert run_v06b.driven(d, 'load_line')['value'] == run_v06b.driven(deck('V06b'), 'load_line')['value']
    assert ex['end_over_peak_deflection'] == pytest.approx(0.003 / peak)
    assert run_v06b.set_eta_visc(d, None) == 1.25e-4
    assert run_v06b.main(['--dx', '0.01', '--ny', '1', '--load-path', 'refined', '--eta-visc', '2.5e-4',
                          '--n-steps', '200']) == 0
    d, ex = got['d'], got['extra']
    value = run_v06b.driven(d, 'load_line')['value']
    assert value['type'] == 'tabular' and value['table'][-1] == [1.0, -0.003]
    assert v06a.prescribed(value, 0.3) == pytest.approx(-0.8 * peak)
    assert ex['increment_after_knee_m'] == pytest.approx((0.003 - 0.8 * peak) / 140)
    assert ex['increment_after_knee_m'] < ex['increment_ramp_m'] < ex['increment_before_knee_m']
    assert run_v06b.set_eta_visc(d, None) == 2.5e-4
    with pytest.raises(SystemExit):
        run_v06b.main(['--dx', '0.01', '--ny', '1', '--load-path', 'refined', '--knee', '2.0'])
    with pytest.raises(SystemExit):
        run_v06b.main(['--dx', '0.01', '--knee-time', '1.0'])


def test_peak_change_between_two_runs(tmp_path, enf_ref):
    _, ref = enf_ref
    a = make_enf_run(tmp_path, history(ref), name='cpu-ref')
    b = make_enf_run(tmp_path, history(ref, p_scale=1.02), name='cpu-near')
    c = make_enf_run(tmp_path, history(ref, p_scale=1.05), name='cpu-far')
    r = v06b.compare_peaks(b, a, case('V06b'))[0]
    assert abs(r['observed'] - 2.0) < 1e-9 and r['within_limit'] is True
    assert v06b.compare_peaks(c, a, case('V06b'))[0]['within_limit'] is False
    out = tmp_path / 'compare.csv'
    compare_v06b.main([str(b), str(a), '--out', str(out)])
    with open(out, newline='') as f:
        got = list(csv.DictReader(f))
    assert [r['quantity'] for r in got] == ['peak_force_change', 'peak_time']
    assert got[0]['case_id'] == 'V06b' and got[0]['run_id'] == 'cpu-near|cpu-ref'
