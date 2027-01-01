"""V04 extractor, comparison and driver variant logic on synthetic run folders. No solver."""
import json
import math
import shutil
import sys
import types

import numpy as np
import pytest
import yaml

from synth import FEM, case, deck, find
from vvlib import io, report, v04
import compare_v04
import mesh_v04
import run_v04

U, TOTAL = 6.0e-5, 30.0
R_OUT, R_THROAT, LENGTH = 5.0, 2.5, 20.0      # mm


def force(u):
    """Full-bar force (N) against extension (m) of the synthetic runs."""
    return 8000.0 * np.tanh(u / 2.0e-5)


def bar_nodes(ns, nz):
    """Quarter notched bar in mm: the unit square mapped onto the quarter disk
    (x = s sqrt(1 - t^2/2), y = t sqrt(1 - s^2/2)), radius R(z) with the notch root at z = L/2."""
    def radius(z):
        return R_OUT - (R_OUT - R_THROAT) * math.exp(-((z - LENGTH / 2) / (LENGTH / 8)) ** 2)

    def node(i, j, k):
        return i + (ns + 1) * (j + (ns + 1) * k)

    coords = []
    for k in range(nz + 1):
        z = LENGTH * k / nz
        for j in range(ns + 1):
            for i in range(ns + 1):
                s, t = i / ns, j / ns
                r = radius(z)
                coords.append([r * s * math.sqrt(1 - t * t / 2), r * t * math.sqrt(1 - s * s / 2), z])
    conn = [[node(i + p, j + q, k + h) for h in (0, 1) for p, q in ((0, 0), (1, 0), (1, 1), (0, 1))]
            for k in range(nz) for j in range(ns) for i in range(ns)]
    sets = {'sym_x': [node(0, j, k) for k in range(nz + 1) for j in range(ns + 1)],
            'sym_y': [node(i, 0, k) for k in range(nz + 1) for i in range(ns + 1)],
            'fixed_end': [node(i, j, 0) for j in range(ns + 1) for i in range(ns + 1)],
            'loaded_end': [node(i, j, nz) for j in range(ns + 1) for i in range(ns + 1)]}
    return np.array(coords), np.array(conn), sets


def write_bar_inp(path, ns=3, nz=8, shift=(0.0, 0.0, 0.0), drop=None):
    """.inp with the bar, a surface element block and an element set the reader must skip. The
    coordinates are offset by `shift` (mm); node set `drop` loses its first node."""
    coords, conn, sets = bar_nodes(ns, nz)
    coords = coords + np.asarray(shift)
    if drop is not None:
        sets[drop] = sets[drop][1:]
    lines = ['*Heading', '*Node']
    lines += [f'{n + 1}, {float(x)!r}, {float(y)!r}, {float(z)!r}' for n, (x, y, z) in enumerate(coords)]
    lines.append('*Element, type=C3D8, elset=bulk')
    lines += [f'{e + 1}, ' + ', '.join(str(n + 1) for n in c) for e, c in enumerate(conn)]
    lines += ['*Element, type=CPS4, elset=skin', f'{len(conn) + 1}, 1, 2, 3, 4', '*Elset, elset=skin',
              f'{len(conn) + 1}']
    for name, rows in sets.items():
        lines.append(f'*Nset, nset={name}')
        ids = [str(n + 1) for n in rows]
        lines += [', '.join(ids[i:i + 16]) for i in range(0, len(ids), 16)]
    path.write_text('\n'.join(lines) + '\n')
    return path


def write_probes(run, n, material='gtn', fscale=1.0, fmax=2.1e-3, imbalance=0.0, upto=None):
    w, last = 0.0, (0.0, 0.0)
    for k in range(1, (upto or n) + 1):
        u = U * k / n
        r = fscale * force(u) / 4
        w += 0.5 * (last[1] + r) * (u - last[0])
        last = (u, r)
        v04.append_probe(run / 'probes.csv', dict(
            probe=k, step=k, time_s=TOTAL * k / n, dt_s=TOTAL / n, u_end_m=u, u_end_target_m=u, u_fixed_m=0.0,
            reaction_loaded_z_N=r, reaction_fixed_z_N=-r * (1 - imbalance), free_residual_max_N=1e-6,
            max_void_fraction=1e-4 + (fmax - 1e-4) * (k / n) ** 2 if material == 'gtn' else None,
            max_peeq=0.02 * (k / n) ** 2, newton_status='converged', newton_iterations=2, external_work_J=w))
    return last


def make_v04_run(tmp, name, n=30, material='gtn', route='rate_tangent', fscale=1.0, fmax=2.1e-3,
                 completed=True, contraction=0.01, imbalance=0.0, edit=None, upto=None, oscillation=0.0,
                 element='hex8'):
    """Synthetic run folder. `oscillation` is the pressure range inside every element over the
    uniform von Mises stress: the pressure alternates between the Gauss points. With 3e8 Pa the
    stresses, their mean and the von Mises stress are exact for oscillation = 0.5."""
    mesh_file = tmp / 'bar.inp'
    if not mesh_file.exists():
        write_bar_inp(mesh_file)
    if element == 'hex20':
        source, mesh_file = mesh_file, tmp / 'bar_hex20.inp'
        if not mesh_file.exists():
            mesh_v04.hex20(source, mesh_file)
    run = tmp / name
    d = run_v04.place(run_v04.apply_variant(deck('V04'), n, material, route, element=element), mesh_file, run)
    if edit is not None:
        edit(d)
    (run / 'results').mkdir(parents=True)
    (run / 'resolved.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    write_probes(run, n, material, fscale, fmax, imbalance, upto)
    (run / 'run_status.json').write_text(json.dumps(dict(completed=completed, error=None if completed else 'stop')))
    m = v04.read_hex_inp(mesh_file)
    x = m.coords * d['mesh']['scale_factor']
    L = float(np.ptp(x[:, 2]))
    ne = len(m.conn)
    for step, t, scale in ((0, TOTAL / n, 1.0 / n), (n - 1, TOTAL, 1.0)):
        if step + 1 > (upto or n):
            continue  # the solver writes no step after the last accepted one
        u = np.stack([-contraction * scale * x[:, 0], -contraction * scale * x[:, 1], U * scale * x[:, 2] / L], 1)
        stress = np.zeros((ne, 8, 6))
        stress[..., 2] = 3.0e8
        stress[..., :3] += 0.5 * oscillation * 3.0e8 *np.where(np.arange(8) % 2, 1.0, -1.0)[:, None]
        fields = {'displacement': u, 'stress': stress, 'peeq': np.full((ne, 8), 0.02 * scale)}
        if material == 'gtn':
            vf = np.full((ne, 8), 1e-4)
            vf[ne // 2, 3] = 1e-4 + (fmax - 1e-4) * scale ** 2
            fields['volfrc'] = vf
            fields['triaxiality'] = np.full((ne, 8), 1.0 / 3.0)
        io.write_npz_step(run / 'results', step, t, TOTAL / n, fields)
    return run


def row(out, quantity):
    return find(out, quantity)[0]


def set_probe(run, column, index, value):
    """Rewrite one cell of probes.csv ('' leaves it empty)."""
    path = run / 'probes.csv'
    lines = path.read_text().splitlines()
    header = lines[0].split(',')
    body = lines[1:]
    cells = body[index].split(',')
    cells[header.index(column)] = value
    body[index] = ','.join(cells)
    path.write_text('\n'.join([lines[0]] + body) + '\n')


def blocked_row(out, quantity):
    r = row(out, quantity)
    assert r['observed'] is None and r['within_limit'] is None and r['note'].startswith('blocked'), r
    return r


# Mesh tools ------------------------------------------------------------------------------------

def test_read_hex_inp_skips_other_element_blocks(tmp_path):
    m = v04.read_hex_inp(write_bar_inp(tmp_path / 'bar.inp'))
    assert m.conn.shape == (3 * 3 * 8, 8)
    assert set(m.nsets) == set(v04.REGIONS) and m.elsets == {}


def test_mesh_summary_and_throat(tmp_path):
    s = v04.mesh_summary(v04.read_hex_inp(write_bar_inp(tmp_path / 'bar.inp')))
    assert s['missing'] == [] and max(s['plane_offset'].values()) < 1e-12
    assert abs(s['throat']['diameter'] - 2 * R_THROAT) < 1e-12 and abs(s['throat']['z'] - LENGTH / 2) < 1e-12
    assert s['throat']['ring_nodes'] == 7 and s['throat']['spread'] < 1e-12


def test_neck_contraction(tmp_path):
    m = v04.read_hex_inp(write_bar_inp(tmp_path / 'bar.inp'))
    u = np.zeros_like(m.coords)
    u[:, :2] = -0.03 * m.coords[:, :2]
    n = v04.neck(m, u)
    assert abs(100 * (n['d0_m'] - n['d_m']) / n['d0_m'] - 3.0) < 1e-9


def test_mesh_check_quarter_and_plane_sets(tmp_path):
    assert mesh_v04.check(write_bar_inp(tmp_path / 'bar.inp'))[1] == []
    s, problems = mesh_v04.check(write_bar_inp(tmp_path / 'drop.inp', drop='sym_x'))
    assert s['plane_unlisted']['sym_x'] == 1 and any('plane of sym_x' in p for p in problems)
    problems = mesh_v04.check(write_bar_inp(tmp_path / 'shift.inp', shift=(-0.5, 0.0, 0.0)))[1]
    assert any('quarter' in p for p in problems) and any('sym_x lies' in p for p in problems)


def test_order_problems(tmp_path):
    m = v04.read_hex_inp(write_bar_inp(tmp_path / 'bar.inp'))
    assert run_v04.order_problems(m.coords * 1e-3, m.conn.astype(np.int32), m, 1e-3) == []
    swapped = m.conn[[1, 0] + list(range(2, len(m.conn)))]
    assert any('connectivity' in p for p in run_v04.order_problems(m.coords * 1e-3, swapped, m, 1e-3))
    assert any('ICON' in p for p in run_v04.order_problems(m.coords * 1e-3, None, m, 1e-3))
    assert any('coordinates' in p for p in run_v04.order_problems(m.coords[::-1] * 1e-3, m.conn, m, 1e-3))


def test_prescribed_ramp():
    ramp = dict(type='ramp', start=0.0, end=6e-5, t_start=0.0, t_end=30.0)
    assert v04.prescribed(ramp, 15.0) == 3e-5 and v04.prescribed(ramp, 40.0) == 6e-5
    assert v04.prescribed(2.0, 1.0) == 2.0


def test_probe_round_trip(tmp_path):
    v04.append_probe(tmp_path / 'p.csv', dict(probe=1, time_s=1.0, newton_status='converged'))
    p = v04.read_probes(tmp_path / 'p.csv')
    assert p['time_s'][0] == 1.0 and math.isnan(p['max_void_fraction'][0]) and p['newton_status'] == ['converged']


# Driver variants -------------------------------------------------------------------------------

def test_apply_variant():
    base = deck('V04')
    d = run_v04.apply_variant(base, 120)
    assert d['solver']['time']['n_steps'] == 120 and d['solver']['time']['dt'] == 0.25
    assert d['output']['frequency'] == 119 and d['output']['format'] == 'npz'
    assert d['materials'][0]['GTN']['update_flag'] == 'rate_tangent'
    imp = run_v04.apply_variant(base, 30, route='implicit')
    assert imp['materials'][0]['GTN']['update_flag'] == 'implicit' and 'corrector' not in imp['materials'][0]['GTN']
    j2 = run_v04.apply_variant(base, 60, material='j2', cutback=False)
    assert 'GTN' not in j2['materials'][0] and j2['physics']['damage']['enabled'] is False
    assert 'volfrc' not in j2['output']['fields'] and j2['solver']['time']['cutback'] == {'enabled': False}
    assert base['solver']['time']['n_steps'] == 30


def test_deck_is_demo_route():
    d = deck('V04')
    assert d['materials'][0]['GTN']['update_flag'] == 'rate_tangent'
    assert d['materials'][0]['GTN']['corrector'] == 'newton_sbar'
    assert d['output']['format'] == 'npz'


# Single run ------------------------------------------------------------------------------------

def test_extract_gtn(tmp_path):
    out = v04.extract(make_v04_run(tmp_path, 'cpu-a'), case('V04'))
    assert out['variant'] == 'gtn-rate_tangent-n30'
    assert row(out, 'end_displacement')['error'] < 1e-18
    assert abs(row(out, 'peak_axial_force')['observed'] - force(U)) < 1e-9
    f = row(out, 'max_void_fraction')
    assert abs(f['observed'] - 2.1e-3) < 1e-15 and f['within_limit'] is True and f['threshold'] == 0.1
    assert row(out, 'force_balance')['observed'] < 1e-12
    assert row(out, 'unconverged_load_steps')['observed'] == 0.0
    assert row(out, 'accepted_load_steps')['error'] == 0.0
    nk = row(out, 'neck_diameter')
    assert abs(nk['reference'] - 2 * R_THROAT * 1e-3) < 1e-15 and abs(nk['error'] - 1.0) < 1e-9
    assert abs(row(out, 'throat_triaxiality')['observed'] - 1 / 3) < 1e-12
    assert row(out, 'dirichlet_residual_displacement')['observed'] < 1e-15
    work = row(out, 'external_work')['observed']
    u = np.linspace(0, U, 31)
    assert abs(work - np.sum(0.5 * (force(u[1:]) + force(u[:-1])) * np.diff(u))) < 1e-12
    for q in ('kinetic_internal_ratio', 'solver_curve_difference', 'heldout_force_error', 'heldout_diameter_error'):
        r = row(out, q)
        assert r['observed'] is None and r['note'].startswith('blocked')
    assert len(out['series']['force']) == 30
    assert not [w for w in out['warnings'] if 'volfrc' in w or 'output.directory' in w]


def test_place_sends_output_to_the_run_folder(tmp_path):
    run = tmp_path / 'cpu-x'
    d = run_v04.place(run_v04.apply_variant(deck('V04'), 30), tmp_path / 'bar.inp', run)
    assert d['output']['directory'] == str((run / 'results').resolve())
    assert d['mesh']['file'] == str((tmp_path / 'bar.inp').resolve())


def test_extract_warns_on_output_elsewhere(tmp_path):
    def edit(d):
        d['output']['directory'] = 'results/V04'
    out = v04.extract(make_v04_run(tmp_path, 'cpu-a', edit=edit), case('V04'))
    assert any('output.directory' in w for w in out['warnings'])


def test_extract_void_fraction_at_limit_fails(tmp_path):
    run = make_v04_run(tmp_path, 'cpu-a')
    set_probe(run, 'max_void_fraction', -1, '0.1')
    f = row(v04.extract(run, case('V04')), 'max_void_fraction')
    assert f['observed'] == 0.1 and f['within_limit'] is False


def test_extract_nan_void_fraction_is_blocked(tmp_path):
    run = make_v04_run(tmp_path, 'cpu-a')
    set_probe(run, 'max_void_fraction', 4, '')
    out = v04.extract(run, case('V04'))
    assert 'max_void_fraction' in blocked_row(out, 'max_void_fraction')['note']
    blocked_row(out, 'void_growth_above_seed')
    run = make_v04_run(tmp_path, 'cpu-b')
    set_probe(run, 'max_void_fraction', 4, 'nan')
    blocked_row(v04.extract(run, case('V04')), 'max_void_fraction')


def test_extract_nan_reactions_are_blocked(tmp_path):
    run = make_v04_run(tmp_path, 'cpu-a')
    set_probe(run, 'reaction_loaded_z_N', 7, 'nan')
    out = v04.extract(run, case('V04'))
    for q in ('force_balance', 'free_residual', 'peak_axial_force', 'final_axial_force'):
        assert 'reaction_loaded_z_N' in blocked_row(out, q)['note']
    run = make_v04_run(tmp_path, 'cpu-b')
    set_probe(run, 'reaction_fixed_z_N', 7, '')
    set_probe(run, 'u_fixed_m', 3, 'nan')
    out = v04.extract(run, case('V04'))
    blocked_row(out, 'force_balance')
    blocked_row(out, 'fixed_end_displacement')
    assert row(out, 'free_residual')['observed'] is not None


def test_extract_nan_fields_are_blocked(tmp_path):
    run = make_v04_run(tmp_path, 'cpu-a')
    p = run / 'results' / f'step_{29:08d}' / 'volfrc.npy'
    vf = np.load(p)
    vf[0, 0] = np.nan
    np.save(p, vf)
    out = v04.extract(run, case('V04'))
    blocked_row(out, 'throat_triaxiality')
    assert any('volfrc holds NaN' in w for w in out['warnings'])


def test_extract_void_fraction_above_limit(tmp_path):
    out = v04.extract(make_v04_run(tmp_path, 'cpu-a', fmax=0.2), case('V04'))
    assert row(out, 'max_void_fraction')['within_limit'] is False


def test_extract_force_imbalance(tmp_path):
    out = v04.extract(make_v04_run(tmp_path, 'cpu-a', imbalance=0.01), case('V04'))
    assert abs(row(out, 'force_balance')['observed'] - 1.0) < 1e-9


def test_extract_incomplete_run(tmp_path):
    out = v04.extract(make_v04_run(tmp_path, 'cpu-a', completed=False, upto=12), case('V04'))
    f = row(out, 'max_void_fraction')
    assert f['observed'] is not None and f['error'] is None and f['within_limit'] is None
    assert abs(row(out, 'end_displacement')['observed'] - 12 * U / 30) < 1e-18
    assert any('did not complete' in w for w in out['warnings'])
    blocked_row(out, 'neck_diameter')


def test_extract_incomplete_run_ignores_final_fields(tmp_path):
    out = v04.extract(make_v04_run(tmp_path, 'cpu-a', completed=False), case('V04'))
    for q in ('neck_diameter', 'throat_triaxiality'):
        assert 'not used' in blocked_row(out, q)['note']
    assert row(out, 'max_void_fraction')['within_limit'] is None


def test_extract_j2(tmp_path):
    out = v04.extract(make_v04_run(tmp_path, 'cpu-a', material='j2', n=60), case('V04'))
    assert out['variant'] == 'j2-n60'
    assert row(out, 'max_void_fraction')['note'].startswith('blocked')
    assert abs(row(out, 'throat_triaxiality')['observed'] - 1 / 3) < 1e-12


def test_extract_refuses_other_end_displacement(tmp_path):
    def edit(d):
        v04.drive(d)['value']['end'] = 7e-5
    with pytest.raises(ValueError, match='ramp end'):
        v04.extract(make_v04_run(tmp_path, 'cpu-a', edit=edit), case('V04'))


# Pressure screen -------------------------------------------------------------------------------

LOCAL_ROWS = ('max_void_fraction', 'void_growth_above_seed', 'throat_triaxiality')


def uniaxial(ne, ngp, szz=100.0):
    s = np.zeros((ne, ngp, 6))
    s[..., 2] = szz
    return s


def final_field(run, name, n=30):
    return run / 'results' / f'step_{n - 1:08d}' / f'{name}.npy'


def test_pressure_oscillation_uniform_stress():
    o = v04.pressure_oscillation(uniaxial(4, 8), np.full((4, 8), 0.01))
    assert o['max'] == o['median'] == o['p95'] == 0.0
    assert o['n_plastic'] == o['n_elements'] == 4 and o['negative_triax_fraction'] == 0.0


def test_pressure_oscillation_known_range():
    s = uniaxial(3, 8)
    s[0, :4, :3] += 30.0        # pressure range 80 at von Mises stress 100
    s[0, 4:, :3] -= 50.0
    s[1] *= -1.0                # uniform compression: no range, negative triaxiality
    s[2, 0, :3] += 1000.0       # elastic element, not counted
    peeq = np.full((3, 8), 0.01)
    peeq[2] = 1e-5
    o = v04.pressure_oscillation(s, peeq)
    assert abs(o['max'] - 0.8) < 1e-12 and abs(o['median'] - 0.4) < 1e-12 and abs(o['p95'] - 0.76) < 1e-12
    assert o['n_plastic'] == 2 and o['n_elements'] == 3 and o['negative_triax_fraction'] == 0.5


def test_pressure_oscillation_shear_and_unequal_normals():
    s = np.zeros((1, 8, 6))
    s[0, :4] = [100.0, 40.0, -20.0, 30.0, 20.0, 10.0]       # mean 40
    s[0, 4:] = [10.0, 130.0, 70.0, 30.0, 20.0, 10.0]        # same deviator permuted, mean 70
    # von Mises^2 = 1.5 (60^2 + 60^2 + 2 (30^2 + 20^2 + 10^2)) = 15000; each normal ranges over 90
    o = v04.pressure_oscillation(s, np.full((1, 8), 0.01))
    assert abs(o['p95'] - 30.0 / math.sqrt(15000.0)) < 1e-12


def test_pressure_oscillation_uses_element_means():
    s = uniaxial(2, 8)
    s[0, 4:, 2] = 300.0         # von Mises 100 and 300, mean 200; pressure range 200/3
    s[1, 0, :3] += 1000.0
    peeq = np.zeros((2, 8))
    peeq[0, 7] = 1.6e-3         # mean 2e-4: plastic although seven points are elastic
    peeq[1, 0] = 4.0e-4         # mean 5e-5: elastic although one point is above the limit
    o = v04.pressure_oscillation(s, peeq)
    assert o['n_plastic'] == 1 and abs(o['p95'] - 1.0 / 3.0) < 1e-12


def test_pressure_oscillation_skips_zero_von_mises():
    s = uniaxial(2, 8)
    s[1] = 0.0
    s[1, :4, :3] = 50.0         # hydrostatic element with a pressure range
    peeq = np.full((2, 8), 0.01)
    o = v04.pressure_oscillation(s, peeq)
    assert o['n_plastic'] == 1 and o['max'] == o['p95'] == 0.0
    o = v04.pressure_oscillation(s[1:], peeq[1:])
    assert o['n_plastic'] == 0 and o['p95'] is None and 'von Mises' in o['reason']


def test_pressure_oscillation_no_plastic_element():
    o = v04.pressure_oscillation(uniaxial(2, 8), np.zeros((2, 8)))
    assert o['max'] is None and o['median'] is None and o['p95'] is None and o['n_plastic'] == 0


def test_pressure_oscillation_non_finite_input():
    s, peeq = uniaxial(2, 8), np.full((2, 8), 0.01)
    s[0, 0, 0] = np.nan
    o = v04.pressure_oscillation(s, peeq)
    assert o['p95'] is None and o['max'] is None and o['median'] is None and 'stress' in o['reason']
    peeq[1, 2] = np.inf
    assert 'peeq' in v04.pressure_oscillation(uniaxial(2, 8), peeq)['reason']


def test_extract_smooth_stress_keeps_local_rows(tmp_path):
    out = v04.extract(make_v04_run(tmp_path, 'cpu-a', oscillation=0.4), case('V04'))
    p = row(out, 'pressure_oscillation_p95')
    assert abs(p['observed'] - 0.4) < 1e-9 and p['within_limit'] is True
    assert p['threshold'] == v04.PRESSURE_OSCILLATION_P95_MAX and '72 plastic of 72' in p['note']
    for q in LOCAL_ROWS:
        assert row(out, q)['observed'] is not None


def test_extract_pressure_oscillation_blocks_local_rows(tmp_path):
    smooth = v04.extract(make_v04_run(tmp_path, 'cpu-a'), case('V04'))
    out = v04.extract(make_v04_run(tmp_path, 'cpu-b', oscillation=2.0), case('V04'))
    p = row(out, 'pressure_oscillation_p95')
    assert abs(p['observed'] - 2.0) < 1e-9 and p['within_limit'] is False
    for q, value in zip(LOCAL_ROWS, ('0.0021', '0.002', '0.333333')):
        r = blocked_row(out, q)
        assert 'DEV-013' in r['note'] and 'p95 = 2 exceeds 0.5' in r['note']
        assert r['note'].endswith(f'unscreened value {value}')
    assert row(out, 'max_void_fraction')['threshold'] == 0.1
    for q in ('peak_axial_force', 'force_balance', 'neck_diameter'):
        assert row(out, q)['observed'] == row(smooth, q)['observed']
    assert [r['quantity'] for r in out['metrics']] == [r['quantity'] for r in smooth['metrics']]


def test_extract_pressure_oscillation_limit(tmp_path):
    out = v04.extract(make_v04_run(tmp_path, 'cpu-a', oscillation=0.5), case('V04'))
    p = row(out, 'pressure_oscillation_p95')
    assert p['observed'] == 0.5 and p['within_limit'] is True
    for q in LOCAL_ROWS:
        assert row(out, q)['observed'] is not None
    out = v04.extract(make_v04_run(tmp_path, 'cpu-b', oscillation=0.51), case('V04'))
    p = row(out, 'pressure_oscillation_p95')
    assert abs(p['observed'] - 0.51) < 1e-9 and p['within_limit'] is False
    for q in LOCAL_ROWS:
        assert 'p95 = 0.51 exceeds 0.5' in blocked_row(out, q)['note']


def assert_not_evaluated(out, reason):
    """The screen row and the three local rows are blocked because the screen was not evaluated."""
    for q in ('pressure_oscillation_p95',) + LOCAL_ROWS:
        note = blocked_row(out, q)['note']
        assert 'could not be evaluated' in note and reason in note
    assert 'unscreened value 0.0021' in row(out, 'max_void_fraction')['note']


@pytest.mark.parametrize('name', ['stress', 'peeq'])
def test_extract_missing_or_nan_field_blocks_local_rows(tmp_path, name):
    run = make_v04_run(tmp_path, 'cpu-a')
    final_field(run, name).unlink()
    assert_not_evaluated(v04.extract(run, case('V04')), f'{name} not written')
    run = make_v04_run(tmp_path, 'cpu-b')
    a = np.load(final_field(run, name))
    a.flat[0] = np.nan
    np.save(final_field(run, name), a)
    assert_not_evaluated(v04.extract(run, case('V04')), f'{name} with NaN or infinite values')


def test_extract_elastic_final_step_blocks_local_rows(tmp_path):
    run = make_v04_run(tmp_path, 'cpu-a')
    np.save(final_field(run, 'peeq'), np.zeros_like(np.load(final_field(run, 'peeq'))))
    assert_not_evaluated(v04.extract(run, case('V04')), 'no element with mean peeq above')


def test_extract_missing_results_folder_blocks_local_rows(tmp_path):
    run = make_v04_run(tmp_path, 'cpu-a')
    shutil.rmtree(run / 'results')
    out = v04.extract(run, case('V04'))
    assert_not_evaluated(out, 'no field output')
    assert 'no field output' in blocked_row(out, 'neck_diameter')['note']


def test_extract_missing_final_step_blocks_local_rows(tmp_path):
    run = make_v04_run(tmp_path, 'cpu-a')
    shutil.rmtree(final_field(run, 'stress').parent)
    out = v04.extract(run, case('V04'))
    for q in ('pressure_oscillation_p95',) + LOCAL_ROWS:
        assert 'could not be evaluated' in blocked_row(out, q)['note']


def test_extract_incomplete_run_is_not_screened(tmp_path):
    out = v04.extract(make_v04_run(tmp_path, 'cpu-a', completed=False, oscillation=2.0), case('V04'))
    for q in ('pressure_oscillation_p95', 'throat_triaxiality'):
        assert 'did not complete' in blocked_row(out, q)['note']
    for q, value in (('max_void_fraction', 2.1e-3), ('void_growth_above_seed', 2.0e-3)):
        r = row(out, q)
        assert abs(r['observed'] - value) < 1e-12 and r['error'] is None and r['within_limit'] is None
        assert 'not judged: run did not complete' in r['note'] and 'not screened' in r['note']


def test_extract_incomplete_run_without_fields_gives_both_reasons(tmp_path):
    run = make_v04_run(tmp_path, 'cpu-a', completed=False)
    shutil.rmtree(run / 'results')
    out = v04.extract(run, case('V04'))
    for q in ('pressure_oscillation_p95', 'neck_diameter', 'throat_triaxiality'):
        note = blocked_row(out, q)['note']
        assert 'no field output' in note and 'did not complete' in note
    for q in ('max_void_fraction', 'void_growth_above_seed'):
        assert row(out, q)['observed'] is not None and row(out, q)['error'] is None


def test_extract_j2_pressure_oscillation(tmp_path):
    out = v04.extract(make_v04_run(tmp_path, 'cpu-a', material='j2', oscillation=2.0), case('V04'))
    assert row(out, 'pressure_oscillation_p95')['within_limit'] is False
    assert 'DEV-013' in blocked_row(out, 'throat_triaxiality')['note']
    assert blocked_row(out, 'max_void_fraction')['note'] == 'blocked: J2 branch has no void fraction'


def test_compare_screens_void_fraction_per_run(tmp_path):
    a = make_v04_run(tmp_path, 'cpu-a', n=60, oscillation=2.0)
    b = make_v04_run(tmp_path, 'cpu-b', n=120, fmax=1.1e-3)
    out = v04.compare(a, b, case('V04'))
    note = blocked_row(out, 'max_void_fraction_difference')['note']
    assert 'cpu-a: local fields not usable' in note and 'DEV-013' in note and 'cpu-b' not in note
    assert note.endswith('unscreened value 0.001')
    assert row(out, 'solver_curve_difference')['within_limit'] is True
    final_field(b, 'stress', 120).unlink()
    out = v04.compare(a, b, case('V04'))
    note = blocked_row(out, 'max_void_fraction_difference')['note']
    assert 'cpu-a: local' in note and 'cpu-b: local' in note and 'could not be evaluated' in note
    assert row(out, 'solver_curve_difference')['within_limit'] is True


def test_compare_screens_the_reference_run(tmp_path):
    a = make_v04_run(tmp_path, 'cpu-a', n=60)
    b = make_v04_run(tmp_path, 'cpu-b', n=120, oscillation=2.0)
    out = v04.compare(a, b, case('V04'))
    note = blocked_row(out, 'max_void_fraction_difference')['note']
    assert 'cpu-b: local fields not usable' in note and 'DEV-013' in note and 'cpu-a' not in note
    assert row(out, 'solver_curve_difference')['within_limit'] is True


def test_compare_smooth_runs_report_void_fraction_difference(tmp_path):
    a = make_v04_run(tmp_path, 'cpu-a', n=60)
    b = make_v04_run(tmp_path, 'cpu-b', n=120, fmax=1.1e-3)
    r = row(v04.compare(a, b, case('V04')), 'max_void_fraction_difference')
    assert abs(r['observed'] - 1e-3) < 1e-12


def test_compare_drops_a_trailing_axis_of_length_one(tmp_path):
    a = make_v04_run(tmp_path, 'cpu-a', n=60)
    b = make_v04_run(tmp_path, 'cpu-b', n=120)
    for name in ('stress', 'peeq'):
        p = final_field(a, name, 60)
        np.save(p, np.load(p)[..., None])
    assert row(v04.compare(a, b, case('V04')), 'max_void_fraction_difference')['observed'] is not None


def test_compare_cli_records_the_screened_files(tmp_path):
    a = make_v04_run(tmp_path, 'cpu-a', n=60)
    b = make_v04_run(tmp_path, 'cpu-b', n=120)
    compare_v04.main([str(a), str(b), '--out', str(tmp_path / 'cmp')])
    recorded = json.loads((tmp_path / 'cmp' / 'comparison.json').read_text())['inputs_sha256']
    files = [run / name for run in (a, b) for name in ('resolved.yaml', 'probes.csv', 'run_status.json')]
    files += [final_field(run, name, n) for run, n in ((a, 60), (b, 120)) for name in ('stress', 'peeq')]
    assert recorded == {str(p): report.sha256_file(p) for p in files}


# Two runs --------------------------------------------------------------------------------------

def test_compare_increments_within(tmp_path):
    a = make_v04_run(tmp_path, 'cpu-a', n=60)
    b = make_v04_run(tmp_path, 'cpu-b', n=120)
    out = v04.compare(a, b, case('V04'))
    r = row(out, 'solver_curve_difference')
    assert r['observed'] < 0.5 and r['within_limit'] is True and r['threshold'] == 2
    assert out['warnings'] == []


def test_compare_detects_force_offset(tmp_path):
    a = make_v04_run(tmp_path, 'cpu-a', n=60, fscale=1.05)
    b = make_v04_run(tmp_path, 'cpu-b', n=120)
    r = row(v04.compare(a, b, case('V04')), 'solver_curve_difference')
    assert abs(r['observed'] - 5.0) < 0.05 and r['within_limit'] is False


def test_compare_blocked_when_incomplete(tmp_path):
    a = make_v04_run(tmp_path, 'cpu-a', n=60, completed=False, upto=20)
    b = make_v04_run(tmp_path, 'cpu-b', n=120)
    r = row(v04.compare(a, b, case('V04')), 'solver_curve_difference')
    assert r['observed'] is None and 'cpu-a' in r['note']


def test_compare_warns_on_branch_difference(tmp_path):
    a = make_v04_run(tmp_path, 'cpu-a', material='j2')
    b = make_v04_run(tmp_path, 'cpu-b')
    out = v04.compare(a, b, case('V04'))
    assert any('materials' in w and 'physics' in w for w in out['warnings'])


def test_compare_refuses_the_same_run(tmp_path):
    a = make_v04_run(tmp_path, 'cpu-a')
    with pytest.raises(ValueError, match='twice'):
        v04.compare(a, tmp_path / '.' / 'cpu-a', case('V04'))


def test_compare_blocked_on_unconverged_step(tmp_path):
    a = make_v04_run(tmp_path, 'cpu-a', n=60)
    b = make_v04_run(tmp_path, 'cpu-b', n=120)
    set_probe(b, 'newton_status', 50, 'stagnated')
    assert 'cpu-b: 1 accepted' in blocked_row(v04.compare(a, b, case('V04')), 'solver_curve_difference')['note']


def test_compare_blocked_on_short_extension_or_nan_force(tmp_path):
    a = make_v04_run(tmp_path, 'cpu-a', n=60)
    b = make_v04_run(tmp_path, 'cpu-b', n=120)
    set_probe(a, 'u_end_m', -1, repr(0.99 * U))
    assert 'end displacement' in blocked_row(v04.compare(a, b, case('V04')), 'solver_curve_difference')['note']
    c = make_v04_run(tmp_path, 'cpu-c', n=60)
    set_probe(c, 'reaction_loaded_z_N', 59, 'nan')
    assert 'NaN' in blocked_row(v04.compare(c, b, case('V04')), 'solver_curve_difference')['note']


def test_compare_zero_and_negative_force(tmp_path):
    a = make_v04_run(tmp_path, 'cpu-a', n=60)
    z = make_v04_run(tmp_path, 'cpu-z', n=120, fscale=0.0)
    assert 'zero' in blocked_row(v04.compare(a, z, case('V04')), 'solver_curve_difference')['note']
    na = make_v04_run(tmp_path, 'cpu-na', n=60, fscale=-1.0)
    nb = make_v04_run(tmp_path, 'cpu-nb', n=120, fscale=-1.0)
    out = v04.compare(na, nb, case('V04'))
    assert row(out, 'solver_curve_difference')['within_limit'] is True
    assert row(out, 'peak_force_difference')['observed'] < 1e-9


def test_compare_nan_void_fraction_is_blocked(tmp_path):
    a = make_v04_run(tmp_path, 'cpu-a', n=60)
    b = make_v04_run(tmp_path, 'cpu-b', n=120)
    set_probe(a, 'max_void_fraction', 10, '')
    blocked_row(v04.compare(a, b, case('V04')), 'max_void_fraction_difference')


def test_curve_difference_needs_increasing_extension():
    with pytest.raises(ValueError, match='strictly increasing'):
        v04.curve_difference([1e-6, 1e-6], [1.0, 2.0], [1e-6], [1.0])


# 20-node bricks --------------------------------------------------------------------------------

# Corner positions (from 1) joined by the mid-edge nodes 9 to 20 of a C3D20.
C3D20_EDGES = ((1, 2), (2, 3), (3, 4), (4, 1), (5, 6), (6, 7), (7, 8), (8, 5), (1, 5), (2, 6), (3, 7), (4, 8))
# Regular bar of bar_nodes(3, 8): 144 corner nodes, 108 + 108 + 128 edges.
BAR_CORNERS, BAR_EDGES = 144, 344


def write_block_inp(path, nx, ny, nz, sets=None):
    """Block of unit C3D8 elements with node labels 10, 20, ... and element labels 5, 6, ...
    `sets` maps a name to a function of the coordinates (N, 3) giving a mask."""
    xyz = np.array([[i, j, k] for k in range(nz + 1) for j in range(ny + 1) for i in range(nx + 1)], dtype=float)

    def label(i, j, k):
        return 10 * (1 + i + (nx + 1) * (j + (ny + 1) * k))

    lines = ['*Node'] + [f'{10 * (n + 1)}, {x}, {y}, {z}' for n, (x, y, z) in enumerate(xyz)]
    lines.append('*Element, type=C3D8')
    conn = [[label(i + p, j + q, k + h) for h in (0, 1) for p, q in ((0, 0), (1, 0), (1, 1), (0, 1))]
            for k in range(nz) for j in range(ny) for i in range(nx)]
    lines += [f'{5 + e}, ' + ', '.join(map(str, c)) for e, c in enumerate(conn)]
    for name, mask in (sets or {}).items():
        lines += [f'*Nset, nset={name}', ', '.join(str(10 * (n + 1)) for n in np.where(mask(xyz))[0])]
    path.write_text('\n'.join(lines) + '\n')
    return path


def convert(tmp_path, *shape, sets=None):
    source = write_block_inp(tmp_path / 'block.inp', *shape, sets=sets)
    mesh_v04.hex20(source, tmp_path / 'block20.inp')
    return v04.read_hex_inp(source), v04.read_hex_inp(tmp_path / 'block20.inp')


def added(a, b, name):
    """Coordinates of the nodes that set `name` gained, as a set of tuples."""
    assert np.array_equal(b.nsets[name][:len(a.nsets[name])], a.nsets[name])
    return {tuple(x) for x in b.coords[b.nsets[name][len(a.nsets[name]):]]}


@pytest.mark.parametrize('nx, ny, nz', [(2, 1, 1), (2, 2, 2)])
def test_hex20_conversion_of_a_block(tmp_path, nx, ny, nz):
    a, b = convert(tmp_path, nx, ny, nz)
    n_edges = nx * (ny + 1) * (nz + 1) + (nx + 1) * ny * (nz + 1) + (nx + 1) * (ny + 1) * nz
    n = len(a.coords)
    assert b.nodes_per_element == 20 and a.nodes_per_element == 8
    assert len(b.coords) == n + n_edges
    assert np.array_equal(b.node_ids[:n], a.node_ids) and np.array_equal(b.coords[:n], a.coords)
    assert list(b.node_ids[n:]) == list(range(a.node_ids.max() + 1, a.node_ids.max() + 1 + n_edges))
    assert np.array_equal(b.elem_ids, a.elem_ids) and np.array_equal(b.corners, a.conn)
    for e in b.conn:
        for k, (p, q) in enumerate(C3D20_EDGES):
            assert np.array_equal(b.coords[e[8 + k]], 0.5 * (b.coords[e[p - 1]] + b.coords[e[q - 1]]))
    # Shared edges give one node: no two nodes coincide and every new node is used.
    assert len(np.unique(b.coords, axis=0)) == len(b.coords)
    assert np.array_equal(np.unique(b.conn[:, 8:]), np.arange(n, n + n_edges))


def data_lines(path, keyword):
    """Data lines of the first block whose keyword line starts with `keyword`."""
    lines = path.read_text().splitlines()
    start = next(i for i, s in enumerate(lines) if s.startswith(keyword)) + 1
    end = next((i for i in range(start, len(lines)) if lines[i].startswith('*')), len(lines))
    return lines[start:end]


def integers(line):
    return [int(v) for v in line.split(',') if v.strip()]


def test_hex20_record_lines(tmp_path):
    _, b = convert(tmp_path, 2, 1, 1)
    lines = data_lines(tmp_path / 'block20.inp', '*Element, type=C3D20')
    assert [len(integers(s)) for s in lines] == [16, 5, 16, 5]
    assert [s.endswith(',') for s in lines] == [True, False, True, False]
    for e in range(2):
        assert integers(lines[2 * e]) + integers(lines[2 * e + 1]) == [b.elem_ids[e], *b.node_ids[b.conn[e]]]


def test_hex20_reads_wrapped_source_records(tmp_path):
    source = write_block_inp(tmp_path / 'block.inp', 2, 1, 1, sets={'sym_x': lambda x: x[:, 0] == 0})
    mesh_v04.hex20(source, tmp_path / 'b20.inp')
    text = source.read_text()
    for line in data_lines(source, '*Element'):
        v = line.split(', ')
        text = text.replace(line + '\n', ', '.join(v[:5]) + ',\n' + ', '.join(v[5:]) + '\n')
    wrapped = tmp_path / 'wrapped.inp'
    wrapped.write_text(text)
    assert [len(integers(s)) for s in data_lines(wrapped, '*Element')] == [5, 4, 5, 4]
    mesh_v04.hex20(wrapped, tmp_path / 'w20.inp')
    assert (tmp_path / 'w20.inp').read_text() == (tmp_path / 'b20.inp').read_text()


def test_hex20_node_order_of_a_unit_cube(tmp_path):
    """Node order taken from the text of the converted file, without the mesh reader."""
    out = tmp_path / 'cube20.inp'
    mesh_v04.hex20(write_block_inp(tmp_path / 'cube.inp', 1, 1, 1), out)
    xyz = {}
    for line in data_lines(out, '*Node'):
        label, *x = line.split(',')
        xyz[int(label)] = np.array([float(v) for v in x])
    record = integers(' '.join(data_lines(out, '*Element, type=C3D20')))
    x = np.array([xyz[n] for n in record[1:]])
    assert len(xyz) == len(x) == 20
    assert np.array_equal(x[:8], [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                                  [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
    for k, (p, q) in enumerate(C3D20_EDGES):
        assert np.array_equal(x[8 + k], 0.5 * (x[p - 1] + x[q - 1]))


def test_hex20_extends_node_sets(tmp_path):
    a, b = convert(tmp_path, 2, 1, 1, sets={
        'sym_x': lambda x: x[:, 0] == 0,
        'middle': lambda x: x[:, 0] == 1,
        'line': lambda x: (x[:, 0] == 0) & (x[:, 1] == 0),
        'all': lambda x: x[:, 0] >= 0})
    assert added(a, b, 'sym_x') == {(0, 0.5, 0), (0, 0.5, 1), (0, 0, 0.5), (0, 1, 0.5)}
    assert added(a, b, 'middle') == {(1, 0.5, 0), (1, 0.5, 1), (1, 0, 0.5), (1, 1, 0.5)}
    assert added(a, b, 'line') == set()
    assert len(b.nsets['all']) == len(b.coords)


def test_hex20_does_not_over_extend_sets(tmp_path):
    def face_and_one_above(x):
        return (x[:, 2] == 0) | ((x[:, 0] == 0) & (x[:, 1] == 0))
    a, b = convert(tmp_path, 1, 1, 1, sets={'fixed_end': face_and_one_above, 'other': face_and_one_above})
    bottom = {(0.5, 0, 0), (1, 0.5, 0), (0.5, 1, 0), (0, 0.5, 0)}
    assert added(a, b, 'fixed_end') == bottom and added(a, b, 'other') == bottom


def test_hex20_set_of_two_faces_one_element_apart(tmp_path):
    a, b = convert(tmp_path, 1, 1, 1, sets={'both': lambda x: (x[:, 2] == 0) | (x[:, 2] == 1)})
    assert {(0, 0, 0.5), (1, 0, 0.5), (1, 1, 0.5), (0, 1, 0.5)} < added(a, b, 'both')


def test_hex20_merges_split_blocks_and_generated_sets(tmp_path):
    source = write_block_inp(tmp_path / 'block.inp', 1, 1, 1)
    source.write_text(source.read_text() + '*Nset, nset=fixed_end, generate\n10, 20, 10\n'
                                           '*Nset, nset=fixed_end\n30, 40\n')
    mesh_v04.hex20(source, tmp_path / 'b20.inp')
    text = (tmp_path / 'b20.inp').read_text().lower()
    assert text.count('*nset') == 1 and text.count('*node\n') == 1 and 'generate' not in text
    assert len(v04.read_hex_inp(tmp_path / 'b20.inp').nsets['fixed_end']) == 8


def test_hex20_bar_passes_the_check(tmp_path, capsys):
    source, out = write_bar_inp(tmp_path / 'bar.inp'), tmp_path / 'bar20.inp'
    assert mesh_v04.main(['hex20', '--source', str(source), '--out', str(out)]) == 0
    assert mesh_v04.main(['check', str(out)]) == 0
    capsys.readouterr()
    s8, s20 = mesh_v04.check(source)[0], mesh_v04.check(out)[0]
    assert s20['nodes'] == BAR_CORNERS + BAR_EDGES and s20['nodes_per_element'] == 20
    assert s20['elements'] == s8['elements'] and s20['throat'] == s8['throat']
    text = out.read_text()
    assert '*Element, type=C3D20, elset=bulk' in text and 'C3D8' not in text
    assert '*Element, type=CPS4, elset=skin\n73, 1, 2, 3, 4\n*Elset, elset=skin\n73\n' in text


def test_check_covers_mid_edge_nodes(tmp_path):
    out = tmp_path / 'bar20.inp'
    mesh_v04.hex20(write_bar_inp(tmp_path / 'bar.inp'), out)
    m = v04.read_hex_inp(out)
    m.nsets['sym_x'] = m.nsets['sym_x'][:-1]        # the last entry is a mid-edge node
    assert v04.mesh_summary(m)['plane_unlisted']['sym_x'] == 1


def test_hex20_refuses_bad_sources(tmp_path):
    source, out = write_block_inp(tmp_path / 'block.inp', 1, 1, 1), tmp_path / 'b20.inp'
    with pytest.raises(ValueError, match='differ from the source'):
        mesh_v04.hex20(source, source)
    mesh_v04.hex20(source, out)
    with pytest.raises(ValueError, match='8-node'):
        mesh_v04.hex20(out, tmp_path / 'again.inp')
    source.write_text(source.read_text().replace('5, 10, 20,', '5, 10, 10,'))
    with pytest.raises(ValueError, match='repeated corner'):
        mesh_v04.hex20(source, tmp_path / 'again.inp')


def test_reader_accepts_c3d20_variants_and_refuses_mixed_files(tmp_path):
    source, out = write_block_inp(tmp_path / 'block.inp', 1, 1, 1), tmp_path / 'b20.inp'
    mesh_v04.hex20(source, out)
    text = out.read_text()
    conn = v04.read_hex_inp(out).conn
    out.write_text(text.replace('type=C3D20', 'type=C3D20R'))
    assert np.array_equal(v04.read_hex_inp(out).conn, conn) and conn.shape == (1, 20)
    out.write_text(text + '*Element, type=C3D8\n6, 10, 20, 40, 30, 50, 60, 80, 70\n')
    with pytest.raises(ValueError, match='mixes'):
        v04.read_hex_inp(out)


def test_meshio_reads_the_converted_file(tmp_path):
    meshio = pytest.importorskip('meshio')
    _, b = convert(tmp_path, 2, 1, 1, sets={'sym_x': lambda x: x[:, 0] == 0})
    m = meshio.read(tmp_path / 'block20.inp', file_format='abaqus')
    assert np.array_equal(m.points, b.coords)
    assert np.array_equal(m.cells_dict['hexahedron20'], b.conn)
    assert sorted(m.point_sets['sym_x']) == sorted(b.nsets['sym_x'])


def test_order_problems_hex20(tmp_path):
    _, m = convert(tmp_path, 2, 1, 1)
    x = m.coords * 1e-3
    assert run_v04.order_problems(x, m.conn.astype(np.int32), m, 1e-3) == []
    reversed_mid = list(range(8)) + list(range(19, 7, -1))
    swapped_corners = [1, 0] + list(range(2, 20))
    corner_and_mid = [8] + list(range(1, 8)) + [0] + list(range(9, 20))
    wrong = [m.conn[::-1], m.corners]
    for order in (reversed_mid, swapped_corners, corner_and_mid):
        wrong.append(m.conn.copy())
        wrong[-1][-1] = m.conn[-1, order]       # only the last element differs
    for bad in wrong:
        assert any('connectivity' in p for p in run_v04.order_problems(x, bad, m, 1e-3))


QUARTER_SETS = {'sym_x': lambda x: x[:, 0] == 0, 'sym_y': lambda x: x[:, 1] == 0,
                'fixed_end': lambda x: x[:, 2] == 0, 'loaded_end': lambda x: x[:, 2] == 2}


def quarter_mask(x):
    """Held degrees of freedom of the V04 deck on a block with the sets QUARTER_SETS."""
    return np.stack([x[:, 0] == 0, x[:, 1] == 0, (x[:, 2] == 0) | (x[:, 2] == 2)], axis=1)


def test_constrained_mask_holds_mid_edge_nodes(tmp_path):
    a, b = convert(tmp_path, 1, 1, 2, sets=QUARTER_SETS)
    mask = run_v04.constrained_mask(deck('V04'), b)
    assert np.array_equal(mask, quarter_mask(b.coords))
    assert mask[len(a.coords):].any(axis=0).all()


class FakeField:
    """Array with the copy interface of a solver field."""

    def __init__(self, a):
        self.a = np.array(a, dtype=float)

    def to_numpy(self):
        return self.a.copy()

    def from_numpy(self, a):
        self.a = np.array(a, dtype=float)


def test_probe_reactions_include_mid_edge_nodes(tmp_path):
    a, b = convert(tmp_path, 1, 1, 2, sets=QUARTER_SETS)
    mid = np.arange(len(b.coords)) >= len(a.coords)
    loaded, fixed = b.coords[:, 2] == 2, b.coords[:, 2] == 0
    force_z = np.where(mid, 10.0, 1.0)          # four corner and four mid-edge nodes on each end
    f = np.where(quarter_mask(b.coords), 500.0, 0.25)
    f[loaded, 2], f[fixed, 2] = force_z[loaded], -2 * force_z[fixed]
    u = np.zeros_like(b.coords)
    u[:, 2] = U * b.coords[:, 2] / 2
    u[loaded & mid, 2] += 2e-6

    calls = []
    sim = types.SimpleNamespace(dt=1.0, Displacement=FakeField(u), Force=FakeField(np.full_like(u, 7.0)))
    mech = types.SimpleNamespace(assemble_residual=lambda disp, sim, force: force.from_numpy(f))
    strategy = types.SimpleNamespace(
        _sim=sim, _mech_op=mech, _step_count=30, _dt=1.0, _step_end_time=lambda: TOTAL,
        _last_newton_diagnostics=dict(status='converged', iters=3), _archive_state=lambda: calls.append('archive'))
    probe = run_v04.Probe(types.SimpleNamespace(strategy=strategy), deck('V04'), b, tmp_path / 'probes.csv')
    probe.install()
    strategy._archive_state()
    assert calls == ['archive'] and probe.count == 1
    assert np.all(sim.Force.to_numpy() == 7.0)

    p = v04.read_probes(tmp_path / 'probes.csv')
    assert p['reaction_loaded_z_N'][0] == 44.0 and p['reaction_fixed_z_N'][0] == -88.0
    assert p['free_residual_max_N'][0] == 0.25
    assert abs(p['u_end_m'][0] - (U + 1e-6)) < 1e-18 and p['u_fixed_m'][0] == 0.0
    assert abs(p['external_work_J'][0] - 0.5 * 44.0 * (U + 1e-6)) < 1e-15
    assert p['newton_status'] == ['converged'] and p['newton_iterations'][0] == 3


def test_apply_variant_element():
    base = deck('V04')
    assert run_v04.apply_variant(base, 30)['mesh'] == base['mesh']
    base['mesh']['integration'] = 'full'
    d = run_v04.apply_variant(base, 30, element='hex20')
    assert d['mesh']['element_type'] == 'hex20' and 'integration' not in d['mesh']
    with pytest.raises(ValueError, match='element type'):
        run_v04.apply_variant(base, 30, element='tet10')


@pytest.fixture
def driver_root(tmp_path):
    """Package root for the driver with the V04 deck, the C3D8 bar and its C3D20 version."""
    (tmp_path / 'inputs').mkdir()
    shutil.copy(FEM / 'inputs' / 'V04.yaml', tmp_path / 'inputs' / 'V04.yaml')
    mesh_v04.hex20(write_bar_inp(tmp_path / 'bar.inp'), tmp_path / 'bar20.inp')
    return tmp_path


def test_driver_refuses_a_mesh_of_the_other_element(driver_root):
    for mesh, element, message in (('bar.inp', 'hex20', 'has C3D8'), ('bar20.inp', 'hex8', 'has C3D20')):
        with pytest.raises(SystemExit, match=message):
            run_v04.main(['--root', str(driver_root), '--mesh', str(driver_root / mesh), '--element', element,
                          '--dry-run'])
    assert not (driver_root / 'runs').exists()


def test_driver_dry_run_hex20(driver_root, monkeypatch):
    seen = []
    loader = types.ModuleType('tifem.Sim_managers.config.loader')
    loader.ConfigLoader = types.SimpleNamespace(from_dict=seen.append)
    monkeypatch.setitem(sys.modules, loader.__name__, loader)
    assert run_v04.main(['--root', str(driver_root), '--mesh', str(driver_root / 'bar20.inp'), '--element', 'hex20',
                         '--dry-run']) == 0
    run, = (driver_root / 'runs' / 'V04').iterdir()
    variant = json.loads((run / 'variant.json').read_text())
    assert variant['element'] == 'hex20' and variant['mesh_nodes'] == BAR_CORNERS + BAR_EDGES
    d = yaml.safe_load((run / 'resolved.yaml').read_text())
    assert d['mesh']['element_type'] == 'hex20' and seen == [d]


def test_extract_hex20(tmp_path):
    base = v04.extract(make_v04_run(tmp_path, 'cpu-a'), case('V04'))
    out = v04.extract(make_v04_run(tmp_path, 'cpu-b', element='hex20', oscillation=0.4), case('V04'))
    assert out['variant'] == 'gtn-rate_tangent-n30-hex20'
    assert any('element_type hex20 differs from hex8' in w for w in out['warnings'])
    assert not any('element_type' in w for w in base['warnings'])
    assert [r['quantity'] for r in out['metrics']] == [r['quantity'] for r in base['metrics']]
    nk, nk8 = row(out, 'neck_diameter'), row(base, 'neck_diameter')
    assert (nk['observed'], nk['reference']) == (nk8['observed'], nk8['reference'])
    assert 'corner nodes only' in nk['note'] and 'corner' not in nk8['note']
    assert row(out, 'dirichlet_residual_displacement')['observed'] < 1e-15
    assert row(out, 'throat_triaxiality')['position'] == row(base, 'throat_triaxiality')['position']
    p, p8 = row(out, 'pressure_oscillation_p95'), row(base, 'pressure_oscillation_p95')
    assert p['within_limit'] is True
    assert 'proposed for the fully integrated HEX8' in p['note'] and p['note'].endswith('upper indication')
    assert 'HEX8' not in p8['note'] and 'upper indication' not in p8['note']
    assert row(out, 'max_void_fraction')['within_limit'] is True


def test_screen_step_refuses_an_unknown_element():
    with pytest.raises(ValueError, match='unknown element type'):
        v04.screen_step(io.Step(0, 1.0, 1.0, {}), 'tet10')


@pytest.mark.parametrize('region, axis', [('sym_x', 0), ('sym_y', 1), ('fixed_end', 2), ('loaded_end', 2)])
def test_extract_hex20_displacement_residual_covers_mid_edge_nodes(tmp_path, region, axis):
    run = make_v04_run(tmp_path, 'cpu-a', element='hex20')
    node = v04.read_hex_inp(tmp_path / 'bar_hex20.inp').nsets[region][-1]
    assert node >= BAR_CORNERS
    u = np.load(final_field(run, 'displacement'))
    u[node, axis] += 1e-7
    np.save(final_field(run, 'displacement'), u)
    r = row(v04.extract(run, case('V04')), 'dirichlet_residual_displacement')
    assert abs(r['observed'] - 1e-7) < 1e-15


def test_extract_hex20_pressure_oscillation_blocks_local_rows(tmp_path):
    out = v04.extract(make_v04_run(tmp_path, 'cpu-a', element='hex20', oscillation=2.0), case('V04'))
    assert row(out, 'pressure_oscillation_p95')['within_limit'] is False
    for q in LOCAL_ROWS:
        note = blocked_row(out, q)['note']
        assert 'p95 = 2 exceeds 0.5' in note and 'HEX20' in note and 'HEX8' not in note


def test_extract_refuses_a_mesh_of_the_other_element(tmp_path):
    def edit(d):
        d['mesh']['element_type'] = 'hex20'
    with pytest.raises(ValueError, match='needs C3D20'):
        v04.extract(make_v04_run(tmp_path, 'cpu-a', edit=edit), case('V04'))


def test_compare_reports_the_element_type(tmp_path):
    a = make_v04_run(tmp_path, 'cpu-a', n=60)
    b = make_v04_run(tmp_path, 'cpu-b', n=60, element='hex20')
    c = make_v04_run(tmp_path, 'cpu-c', n=120, element='hex20')
    out = v04.compare(a, b, case('V04'))
    assert row(out, 'solver_curve_difference')['within_limit'] is True
    assert any(w.startswith('decks differ') and 'mesh.element_type' in w for w in out['warnings'])
    out = v04.compare(b, c, case('V04'))
    assert [w.split(':')[0] for w in out['warnings']] == ['cpu-b', 'cpu-c']
    assert row(out, 'max_void_fraction_difference')['observed'] is not None


def test_compare_hex20_pressure_oscillation_blocks_void_fraction(tmp_path):
    a = make_v04_run(tmp_path, 'cpu-a', n=60, element='hex20', oscillation=2.0)
    b = make_v04_run(tmp_path, 'cpu-b', n=120, element='hex20', oscillation=2.0)
    out = v04.compare(a, b, case('V04'))
    note = blocked_row(out, 'max_void_fraction_difference')['note']
    assert 'cpu-a: local fields not usable' in note and 'cpu-b: local fields not usable' in note
    assert 'HEX20' in note and 'HEX8' not in note
    assert row(out, 'solver_curve_difference')['within_limit'] is True
