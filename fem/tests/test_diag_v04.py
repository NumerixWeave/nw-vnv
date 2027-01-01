"""V04 run diagnostics (tools/diag_v04.py) and the driver's solver options, on synthetic run
folders. No solver."""
import csv
import hashlib
import json
import math
import sys
import types

import numpy as np
import pytest
import yaml

from synth import deck
from test_v04 import driver_root, write_bar_inp  # noqa: F401 (fixture)
from vvlib import io, v04
import diag_v04
import run_v04

U, TOTAL, N = 6.0e-5, 30.0, 30
F0 = 1e-4
HOT = (40, 5)            # element row and point of the largest void fraction
ITER_COLUMNS = ('step', 'stagger_iter', 'newton_iter', 'newton_iters_total', 'linear_iters', 'nk_initial_norm',
                'nk_norm', 'linear_initial_norm', 'linear_norm', 'nk_exit_flag', 'linear_exit_flag')


def make_run(tmp, name, steps=(1, 10, 20, 30), growth=1.0, mesh_shift=None, stress=None, peeq=None,
             newton=None, status=None, iterations=None):
    """Run folder on the test bar written at load steps `steps`. The void fraction grows
    linearly with the extension u: F0 + 10 u/U everywhere, and F0 + growth 100 u/U at HOT.
    stress and peeq replace the fields of the last step."""
    mesh_file = tmp / ('bar.inp' if mesh_shift is None else f'bar_{name}.inp')
    if not mesh_file.exists():
        write_bar_inp(mesh_file, shift=mesh_shift or (0.0, 0.0, 0.0))
    run = tmp / name
    d = run_v04.place(run_v04.apply_variant(deck('V04'), N), mesh_file, run)
    (run / 'results').mkdir(parents=True)
    (run / 'resolved.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    (run / 'run_status.json').write_text(json.dumps(status or dict(completed=True, error=None)))
    m = v04.read_hex_inp(mesh_file)
    x = m.coords * 1e-3
    z0, L = float(x[:, 2].min()), float(np.ptp(x[:, 2]))
    ne = len(m.conn)
    for k in range(1, N + 1):
        u = U * k / N
        r = 2000.0 * u / U
        v04.append_probe(run / 'probes.csv', dict(
            probe=k, step=k, time_s=TOTAL * k / N, dt_s=TOTAL / N, u_end_m=u, u_end_target_m=u, u_fixed_m=0.0,
            reaction_loaded_z_N=r, reaction_fixed_z_N=-0.99 * r if k == N else -r, free_residual_max_N=1e-6 * k,
            max_void_fraction=F0 + growth * 100 * u / U, max_peeq=0.02,
            newton_status='converged', newton_iterations=(newton or {}).get(k, 2), external_work_J=0.0))
    for k in steps:
        u = U * k / N
        disp = np.zeros((len(x), 3))
        disp[:, 2] = u * (x[:, 2] - z0) / L
        vf = np.full((ne, 8), F0 + 10 * u / U)
        vf[HOT] = F0 + growth * 100 * u / U
        st = np.zeros((ne, 8, 6))
        st[..., 2] = 3e8
        pq = np.full((ne, 8), 0.02 * k / N)
        if k == steps[-1]:
            st = stress if stress is not None else st
            pq = peeq if peeq is not None else pq
        io.write_npz_step(run / 'results', k - 1, TOTAL * k / N, TOTAL / N,
                          dict(displacement=disp, volfrc=vf, peeq=pq, stress=st))
    if iterations is not None:
        with open(run / 'solver_iterations.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=ITER_COLUMNS)
            w.writeheader()
            for r in iterations:
                w.writerow(r)
    return run


def by_label(out):
    return dict(diag_v04.table(out))


# Element measures ------------------------------------------------------------------------------

def test_pressure_spread_known_values():
    ne = 5
    s = np.zeros((ne, 8, 6))
    s[..., 2] = 300.0                       # uniaxial: von Mises 300, pressure -100
    alt = np.where(np.arange(8) % 2, 1.0, -1.0)
    for e, a in enumerate((0.1, 0.2, 0.3, 0.4, 0.5)):
        s[e, :, :3] += 0.5 * a * 300.0 * alt[:, None] / 1.0   # hydrostatic shift: pressure range a * 300
    pq = np.zeros((ne, 8))
    pq[0, 0] = 5e-4                         # plastic at one point only: mean 6.25e-5
    pq[1:4] = 1e-3
    out = diag_v04.pressure_spread(s, pq)
    assert out['n_plastic'] == 4 and out['n_elements'] == 5
    assert out['median'] == pytest.approx(0.25) and out['max'] == pytest.approx(0.4) and out['max_row'] == 3
    assert out['p95'] == pytest.approx(np.percentile([0.1, 0.2, 0.3, 0.4], 95))
    assert out['negative_triax'] == 0.0
    screen = v04.pressure_oscillation(s, pq)
    assert screen['n_plastic'] == 3 and screen['median'] == pytest.approx(0.3)


def test_negative_triaxiality_share():
    s = np.zeros((4, 8, 6))
    s[..., 2] = 300.0
    s[2:, :, 2] = -300.0                    # two elements in compression
    s[3, :4, 2] = 600.0                     # mean point triaxiality of element 3 is positive
    pq = np.full((4, 8), 1e-3)
    out = diag_v04.pressure_spread(s, pq)
    assert out['negative_triax'] == pytest.approx(0.25)


def test_pressure_spread_no_plastic_element():
    out = diag_v04.pressure_spread(np.ones((2, 8, 6)), np.zeros((2, 8)))
    assert out['n_plastic'] == 0 and out['median'] is None and out['negative_triax'] is None


def test_peeq_contrast_known_values():
    pq = np.full((3, 8), 0.01)
    pq[1, 0] = 0.05                         # range 0.04, mean 0.015
    pq[2] = 0.0
    pq[2, 7] = 2e-4                         # range 2e-4, mean 2.5e-5: relative 8
    out = diag_v04.peeq_contrast(pq)
    assert out['row'] == 1 and out['max'] == pytest.approx(0.04) and out['mean'] == pytest.approx(0.015)
    assert out['relative'] == pytest.approx(0.04 / 0.015)
    assert out['max_relative_row'] == 2 and out['max_relative'] == pytest.approx(8.0)


def test_history_interpolation():
    grid = np.array([1.0, 2.5, 4.0])
    assert diag_v04.history_at([2.0, 4.0], [3.0, 7.0], grid, start=1.0).tolist() == [2.0, 4.0, 7.0]
    assert np.isnan(diag_v04.history_at([2.0, 3.0], [3.0, 7.0], grid, start=None)).tolist() == [True, False, True]
    with pytest.raises(ValueError, match='strictly increasing'):
        diag_v04.history_at([2.0, 2.0], [1.0, 1.0], grid)


# Solver records --------------------------------------------------------------------------------

def it_row(step, it, flag, li=10, r0=1.0, r=0.1, lin0=None, lin=1e-5, lf='0'):
    return dict(step=step, stagger_iter=1, newton_iter=it, newton_iters_total=it, linear_iters=li,
                nk_initial_norm=r0, nk_norm=r, linear_initial_norm=r0 if lin0 is None else lin0,
                linear_norm=lin, nk_exit_flag=flag, linear_exit_flag=lf)


ROWS = ([it_row(1, 1, 'converged', r=1e-3), it_row(1, 2, 'converged', r0=1e-3, r=1e-8)]
        # step 2: a rejected attempt (two capped solves), then the cut-back substeps
        + [it_row(2, 1, 'max_iters', li=300, lin=0.5, lf='1'), it_row(2, 2, 'max_iters', li=300, lin=0.1, lf='1',
                                                                      r0=2.0, lin0=2.0)]
        + [it_row(2, 1, 'converged', r=4e-9), it_row(2, 1, 'converged_at_floor', r=2e-9)]
        + [it_row(k, 1, 'converged', li=20, r=1e-9) for k in range(3, N + 1)])


def test_attempts_and_solver_summary():
    att = diag_v04.attempts([{k: str(v) for k, v in r.items()} for r in ROWS])
    assert [a['accepted'] for a in att[:5]] == [True, False, True, True, True]
    pr = {'time_s': np.arange(1.0, N + 2), 'newton_iterations': np.array([2.0, 5.0] + [1.0] * (N - 1)),
          'newton_status': ['converged'] * (N + 1), 'free_residual_max_N': np.full(N + 1, 1e-6)}
    s = diag_v04.solver_summary(pr, [{k: str(v) for k, v in r.items()} for r in ROWS], N, 300)
    assert s['accepted_steps'] == N + 1 and s['extra_substeps'] == 1
    assert s['newton_total'] == 2 + 5 + N - 1 and s['newton_max'] == 5.0
    assert s['attempts'] == N + 2 and s['rejected_attempts'] == 1 and s['rejected_status'] == {'max_iters': 1}
    assert s['accepted_attempts'] == N + 1 and 'mismatch' not in s
    assert s['krylov_solves'] == len(ROWS) and s['krylov_capped'] == 2 and s['krylov_capped_in_accepted'] == 0
    assert s['capped_relative_residual']['max'] == pytest.approx(0.5)
    assert s['capped_relative_residual']['median'] == pytest.approx(0.275)
    assert s['linear_iters']['max'] == 300.0
    assert s['newton_residual_at_acceptance_N']['max'] == pytest.approx(1e-8)
    assert s['newton_residual_at_acceptance_relative']['max'] == pytest.approx(1e-8)


def test_solver_summary_without_iteration_file():
    pr = {'time_s': np.arange(3.0), 'newton_iterations': np.array([1.0, 2.0, 3.0]),
          'newton_status': ['converged'] * 3, 'free_residual_max_N': np.zeros(3)}
    s = diag_v04.solver_summary(pr, [], 3, 300)
    assert s['iterations_file'] == 'absent' and s['newton_mean'] == 2.0 and 'krylov_capped' not in s


# Runs ------------------------------------------------------------------------------------------

def test_diagnose_two_runs(tmp_path):
    ref = make_run(tmp_path, 'cuda-rate', status=dict(completed=True, numerixweave_commit='abc123',
                                                       engine_commit='4bf420b3'))
    other = make_run(tmp_path, 'cuda-implicit', steps=(1, 15, 30), growth=0.5, iterations=ROWS)
    out = diag_v04.diagnose([ref, other], n_points=4)
    a, b = out['runs']
    assert out['grid_extension_m'] == pytest.approx([U / 4, U / 2, 3 * U / 4, U])
    # Largest final void fraction and where it is
    assert a['max_f']['value'] == pytest.approx(F0 + 100) and b['max_f']['value'] == pytest.approx(F0 + 50)
    hot = out['points']['max_f']
    assert (a['max_f']['element'], a['max_f']['point']) == (hot['element'], hot['point']) == (HOT[0] + 1, HOT[1])
    # Histories at the same points, linear in extension
    assert a['history']['max_f'] == pytest.approx([F0 + 100 * g / U for g in out['grid_extension_m']])
    assert b['history']['max_f'] == pytest.approx([F0 + 50 * g / U for g in out['grid_extension_m']])
    assert b['history']['axis'] == pytest.approx([F0 + 10 * g / U for g in out['grid_extension_m']])
    # Axis and root points lie on the Gauss point layers next to the notch root plane z = 10 mm
    dz = 1.25 * (1 - 1 / math.sqrt(3))
    ax, root = out['points']['axis'], out['points']['root']
    assert out['notch_root']['z_mm'] == pytest.approx(10.0)
    assert ax['notch_plane_distance_mm'] == pytest.approx(dz) and root['notch_plane_distance_mm'] == pytest.approx(dz)
    assert math.hypot(ax["x_mm"], ax["y_mm"]) < 0.5 < 2.0 < math.hypot(root["x_mm"], root["y_mm"]) < 2.7
    # Reaction balance at the last step: R_fixed = -0.99 R_loaded
    assert a['reactions']['sum_N'] == pytest.approx(20.0) and a['reactions']['relative'] == pytest.approx(0.01)
    # Uniaxial final stress: no pressure spread, no compression
    assert a['pressure']['max'] == pytest.approx(0.0, abs=1e-12) and a['pressure']['negative_triax'] == 0.0
    assert a['pressure']['n_plastic'] == a['pressure']['n_elements'] == 72
    assert a['screen']['n_plastic'] == 72 and a['peeq_contrast']['max'] == 0.0
    # Build and solver records
    assert a['build']['numerixweave_commit'] == 'abc123' and a['build']['engine_commit'] == '4bf420b3'
    assert a['build']['update_flag'] == 'rate_tangent' and a['build']['krylov_maxiter'] == 300
    assert b['build']['numerixweave_commit'] is None
    assert a['solver']['iterations_file'] == 'absent' and b['solver']['krylov_capped'] == 2
    assert b['solver']['accepted_steps'] == N and any('converged attempts' in w for w in b['warnings'])
    rows = by_label(out)
    assert rows['update_flag'] == ['rate_tangent', 'rate_tangent'] and rows['solver.krylov_capped'] == [None, 2]


def test_diagnose_refuses_another_mesh(tmp_path):
    ref = make_run(tmp_path, 'a')
    other = make_run(tmp_path, 'b', mesh_shift=(0.0, 0.0, 0.5))
    with pytest.raises(ValueError, match='another mesh.*node coordinates differ'):
        diag_v04.diagnose([ref, other])


def test_diagnose_known_final_fields(tmp_path):
    ne = 72
    s = np.zeros((ne, 8, 6))
    s[..., 2] = 300.0
    alt = np.where(np.arange(8) % 2, 1.0, -1.0)
    s[7, :, :3] += 0.5 * 4.0 * 300.0 * alt[:, None]   # pressure range 4 x the von Mises stress
    s[8:12, :, 2] = -300.0                            # four elements in compression
    pq = np.full((ne, 8), 0.01)
    pq[3, 2] = 0.03
    run = make_run(tmp_path, 'a', stress=s, peeq=pq)
    r, = diag_v04.diagnose([run])['runs']
    p = r['pressure']
    assert p['max'] == pytest.approx(4.0) and p['max_element'] == 8 and p['median'] == pytest.approx(0.0, abs=1e-12)
    assert p['negative_triax'] == pytest.approx(4 / 72)
    assert r['screen']['max'] == pytest.approx(4.0) and r['screen']['negative_triax_fraction'] == pytest.approx(4 / 72)
    c = r['peeq_contrast']
    assert c['element'] == 4 and c['max'] == pytest.approx(0.02) and c['relative'] == pytest.approx(0.02 / 0.0125)


def test_main_writes_csv_and_json(tmp_path, capsys):
    a, b = make_run(tmp_path, 'a'), make_run(tmp_path, 'b', growth=2.0)
    assert diag_v04.main([str(a), str(b), '--points', '3', '--out', str(tmp_path / 'd.csv')]) == 0
    printed = capsys.readouterr().out
    assert 'pressure_spread.median' in printed and 'notch root plane z = 10 mm' in printed
    with open(tmp_path / 'd.csv', newline='') as f:
        table = {r[0]: r[1:] for r in csv.reader(f)}
    assert table['quantity'] == ['a', 'b'] and float(table['max_f.value'][1]) == pytest.approx(F0 + 200)
    hist = [v for k, v in table.items() if k.startswith('f.max_f')]
    assert len(hist) == 3
    # 3 U / 3 rounds above U; the last point is still the final step
    assert float(hist[-1][1]) == pytest.approx(F0 + 200)
    assert diag_v04.main([str(a), str(b), '--out', str(tmp_path / 'd.json')]) == 0
    doc = json.loads((tmp_path / 'd.json').read_text())
    assert [r['run'] for r in doc['runs']] == ['a', 'b'] and len(doc['grid_extension_m']) == 10


# Runs on different meshes ----------------------------------------------------------------------

def g_of(xyz_mm):
    """Spatial shape of the void fraction growth in the cross-mesh runs: linear in the reference
    coordinates (mm), so a mean over Gauss points is g of their mean position."""
    return 1.0 + xyz_mm[..., 0] + 0.5 * xyz_mm[..., 1] + 0.1 * xyz_mm[..., 2]


def make_mesh_run(tmp, name, ns, nz, steps, upto=N):
    """Run folder on the test bar meshed with ns x ns x nz bricks, accepted steps 1..upto and
    written steps `steps`. At extension u, with q = (u/U)^2: volfrc F0 + q g(x) at the Gauss point
    at x (mm), reaction 2000 q, uniaxial stress 3e8 Pa with a Gauss point pressure range of
    0.5 q times the von Mises stress in every element, peeq 0.02 k/N."""
    mesh_file = tmp / f'bar_{ns}x{nz}.inp'
    if not mesh_file.exists():
        write_bar_inp(mesh_file, ns=ns, nz=nz)
    run = tmp / name
    d = run_v04.place(run_v04.apply_variant(deck('V04'), N), mesh_file, run)
    (run / 'results').mkdir(parents=True)
    (run / 'resolved.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    (run / 'run_status.json').write_text(json.dumps(dict(completed=upto == N, error=None)))
    m = v04.read_hex_inp(mesh_file)
    gx = diag_v04.gauss_xyz(m, 'hex8')                 # mm: the file is in mm
    x = m.coords * 1e-3
    z0, L = float(x[:, 2].min()), float(np.ptp(x[:, 2]))
    ne = len(m.conn)
    for k in range(1, upto + 1):
        u = U * k / N
        q = (u / U) ** 2
        v04.append_probe(run / 'probes.csv', dict(
            probe=k, step=k, time_s=TOTAL * k / N, dt_s=TOTAL / N, u_end_m=u, u_end_target_m=u, u_fixed_m=0.0,
            reaction_loaded_z_N=2000.0 * q, reaction_fixed_z_N=-2000.0 * q, free_residual_max_N=1e-6,
            max_void_fraction=F0, max_peeq=0.02, newton_status='converged', newton_iterations=2,
            external_work_J=0.0))
    alt = np.where(np.arange(8) % 2, 1.0, -1.0)
    for k in steps:
        u = U * k / N
        q = (u / U) ** 2
        disp = np.zeros((len(x), 3))
        disp[:, 2] = u * (x[:, 2] - z0) / L
        st = np.zeros((ne, 8, 6))
        st[..., 2] = 3e8
        st[..., :3] += 0.5 * (0.5 * q) * 3e8 * alt[None, :, None]
        io.write_npz_step(run / 'results', k - 1, TOTAL * k / N, TOTAL / N,
                          dict(displacement=disp, volfrc=F0 + q * g_of(gx), peeq=np.full((ne, 8), 0.02 * k / N),
                               stress=st))
    return run, m, gx


def q_at(grid, steps):
    """(u/U)^2 linear in u between the written steps and 0 at u = 0."""
    us = [0.0] + [U * k / N for k in steps]
    return np.interp(grid, us, [(u / U) ** 2 for u in us])


def test_notch_element_size_known_block():
    # Two layers of 1 x 2 x 3 mm bricks along z, plane at z = 3 (shared face) or z = 0.
    coords = np.array([[x, y, z] for z in (0.0, 3.0, 6.0) for y in (0.0, 2.0) for x in (0.0, 1.0)])
    conn = np.array([[0, 1, 3, 2, 4, 5, 7, 6], [4, 5, 7, 6, 8, 9, 11, 10]])
    m = io.Mesh(node_ids=np.arange(1, 13), coords=coords, elem_ids=np.array([1, 2]), conn=conn, nsets={}, elsets={})
    assert diag_v04.notch_element_size(m, 3.0, band=0.5) == (pytest.approx(2.0), 2)
    assert diag_v04.notch_element_size(m, -0.4, band=0.5) == (pytest.approx(2.0), 1)
    assert diag_v04.notch_element_size(m, -0.6, band=0.5) == (None, 0)


def test_bracket():
    ext = [1.0, 2.0, 4.0]
    assert diag_v04.bracket(ext, 3.0) == (1, 2, 0.5)
    assert diag_v04.bracket(ext, 4.0) == (2, 2, 0.0) and diag_v04.bracket(ext, 1.0) == (0, 0, 0.0)
    assert diag_v04.bracket(ext, 0.5) is None and diag_v04.bracket(ext, 4.5) is None


def test_diagnose_cross_mesh(tmp_path):
    steps_a, steps_b = (1, 10, 20, 30), (1, 8, 16, 24)
    a, ma, ga = make_mesh_run(tmp_path, 'coarse', 3, 8, steps_a)
    b, mb, gb = make_mesh_run(tmp_path, 'fine', 6, 16, steps_b, upto=24)
    radius = 0.6
    out = diag_v04.diagnose_cross([a, b], n_points=4, probe_radius_mm=radius)
    ra, rb = out['runs']
    # Matched extensions: the shorter run ends at 0.8 U
    u_hi = 0.8 * U
    assert out['matched_extension_m'] == pytest.approx(u_hi)
    grid = np.array(out['grid_extension_m'])
    assert grid == pytest.approx(u_hi * np.arange(1, 5) / 4)
    # Mesh records
    for r, f, m in ((ra, 'bar_3x8.inp', ma), (rb, 'bar_6x16.inp', mb)):
        assert r['mesh']['file'] == f and r['mesh']['nodes'] == len(m.coords) and r['mesh']['elements'] == len(m.conn)
        assert r['mesh']['sha256'] == hashlib.sha256((tmp_path / f).read_bytes()).hexdigest()
        assert r['mesh']['notch_z_mm'] == pytest.approx(10.0)
        # Element size at the notch, element by element: bricks reaching within 0.5 mm of z = 10 mm
        sizes = []
        for c in m.conn:
            p = m.coords[c]
            if p[:, 2].min() <= 10.5 and p[:, 2].max() >= 9.5:
                sizes.append(np.mean([np.linalg.norm(p[i] - p[j]) for i, j in
                                      ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                                       (0, 4), (1, 5), (2, 6), (3, 7))]))
        assert r['mesh']['notch_elements'] == len(sizes)
        assert r['mesh']['notch_element_size_mm'] == pytest.approx(np.mean(sizes))
    assert rb['mesh']['notch_element_size_mm'] < ra['mesh']['notch_element_size_mm']
    # Probe points: physical points of the reference run (largest final f is the largest g)
    e, g = np.unravel_index(int(np.argmax(g_of(ga))), ga.shape[:2])
    hot = out['points']['max_f']
    assert (hot['element'], hot['point']) == (int(ma.elem_ids[e]), int(g))
    assert (hot['x_mm'], hot['y_mm'], hot['z_mm']) == pytest.approx(tuple(ga[e, g]))
    for name, p in out['points'].items():
        P = np.array([p['x_mm'], p['y_mm'], p['z_mm']])
        # The reference run probes its own Gauss point
        assert ra['probes'][name]['distance_mm'] == pytest.approx(0.0, abs=1e-9)
        assert ra['history'][name]['nearest'] == pytest.approx(F0 + q_at(grid, steps_a) * g_of(P))
        for r, gx, steps, m in ((ra, ga, steps_a, ma), (rb, gb, steps_b, mb)):
            pb = r['probes'][name]
            dist = np.linalg.norm(gx - P, axis=-1)
            k = np.unravel_index(int(np.argmin(dist)), dist.shape)
            assert (pb['element'], pb['point']) == (int(m.elem_ids[k[0]]), int(k[1]))
            assert pb['distance_mm'] == pytest.approx(dist[k])
            assert (pb['x_mm'], pb['y_mm'], pb['z_mm']) == pytest.approx(tuple(gx[k]))
            within = dist <= radius
            assert pb['n_within'] == int(within.sum()) >= 2
            q = q_at(grid, steps)
            assert r['history'][name]['nearest'] == pytest.approx(F0 + q * g_of(gx[k]))
            assert r['history'][name]['radius_mean'] == pytest.approx(F0 + q * g_of(gx[within].mean(axis=0)))
        assert rb['probes'][name]['distance_mm'] > 0
    # The matched grid puts points between written steps: 0.2 U, 0.4 U and 0.6 U are not written
    # extensions of the coarse run, 0.4 U is not one of the fine run
    q_lin = q_at(grid, steps_a)
    assert not q_lin == pytest.approx((grid / U) ** 2)
    # Load at the matched extensions, linear between accepted steps
    us = np.array([0.0] + [U * k / N for k in range(1, N + 1)])
    assert ra['load_N'] == pytest.approx(np.interp(grid, us, 2000 * (us / U) ** 2))
    assert rb['load_N'] == pytest.approx(np.interp(grid, us[:25], 2000 * (us[:25] / U) ** 2))
    # Final step and matched final extension: the coarse run is interpolated between its load steps
    # 20 and 30 (weight 0.4; solver steps 19 and 29 in the step folders), the fine run ends there
    assert ra['final']['pressure']['median'] == pytest.approx(0.5)
    assert ra['matched']['steps'] == [19, 29] and ra['matched']['weight'] == pytest.approx(0.4)
    q_m = 0.6 * (20 / 30) ** 2 + 0.4
    assert ra['matched']['pressure']['median'] == pytest.approx(0.5 * q_m)
    assert ra['matched']['pressure']['max'] == pytest.approx(0.5 * q_m)
    assert ra['matched']['max_f']['value'] == pytest.approx(F0 + q_m * g_of(ga).max())
    assert ra['final']['max_f']['value'] == pytest.approx(F0 + g_of(ga).max())
    assert rb['matched']['steps'] == [23] and rb['matched']['weight'] == 0.0
    assert rb['matched']['pressure']['median'] == pytest.approx(rb['final']['pressure']['median'])
    assert rb['final']['pressure']['median'] == pytest.approx(0.5 * 0.64)
    assert rb['matched']['max_f']['value'] == pytest.approx(F0 + 0.64 * g_of(gb).max())
    for r in (ra, rb):
        assert r['final']['pressure']['negative_triax'] == 0.0 == r['matched']['pressure']['negative_triax']
    rows = dict(diag_v04.table_cross(out))
    assert rows['mesh.file'] == ['bar_3x8.inp', 'bar_6x16.inp'] and rows['matched.steps'] == ['19 29', '23']


def test_cross_mesh_command_line(tmp_path, capsys):
    a, _, _ = make_mesh_run(tmp_path, 'coarse', 3, 8, (1, 10, 20, 30))
    b, _, _ = make_mesh_run(tmp_path, 'fine', 6, 16, (1, 8, 16, 24), upto=24)
    with pytest.raises(SystemExit):
        diag_v04.main([str(a), str(b)])
    assert '--cross-mesh' in capsys.readouterr().err
    assert diag_v04.main([str(a), str(b), '--cross-mesh', '--points', '2', '--out', str(tmp_path / 'm.csv')]) == 0
    printed = capsys.readouterr().out
    assert 'cross-mesh comparison' in printed and 'probe radius 0.25 mm' in printed
    with open(tmp_path / 'm.csv', newline='') as f:
        table = {r[0]: r[1:] for r in csv.reader(f)}
    assert table['quantity'] == ['coarse', 'fine'] and table['mesh.elements'] == ['72', '576']
    assert len([k for k in table if k.startswith('f.max_f') and '.radius_mean @' in k]) == 2
    assert len([k for k in table if k.startswith('R_loaded_z_N @')]) == 2
    assert diag_v04.main([str(a), str(b), '--cross-mesh', '--out', str(tmp_path / 'm.json')]) == 0
    doc = json.loads((tmp_path / 'm.json').read_text())
    assert doc['mode'] == 'cross_mesh' and doc['probe_radius_mm'] == 0.25 and len(doc['grid_extension_m']) == 10


# Driver options --------------------------------------------------------------------------------

def test_apply_variant_solver_options():
    base = deck('V04')
    d = run_v04.apply_variant(base, 30)
    assert d['solver']['mechanical'] == base['solver']['mechanical']
    d = run_v04.apply_variant(base, 30, krylov_maxiter=3000, rtol=1e-8, atol=1e-10)
    m = d['solver']['mechanical']
    assert (m['nk_krylov_maxiter'], m['rtol'], m['atol']) == (3000, 1e-8, 1e-10)
    assert base['solver']['mechanical']['nk_krylov_maxiter'] == 300
    with pytest.raises(ValueError, match='rtol must be positive'):
        run_v04.apply_variant(base, 30, rtol=0.0)
    with pytest.raises(ValueError, match='krylov_maxiter'):
        run_v04.apply_variant(base, 30, krylov_maxiter=0)


def test_driver_dry_run_records_solver_options(driver_root, monkeypatch):  # noqa: F811
    seen = []
    loader = types.ModuleType('tifem.Sim_managers.config.loader')
    loader.ConfigLoader = types.SimpleNamespace(from_dict=seen.append)
    monkeypatch.setitem(sys.modules, loader.__name__, loader)
    assert run_v04.main(['--root', str(driver_root), '--mesh', str(driver_root / 'bar.inp'), '--krylov-maxiter',
                         '2000', '--rtol', '1e-6', '--dry-run']) == 0
    run, = (driver_root / 'runs' / 'V04').iterdir()
    d = yaml.safe_load((run / 'resolved.yaml').read_text())
    assert d['debug']['solver_iteration_csv'] == str(run / 'solver_iterations.csv') and seen == [d]
    assert d['solver']['mechanical']['nk_krylov_maxiter'] == 2000 and d['solver']['mechanical']['rtol'] == 1e-6
    variant = json.loads((run / 'variant.json').read_text())
    assert variant['solver']['nk_krylov_maxiter'] == 2000 and variant['solver']['atol'] == 1e-9
    assert variant['solver_iterations_csv'].endswith('solver_iterations.csv') and 'numerixweave_commit' in variant
