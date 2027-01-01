"""N10 curved-cantilever mesh, end-load distribution, Castigliano reference, driver helpers and the
extractor on synthetic runs. No solver."""
import csv
import json
from collections import Counter

import numpy as np
import pytest
import yaml

import compare_n10
import evaluate
import mesh_n10
import run_n10
from synth import case, deck
from vvlib import fem, io, n10, v02

R, ALPHA, H = n10.RADIUS_MM, n10.ANGLE_RAD, n10.SIDE_MM


# Mesh

@pytest.mark.parametrize('element', ['hex8', 'hex20'])
@pytest.mark.parametrize('n_arc,n_sec', [(4, 1), (8, 2), (6, 3)])
def test_mesh_counts_jacobians_and_sets(element, n_arc, n_sec):
    m = mesh_n10.build(n_arc, n_sec, element)
    assert (len(m.coords), len(m.conn)) == mesh_n10.expected_counts(n_arc, n_sec, element)
    fem.check_jacobians(m.coords, m.conn)
    order = np.lexsort(m.coords.T)
    assert np.linalg.norm(np.diff(m.coords[order], axis=0), axis=1).min() > 1e-6 * H
    a, b, phi = mesh_n10.section_coords(m.coords)
    assert np.all(np.abs(a) <= H / 2 + 1e-12) and np.all(np.abs(b) <= H / 2 + 1e-12)
    assert np.allclose(phi[m.nsets['root']], 0.0, atol=1e-14) and np.allclose(phi[m.nsets['tip']], ALPHA)
    per_face = (n_sec + 1) ** 2 + (2 * n_sec * (n_sec + 1) if element == 'hex20' else 0)
    assert len(m.nsets['root']) == len(m.nsets['tip']) == per_face
    centre = len(m.nsets['tip_centroid'])
    assert centre == (1 if n_sec % 2 == 0 else 0)
    if centre:
        assert np.allclose(m.coords[m.nsets['root_centroid'][0]], 0.0, atol=1e-13)
        assert np.allclose(m.coords[m.nsets['tip_centroid'][0]], n10.tip_reference_position(), rtol=1e-14)


@pytest.mark.parametrize('element', ['hex8', 'hex20'])
def test_mesh_is_conforming(element):
    """Every face is shared by two elements except the outer faces: both ends and four sides."""
    m = mesh_n10.build(4, 2, element)
    faces = Counter(frozenset(row[list(f)]) for row in m.corners for f in fem.FACES)
    assert set(faces.values()) <= {1, 2}
    assert sum(1 for v in faces.values() if v == 1) == 2 * 4 + 4 * 2 * 4


def test_mesh_volume_and_frame():
    """Volume R alpha h^2 (Pappus): second order for the chordal HEX8 arc, near exact for HEX20."""
    v8 = [mesh_n10.summary(mesh_n10.build(n, 1, 'hex8'))['volume_rel_error'] for n in (8, 16)]
    assert v8[0] < v8[1] < 0 and abs(v8[1]) == pytest.approx(abs(v8[0]) / 4, rel=0.01)
    assert abs(mesh_n10.summary(mesh_n10.build(8, 1, 'hex20'))['volume_rel_error']) < 1e-6
    # Centreline nodes lie on the arc about (R, 0, 0) and the root tangent is +y.
    m = mesh_n10.build(8, 2, 'hex20')
    a, b, phi = mesh_n10.section_coords(m.coords)
    line = (np.abs(a) < 1e-12) & (np.abs(b) < 1e-12)
    assert np.allclose(np.hypot(m.coords[line, 0] - R, m.coords[line, 1]), R, rtol=1e-14)
    X = mesh_n10.point(0.0, 0.0, np.array([0.0, 1e-6]))
    t = (X[1] - X[0]) / np.linalg.norm(X[1] - X[0])
    assert np.allclose(t, [0, 1, 0], atol=1e-6)


def test_mesh_round_trip_with_load_sets(tmp_path):
    for element, etype in (('hex8', 'C3D8'), ('hex20', 'C3D20')):
        m = mesh_n10.build(4, 2, element)
        w = mesh_n10.tip_weights(m)
        extra = run_n10.load_sets(m, w)
        path = mesh_n10.write_inp(tmp_path / f'{element}.inp', m, extra_nsets=extra)
        assert io.brick_type(path) == etype
        back = io.read_inp(path, etype)
        assert np.array_equal(back.coords, m.coords) and np.array_equal(back.conn, m.conn)
        for k in mesh_n10.NODE_SETS:
            assert list(back.nsets[k]) == list(m.nsets[k])
        assert all(list(back.nsets[k]) == list(v) for k, v in extra.items())


def test_mesh_rejects_bad_input():
    for args in ((0, 1, 'hex8'), (4, 0, 'hex8'), (4, 1, 'tet4')):
        with pytest.raises(ValueError):
            mesh_n10.build(*args)


# End load

@pytest.mark.parametrize('element', ['hex8', 'hex20'])
@pytest.mark.parametrize('n_sec', [1, 2, 3])
def test_tip_weights_give_the_resultant_through_the_centroid(element, n_sec):
    m = mesh_n10.build(4, n_sec, element)
    w = mesh_n10.tip_weights(m)
    tip = np.zeros(len(w), dtype=bool)
    tip[m.nsets['tip']] = True
    assert np.all(w[~tip] == 0.0) and np.count_nonzero(w) == len(m.nsets['tip'])
    assert w.sum() == pytest.approx(H * H, rel=1e-13)
    c = n10.tip_centroid(m.coords, w)
    assert np.allclose(c, n10.tip_reference_position(), rtol=0, atol=1e-12)
    P = 3000.0
    f = np.zeros_like(m.coords)
    f[:, 2] = P * w / w.sum()
    F, M = n10.resultants(m.coords, f, origin=c)
    assert np.allclose(F, [0, 0, P], rtol=1e-13) and np.allclose(M, 0.0, atol=1e-9 * P * H)
    if element == 'hex20':
        corners = set(np.unique(m.conn[:, :8]))
        assert all(w[r] < 0 for r in m.nsets['tip'] if r in corners)  # serendipity face


def test_scaled_end_load_writes_the_load_factor():
    class Field:
        def __init__(self, a):
            self.a = np.array(a, dtype=float)

        def to_numpy(self):
            return self.a.copy()

        def from_numpy(self, a):
            self.a = np.array(a, dtype=float)

    class Load:
        idx = None
        vals = Field([[0.0, 0.0, 2.0], [0.0, 0.0, -1.0]])

    load = Load()
    upd = run_n10.ScaledEndLoad(load, 1.0)
    assert upd(0.0) == 0.0 and np.all(load.vals.a == 0.0)
    assert upd(0.25) == 0.25 and np.allclose(load.vals.a[:, 2], [0.5, -0.25])
    assert upd(2.0) == 1.0 and np.allclose(load.vals.a[:, 2], [2.0, -1.0])
    assert n10.load_factor(0.5, 2.0) == 0.25


# Castigliano reference

def test_torsion_constant_of_a_square():
    assert n10.torsion_beta() == pytest.approx(0.140577, abs=2e-6)
    assert n10.torsion_beta(1e3) == pytest.approx(1 / 3, rel=1e-3)  # thin strip


def test_castigliano_integrals_and_straight_limit():
    """The closed form against a quadrature of the complementary energy, and the straight-beam
    limit P L^3 / (3 E I) when alpha -> 0 at fixed arc length."""
    P, E, G = 1.0, n10.E_MODULUS, n10.E_MODULUS / 2
    EI, GJ = E * H ** 4 / 12, G * n10.torsion_beta() * H ** 4
    g, wq = np.polynomial.legendre.leggauss(30)
    psi, wq = 0.5 * ALPHA * (g + 1), 0.5 * ALPHA * wq
    M, T = P * R * np.sin(psi), P * R * (1 - np.cos(psi))
    w = np.sum(wq * R * (M * M / EI + T * T / GJ)) / P
    assert n10.castigliano_tip_deflection(P, shear=False) == pytest.approx(w, rel=1e-12)
    L = R * ALPHA
    a = 1e-3
    straight = n10.castigliano_tip_deflection(P, R=L / a, angle=a, shear=False)
    assert straight == pytest.approx(P * L ** 3 / (3 * EI), rel=1e-5)
    # Shear adds about 1e-4 of the deflection here.
    assert 0 < n10.castigliano_tip_deflection(P) / n10.castigliano_tip_deflection(P, shear=False) - 1 < 2e-4
    assert n10.castigliano_tip_deflection(P) == pytest.approx(0.19101, rel=1e-4)


def test_reference_frame_keeps_the_tip_within_the_arc_length():
    """The inferred frame keeps the reference tip within one arc length of the root; the swapped
    in-plane assignment would not."""
    u = np.array(n10.REFERENCE_TIP_MM)
    tip = n10.tip_reference_position()
    d = np.linalg.norm(tip + u)
    swapped = np.linalg.norm(tip[[1, 0, 2]] + u)
    assert d == pytest.approx(72.35, abs=0.01) and d < R * ALPHA < swapped


# Deck and driver helpers

def test_deck_holds_the_root_and_the_benchmark_values():
    d = deck('N10')
    assert d['boundary_conditions']['dirichlet'] == [
        {'field': 'displacement', 'region': 'root', 'components': ['x', 'y', 'z'], 'value': 0.0}]
    el = d['materials'][0]['Elastic']
    assert (el['E'], el['nu']) == (n10.E_MODULUS, n10.POISSON)
    assert d['physics']['mechanics']['formulation'] == 'total_lagrangian'
    assert d['boundary_conditions']['loads'][0]['value'] == [0.0, 0.0, n10.P_MAX]


def test_configure_sets_the_variant():
    m = mesh_n10.build(4, 2, 'hex20')
    w = mesh_n10.tip_weights(m)
    d = run_n10.configure(deck('N10'), '/tmp/m.inp', 'hex20', 'svk', 3000.0, w, m, 40, max_cuts=0)
    loads = d['boundary_conditions']['loads']
    assert len(loads) == np.count_nonzero(w)
    assert sum(ld['value'][2] for ld in loads) == pytest.approx(3000.0, rel=1e-13)
    assert all(ld['value'][:2] == [0.0, 0.0] for ld in loads)
    t = d['solver']['time']
    assert t['n_steps'] == 40 and t['dt'] == pytest.approx(1 / 40) and t['cutback'] == {'enabled': False}
    assert 'integration' not in d['mesh']
    d = run_n10.configure(deck('N10'), '/tmp/m.inp', 'hex8', 'neo_hookean', 3.0, w, m, 2, linear_solver='cg')
    card = d['materials'][0]
    assert card['type'] == 'HyperElastic' and 'Elastic' not in card
    assert card['HyperElastic'] == {'model': 'neo_hookean', 'mu': 5e6, 'kappa': pytest.approx(1e7 / 3)}
    assert n10.material(d) == (pytest.approx(1e7), pytest.approx(0.0, abs=1e-15))
    assert d['mesh']['integration'] == 'full'
    mech = d['solver']['mechanical']
    assert mech['linear_solver'] == 'cg' and mech['preconditioner'] == 'diagonal'


def test_fd_times():
    assert run_n10.fd_times('auto', 20) == [0.05, 0.5, 1.0]
    assert run_n10.fd_times('none', 20) == []
    with pytest.raises(ValueError):
        run_n10.fd_times('21', 20)


# Extractor on synthetic runs

def make_run(tmp, name='cuda-synthetic-N10', n_steps=4, scale=1.0, total=None, p_max=3000.0, linear=False,
             material='svk', n_arc=4, fd_best=None):
    run = tmp / name
    (run / 'results').mkdir(parents=True)
    mesh = mesh_n10.build(n_arc, 2, 'hex20')
    w = mesh_n10.tip_weights(mesh)
    mesh_file = mesh_n10.write_inp(run / 'mesh' / 'n10.inp', mesh, extra_nsets=run_n10.load_sets(mesh, w))
    d = run_n10.configure(deck('N10'), mesh_file, 'hex20', material, p_max, w, mesh, n_steps,
                          linear_solver='deck' if material == 'svk' else 'gmres')
    (run / 'resolved.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    info = dict(n_arc=n_arc, n_sec=2, element='hex20', material=material, p_max_N=p_max, linear_check=linear,
                n_steps=n_steps, total_time=1.0)
    (run / 'run_info.json').write_text(json.dumps(info))
    ref = np.array(n10.REFERENCE_TIP_MM) * scale
    rows = [dict(step=-1, time_s=0.0, converged=True)]
    for s in range(n_steps if total is None else total):
        lam = (s + 1) / n_steps
        P = lam * p_max
        u = ref * lam if not linear else np.array([1e-6, -2e-6, n10.castigliano_tip_deflection(P) * scale])
        rows.append(dict(step=s, time_s=lam, load_factor=lam, pz_N=P, tip_ux_mm=u[0], tip_uy_mm=u[1], tip_uz_mm=u[2],
                         tip_node_uz_mm=u[2] + 1e-4, reaction_z_N=-P, force_balance_rel=1e-14,
                         moment_balance_rel=2e-14, converged=True, iterations=4, newton_residual=1e-9, substeps=1))
    with open(run / 'probes.csv', 'w', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(n10.PROBE_COLUMNS)
        for r in rows:
            wr.writerow([repr(float(r.get(c, 0.0))) if isinstance(r.get(c, 0.0), float) else str(r.get(c, 0.0))
                         for c in n10.PROBE_COLUMNS])
    if fd_best is not None:
        with open(run / 'fd_check.csv', 'w', newline='') as f:
            wr = csv.writer(f)
            wr.writerow(v02.FD_COLUMNS)
            for j, eps in enumerate((1e-4, 1e-6, 1e-8)):
                wr.writerow([1, 0, 0.25, 0.25, eps, eps, fd_best * 10 ** abs(j - 1), 1.0, 1.0, 1.0, 0, '', ''])
    return run


def rows_by(ext):
    return {(r['quantity'], r['variant']): r for r in ext['metrics']}


def test_extract_exact_reference_passes(tmp_path):
    ext = n10.extract(make_run(tmp_path, fd_best=1e-10), case('N10'))
    rows = rows_by(ext)
    for k, ref in zip('xyz', n10.REFERENCE_TIP_MM):
        r = rows[(f'tip_displacement_{k}', 'Pz=3000')]
        assert r['reference'] == ref and r['error'] == pytest.approx(0.0, abs=1e-12) and r['within_limit'] is True
    assert rows[('tip_displacement_vector', 'Pz=3000')]['within_limit'] is True
    assert rows[('reaction_force_balance', '')]['observed'] == pytest.approx(1e-14)
    assert rows[('unconverged_steps', '')]['observed'] == 0
    assert rows[('tangent_min_relative_Kv_error', 'probe 1: step 0, load factor 0.25')]['observed'] == 1e-10
    assert ext['warnings'] == [] and len(ext['series']['tip_history']) == 4


def test_extract_flags_an_error_and_refuses_a_partial_run(tmp_path):
    rows = rows_by(n10.extract(make_run(tmp_path, scale=1.05), case('N10')))
    r = rows[('tip_displacement_z', 'Pz=3000')]
    assert r['error'] == pytest.approx(5.0) and r['within_limit'] is False
    with pytest.raises(ValueError, match='partial'):
        n10.extract(make_run(tmp_path, name='cuda-p', total=2), case('N10'))
    rows = rows_by(n10.extract(make_run(tmp_path, name='cuda-q', total=2), case('N10'), allow_partial=True))
    assert rows[('tip_displacement_x', 'Pz=3000')]['note'].startswith('blocked')


def test_extract_linear_check(tmp_path):
    ext = n10.extract(make_run(tmp_path, p_max=3.0, n_steps=2, linear=True, scale=1.002), case('N10'))
    rows = rows_by(ext)
    r = rows[('linear_tip_deflection', 'Pz=1.5 (first step)')]
    assert r['reference'] == pytest.approx(n10.castigliano_tip_deflection(1.5))
    assert r['error'] == pytest.approx(0.2) and r['within_limit'] is None
    assert not any(q.startswith('tip_displacement') for q, _ in rows)


def test_evaluate_writes_metrics(tmp_path, capsys):
    run = make_run(tmp_path)
    evaluate.main(['N10', str(run)])
    assert (run / 'metrics.csv').exists() and (run / 'series_tip_history.csv').exists()
    manifest = json.loads((run / 'manifest.json').read_text())
    assert manifest['status'] == 'NOT_RUN' and manifest['case_id'] == 'N10'
    assert 'status NOT_RUN' in capsys.readouterr().out


def test_trend_table_and_changes(tmp_path):
    runs = []
    for name, n_arc, mat, s in (('a', 4, 'svk', 1.04), ('b', 8, 'svk', 1.01), ('c', 8, 'neo_hookean', 1.02)):
        run = make_run(tmp_path, name=f'cuda-{name}', n_arc=n_arc, material=mat, scale=s)
        runs.append((name, n10.extract(run, case('N10')), json.loads((run / 'run_info.json').read_text())))
    rows = {r['run']: r for r in compare_n10.add_changes(n10.trend_table(runs))}
    assert rows['b']['change_vector_err_pct'] == pytest.approx(1.0 - 4.0)
    assert rows['a']['change_vector_err_pct'] is None
    gap = 0.01 * np.linalg.norm(n10.REFERENCE_TIP_MM)
    assert rows['b']['material_gap_mm'] == pytest.approx(gap) and rows['c']['material_gap_mm'] == pytest.approx(gap)
    assert rows['a']['material_gap_mm'] is None


def test_configure_refuses_the_direct_solver_for_neo_hookean():
    m = mesh_n10.build(4, 2, 'hex20')
    with pytest.raises(ValueError, match='iterative'):
        run_n10.configure(deck('N10'), '/tmp/m.inp', 'hex20', 'neo_hookean', 3000.0, mesh_n10.tip_weights(m), m, 20)
