"""N06 wrapped cylinder: closed form, stiffness rotation, mesh, loads, deck and the extractor on runs
solved here with a direct sparse solve of the same discrete problem. No TiFEM solver."""
import copy
import importlib.util
import shutil
import subprocess
import sys

import numpy as np
import pytest
import yaml

import evaluate
import mesh_n06
import run_n06
from synth import FEM, case
from vvlib import fem, io, n06
from vvlib import layered_cylinder as lc
from vvlib.conventions import gauss_xi, resolve

PAR = case('N06')['parameters']
RADII, P, DT = PAR['radii_m'], PAR['pressure_Pa'], PAR['delta_T_K'][1]
RNG = np.random.default_rng(6)


# Closed form ----------------------------------------------------------------------------------------

def _hoop_MPa(dT, **assumed):
    return np.array(n06.closed_form_hoop(n06.material(PAR, assumed), RADII, P, dT)) / 1e6


def test_closed_form_reproduces_the_independent_check_with_nu23_zero():
    """Generalized plane strain, zero net axial force, nu_23 = 0: the independent check values."""
    assert np.round(_hoop_MPa(0.0, wrap_nu23=0.0), 1).tolist() == [1565.1, 1429.5, 880.1, 755.6]
    assert np.round(_hoop_MPa(DT, wrap_nu23=0.0), 1).tolist() == [1380.5, 1259.2, 1062.4, 932.5]


def test_closed_form_with_the_assumed_nu23_is_near_the_vendor_targets():
    for k, dT in enumerate(PAR['delta_T_K']):
        diff = np.abs(_hoop_MPa(dT) - np.array(PAR['target_MPa'][k]))
        assert diff.max() < 1.0, diff        # MPa
    assert np.abs(_hoop_MPa(0.0) - np.array(PAR['target_MPa'][0])).max() < 0.2


def test_closed_form_satisfies_its_conditions():
    mat = n06.material(PAR)
    for dT in (0.0, DT):
        s = n06.closed_form(mat, RADII, P, dT)
        a, b, c = RADII
        assert s.stress(a, 0)[0] == pytest.approx(-P, rel=1e-12)
        assert abs(s.stress(c, 1)[0]) < 1e-6 * P
        assert s.stress(b, 0)[0] == pytest.approx(s.stress(b, 1)[0], rel=1e-12)
        assert s.displacement(b, 0) == pytest.approx(s.displacement(b, 1), rel=1e-12)
        assert abs(s.axial_force_per_radian()) < 1e-9 * P * a * a
        # Radial equilibrium d(r sigma_r)/dr = sigma_theta inside each layer, by central differences.
        for k, (r0, r1) in enumerate(((a, b), (b, c))):
            r, hr = 0.5 * (r0 + r1), 1e-6 * (r1 - r0)
            d = ((r + hr) * s.stress(r + hr, k)[0] - (r - hr) * s.stress(r - hr, k)[0]) / (2 * hr)
            assert d == pytest.approx(s.stress(r, k)[1], rel=1e-6)


def test_closed_form_single_isotropic_layer_is_lame():
    E, nu, a, b, p = 210e9, 0.3, 0.01, 0.02, 1e6
    layer = lc.Layer.from_pattern1(lc.isotropic_pattern1(E, nu), [1e-5] * 3)
    s = lc.solve([layer], [a, b], p, 0.0, 'plane_strain')
    A = p * a * a / (b * b - a * a)
    for r in (a, 0.015, b):
        assert s.stress(r)[1] == pytest.approx(A * (1 + b * b / (r * r)), rel=1e-12)
        assert s.stress(r)[2] == pytest.approx(2 * nu * A, rel=1e-10)
    # A free isotropic layer heated uniformly expands without stress.
    s = lc.solve([layer], [a, b], 0.0, 100.0, 'zero_force')
    assert s.eps0 == pytest.approx(1e-3, rel=1e-12)
    assert np.abs(s.stress(0.015)).max() < 1e-3


# Stiffness and thermal strain rotation -------------------------------------------------------------

def test_wrap_stiffness_holds_the_transcribed_constants():
    mat = n06.material(PAR)
    C, alpha = n06.layer_stiffness(mat)
    S = np.linalg.inv(C[1])
    E1, E2 = PAR['wrap_E_Pa']
    assert 1 / S[1, 1] == pytest.approx(E1) and 1 / S[0, 0] == pytest.approx(E2) and 1 / S[2, 2] == pytest.approx(E2)
    assert -S[1, 0] * E1 == pytest.approx(PAR['wrap_nu12'])        # nu_12: hoop stress, radial strain
    assert -S[0, 2] * E2 == pytest.approx(mat['wrap_nu23'])
    assert alpha[1].tolist() == [PAR['wrap_alpha_per_K'][1], PAR['wrap_alpha_per_K'][0], PAR['wrap_alpha_per_K'][1]]
    assert np.allclose(C[0], lc.isotropic_pattern1(PAR['liner_E_Pa'], PAR['liner_nu']))


def test_rotation_at_zero_and_ninety_degrees():
    C = n06.layer_stiffness(n06.material(PAR))[0][1]
    assert np.allclose(lc.rotate_stiffness(C, lc.cylindrical_basis(0.0)), C, rtol=0, atol=1e-6)
    C90 = lc.rotate_stiffness(C, lc.cylindrical_basis(np.pi / 2))
    # At 90 degrees the hoop (fibre) direction is -x and the radial direction is y.
    assert C90[0, 0] == pytest.approx(C[1, 1]) and C90[1, 1] == pytest.approx(C[0, 0])
    assert C90[3, 3] == pytest.approx(C[3, 3]) and C90[4, 4] == pytest.approx(C[5, 5])


def test_rotated_stiffness_maps_rotated_strain_to_rotated_stress():
    C = n06.layer_stiffness(n06.material(PAR))[0][1]
    theta = RNG.uniform(0, np.pi / 2, 20)
    R = lc.cylindrical_basis(theta)
    eps_local = RNG.normal(size=(20, 3, 3))
    eps_local = 0.5 * (eps_local + np.swapaxes(eps_local, 1, 2))
    sig_local = lc.contract(C, eps_local)
    Cg = lc.rotate_stiffness(C, R)
    sig_global = lc.contract(Cg, lc.rotate_tensor2(eps_local, R))
    assert np.allclose(sig_global, lc.rotate_tensor2(sig_local, R), rtol=0, atol=1e-9 * np.abs(sig_local).max())
    assert np.allclose(Cg, np.swapaxes(Cg, 1, 2))
    # Rotation keeps the invariants of the tensor: the Mandel eigenvalues.
    mandel = np.array([1, 1, 1, np.sqrt(2), np.sqrt(2), np.sqrt(2)])
    ev0 = np.linalg.eigvalsh(C * np.outer(mandel, mandel))
    assert np.allclose(np.linalg.eigvalsh(Cg * np.outer(mandel, mandel)), ev0, rtol=1e-12)


def test_gauss_fields_point_the_fibre_along_the_hoop():
    mesh = mesh_n06.build(2, 2, 8, 'hex8')
    layers = n06.element_layers(mesh, RADII[1])
    xi = gauss_xi(resolve(), 'hex8')
    mat = n06.material(PAR)
    x, C, eps = n06.gauss_fields(mesh, layers, xi, mat, DT)
    th = np.arctan2(x[..., 1], x[..., 0])
    et = np.stack([-np.sin(th), np.cos(th), np.zeros_like(th)], axis=-1)
    er = np.stack([np.cos(th), np.sin(th), np.zeros_like(th)], axis=-1)
    hoop_strain = np.einsum('eqi,eqij,eqj->eq', et, eps, et)
    radial_strain = np.einsum('eqi,eqij,eqj->eq', er, eps, er)
    wrap = layers == 1
    assert np.allclose(hoop_strain[wrap], PAR['wrap_alpha_per_K'][0] * DT)
    assert np.allclose(radial_strain[wrap], PAR['wrap_alpha_per_K'][1] * DT)
    assert np.allclose(hoop_strain[~wrap], PAR['liner_alpha_per_K'] * DT)
    # The hoop-hoop stiffness entry in the mesh axes equals the cylindrical one at every point.
    C_cyl = n06.layer_stiffness(mat)[0]
    hh = np.einsum('eqi,eqj,eqijkl,eqk,eql->eq', et, et, lc.to_tensor4(C), et, et)
    assert np.allclose(hh[wrap], C_cyl[1][1, 1], rtol=1e-12)
    assert np.allclose(hh[~wrap], C_cyl[0][1, 1], rtol=1e-12)
    assert np.sum(wrap) == np.sum(~wrap) == 16


# Mesh and loads -------------------------------------------------------------------------------------

@pytest.mark.parametrize('element', ['hex8', 'hex20'])
def test_mesh_sets_and_interface(element):
    m = mesh_n06.build(2, 3, 6, element)
    fem.check_jacobians(m.coords, m.conn)
    r = np.hypot(m.coords[:, 0], m.coords[:, 1])
    for name, radius in (('r_inner', RADII[0]), ('r_bond', RADII[1]), ('r_outer', RADII[2])):
        assert np.allclose(r[m.nsets[name]], radius, rtol=1e-14)
        assert len(m.nsets[name]) == np.sum(np.isclose(r, radius, rtol=1e-12))
    layers = n06.element_layers(m, RADII[1])
    assert np.sum(layers == 0) == 2 * 6 and np.sum(layers == 1) == 3 * 6
    # The bond nodes are shared by liner and wrap elements (coincident nodes, one node each).
    bond = set(m.nsets['r_bond'].tolist())
    in_liner = set(m.conn[layers == 0].ravel().tolist())
    in_wrap = set(m.conn[layers == 1].ravel().tolist())
    assert bond <= in_liner & in_wrap and (in_liner & in_wrap) == bond
    order = np.lexsort(m.coords.T)
    assert np.linalg.norm(np.diff(m.coords[order], axis=0), axis=1).min() > 1e-7
    assert np.allclose(m.coords[m.nsets['plane_y'], 1], 0) and np.allclose(m.coords[m.nsets['plane_x'], 0], 0)
    if element == 'hex20':
        # Mid-edge nodes lie on the circles.
        assert np.allclose(r[m.nsets['r_outer']], RADII[2], rtol=1e-14)


@pytest.mark.parametrize('element', ['hex8', 'hex20'])
def test_pressure_and_thermal_resultants(element):
    prep = run_n06.prepare(PAR, 2, 2, 8, element, True, 1e-3)
    s = prep['summary']
    want = P * RADII[0] * 1e-3
    assert np.allclose(s['pressure_resultant_N'], [want, want, 0.0], rtol=1e-12, atol=1e-9 * want)
    assert np.abs(s['thermal_resultant_N']).max() < 1e-12 * s['thermal_force_max_N'] * len(prep['mesh'].coords)
    if element == 'hex8':
        # Chordal faces: the area is that of the inscribed polygon.
        assert s['bore_area_m2'] == pytest.approx(8 * 2 * RADII[0] * np.sin(np.pi / 32) * 1e-3, rel=1e-12)


def test_thermal_forces_vanish_for_a_free_isotropic_expansion():
    """A homogeneous isotropic body: the thermal forces act on the boundary only and equal the
    traction C : eps* . n of the free expansion."""
    mesh = mesh_n06.build(2, 2, 4, 'hex20')
    xi, w = fem.solver_rule(20, np.asarray(resolve()['gauss_signs_hex20'], float))
    C = np.broadcast_to(lc.isotropic_pattern1(210e9, 0.3), (len(mesh.conn), 8, 6, 6))
    eps = np.broadcast_to(np.eye(3) * 1e-3, (len(mesh.conn), 8, 3, 3))
    F = n06.thermal_forces(mesh, xi, w, C, eps)
    interior = np.setdiff1d(np.arange(len(mesh.coords)),
                            np.concatenate([mesh.nsets[k] for k in ('r_inner', 'r_outer', 'plane_x', 'plane_y',
                                                                    'top', 'bottom')]))
    assert np.abs(F[interior]).max() < 1e-9 * np.abs(F).max()


# Deck -----------------------------------------------------------------------------------------------

def test_deck_holds_the_restraint_and_the_field_card():
    d = io.read_yaml(FEM / 'inputs' / 'N06.yaml')
    held = {(b['region'], c) for b in d['boundary_conditions']['dirichlet'] for c in b['components']}
    assert held == {('plane_x', 'x'), ('plane_y', 'y'), ('bottom', 'z'), ('top', 'z')}
    top = next(b for b in d['boundary_conditions']['dirichlet'] if b['region'] == 'top')
    assert top['value']['table'][:2] == [[0.0, 0.0], [1.0, 0.0]]
    el = d['materials'][0]['Elastic']
    assert el['model'] == 'field' and len(d['materials']) == 1
    assert np.allclose(el['C_voigt'], lc.isotropic_pattern1(PAR['liner_E_Pa'], PAR['liner_nu']))
    assert d['physics']['mechanics']['formulation'] == 'small_strain'
    t = d['solver']['time']
    assert (t['total'], t['n_steps'], t['dt']) == (2.0, 2, 1.0)
    assert d['output']['format'] == 'npz' and d['optimization']['ti_type'] == 'f64'
    assert 'N06' in yaml.safe_dump(case('N06')['solver_inputs'])


@pytest.mark.skipif(importlib.util.find_spec('tifem') is None, reason='TiFEM not installed')
@pytest.mark.parametrize('element,heated', [('hex8', False), ('hex20', True)])
def test_deck_passes_the_solver_schema(tmp_path, element, heated):
    run_n06.write_run(FEM, tmp_path / 'run', 2, 2, 4, element, heated)
    code = ('import sys\n'
            'from tifem.Sim_managers.config.loader import ConfigLoader\n'
            'c = ConfigLoader.load(sys.argv[1])\n'
            'print("element", c.mesh.element_type, c.materials[0].Elastic.model, len(c.boundary_conditions.loads))\n')
    run = subprocess.run([sys.executable, '-c', code, str(tmp_path / 'run' / 'resolved.yaml')], capture_output=True,
                         text=True, check=False)
    assert run.returncode == 0, run.stderr[-2000:]
    assert f'element {element} field' in run.stdout


# Extraction on runs solved here ---------------------------------------------------------------------

def _solve(mesh, C, F, deck, t):
    """Direct solve of K u = F with the per-point stiffness C (E, Q, 6, 6) at the deck's Gauss
    points and its Dirichlet values at time t; returns u (N, 3) and the Gauss point stress."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl
    from vvlib.common import table_value
    element = 'hex8' if mesh.nodes_per_element == 8 else 'hex20'
    xi = gauss_xi(resolve(), element)
    w = fem.solver_rule(mesh.nodes_per_element)[1]
    _, detJ, dNdx = fem.geometry(mesh.coords[mesh.conn], xi)
    T = lc.to_tensor4(C)
    Ke = np.einsum('eq,eqaj,eqijkl,eqbl->eaibk', detJ * w, dNdx, T, dNdx)
    n = mesh.nodes_per_element
    Ke = Ke.reshape(len(mesh.conn), 3 * n, 3 * n)
    dof = (3 * mesh.conn[:, :, None] + np.arange(3)).reshape(len(mesh.conn), -1)
    N = 3 * len(mesh.coords)
    K = sp.csr_matrix((Ke.ravel(), (np.repeat(dof, 3 * n, axis=1).ravel(), np.tile(dof, (1, 3 * n)).ravel())),
                      shape=(N, N))
    u = np.zeros(N)
    fixed = np.zeros(N, dtype=bool)
    for bc in deck['boundary_conditions']['dirichlet']:
        for c in bc['components']:
            idx = 3 * mesh.nsets[bc['region']] + 'xyz'.index(c)
            fixed[idx] = True
            u[idx] = table_value(bc['value'], t)
    rhs = F.ravel() - K @ u
    free = ~fixed
    u[free] = spl.spsolve(K[free][:, free].tocsc(), rhs[free])
    u = u.reshape(-1, 3)
    return u, lc.contract(C, fem.strain(mesh.coords, mesh.conn, u, xi))


def _solved_run(tmp_path, element, heated, n=2, nt=8, name='run'):
    run = tmp_path / name
    d, prep, _ = run_n06.write_run(FEM, run, n, n, nt, element, heated)
    mesh = io.read_inp(d['mesh']['file'], io.brick_type(d['mesh']['file']))
    F = np.asarray(prep['F'])
    comps = resolve()['stress_components']
    for k, t in enumerate((1.0, 2.0)):
        u, sig = _solve(mesh, prep['C'], F, d, t)
        io.write_npz_step(run / 'results', k, t, 1.0,
                          {'displacement': u, 'stress': fem.tensor_to_voigt(sig, comps)})
    return run


def _rows(out):
    return {(r['quantity'], r['variant'], r['position']): r for r in out['metrics']}


def _hoops(out, variant):
    return [r for r in out['metrics'] if r['quantity'] == 'hoop_stress' and r['variant'].startswith(variant)]


@pytest.mark.parametrize('heated', [False, True])
def test_extract_hex20_is_close_to_the_closed_form(tmp_path, heated):
    out = n06.extract(_solved_run(tmp_path, 'hex20', heated, n=4, nt=12), case('N06'))
    closed = _hoops(out, 'closed form')
    assert len(closed) == 4
    for r in closed:
        assert r['error'] < 0.3, (r['position'], r['observed'], r['reference'])
        assert r['within_limit'] is True
    by = {r['quantity']: r for r in out['metrics'] if r['quantity'] != 'hoop_stress'}
    assert by['radial_traction_jump']['within_limit'] is True
    assert by['axial_strain']['error'] < 0.1
    assert by['stress_field_consistency']['observed'] < 1e-12
    assert by['applied_load_resultant']['error'] < 1e-12
    vendor = _hoops(out, 'vendor')
    disputed = [r for r in vendor if r['threshold'] is None]
    assert len(disputed) == (1 if heated else 0)
    if heated:
        assert 'outer_25' in disputed[0]['position'] and 'disputed' in disputed[0]['note']
    # The bond: liner hoop above wrap hoop by about 555 MPa under pressure.
    jump = by['hoop_stress_jump']
    assert jump['error'] < 1.0 and (jump['observed'] > 5e8 if not heated else jump['observed'] > 1e8)


def test_extract_hex8_coarse_is_within_a_few_percent(tmp_path):
    out = n06.extract(_solved_run(tmp_path, 'hex8', False), case('N06'))
    for r in _hoops(out, 'closed form'):
        assert r['error'] < 5.0
    ps = _hoops(out, 'plane strain step')
    assert all(r['threshold'] is None for r in ps) and len(ps) == 4


def test_extract_detects_an_isotropic_fill(tmp_path):
    """A run solved with the liner stiffness everywhere (the deck's uniform fill without the driver)
    is far from the closed form at the bond and fails the field consistency check."""
    run = _solved_run(tmp_path, 'hex20', False, n=2, nt=6)
    d = io.read_yaml(run / 'resolved.yaml')
    mesh = io.read_inp(d['mesh']['file'], 'C3D20')
    C_iso = np.broadcast_to(lc.isotropic_pattern1(PAR['liner_E_Pa'], PAR['liner_nu']), (len(mesh.conn), 8, 6, 6))
    F = run_n06.common.nodal_loads(d, mesh)
    comps = resolve()['stress_components']
    shutil.rmtree(run / 'results')
    for k, t in enumerate((1.0, 2.0)):
        u, sig = _solve(mesh, np.ascontiguousarray(C_iso), F, d, t)
        io.write_npz_step(run / 'results', k, t, 1.0, {'displacement': u, 'stress': fem.tensor_to_voigt(sig, comps)})
    out = n06.extract(run, case('N06'))
    by = {r['quantity']: r for r in out['metrics'] if r['quantity'] != 'hoop_stress'}
    assert by['stress_field_consistency']['observed'] > 0.1
    outer = [r for r in _hoops(out, 'closed form') if 'outer_25' in r['position']][0]
    assert outer['within_limit'] is False


def test_extract_refuses_a_changed_fill_and_a_missing_record(tmp_path):
    run = _solved_run(tmp_path, 'hex8', False)
    saved = dict(np.load(run / n06.FILL_RECORD))
    saved['C_voigt'] = saved['C_voigt'] * 1.01
    np.savez(run / n06.FILL_RECORD, **saved)
    with pytest.raises(ValueError, match='filled differs'):
        n06.extract(run, case('N06'))
    (run / n06.RUN_RECORD).unlink()
    with pytest.raises(FileNotFoundError, match='run_n06'):
        n06.extract(run, case('N06'))


def test_extract_refuses_material_data_other_than_the_case(tmp_path):
    spec = copy.deepcopy(case('N06'))
    spec['parameters']['wrap_nu12'] = 0.3
    with pytest.raises(ValueError, match='differs from the case'):
        n06.extract(_solved_run(tmp_path, 'hex8', False), spec)


def test_evaluate_writes_metrics(tmp_path, capsys):
    run = _solved_run(tmp_path, 'hex8', True)
    evaluate.main(['N06', str(run)])
    assert (run / 'metrics.csv').exists() and (run / 'series_probes.csv').exists()
    text = capsys.readouterr().out
    assert 'status NOT_RUN' in text and 'hoop_stress' in text
