"""N05 laminated strip: layered beam reference, ply stiffness, mesh, line load, deck and the extractor on
runs solved here with a direct sparse solve of the same discrete problem. No TiFEM solver."""
import copy
import importlib.util
import subprocess
import sys

import numpy as np
import pytest

import evaluate
import mesh_n05
import run_n05
from synth import FEM, case
from vvlib import fem, io, n05
from vvlib import laminated_beam as lb
from vvlib import orthotropic as ot

PAR = case('N05')['parameters']
TGT = PAR['targets']
Q = PAR['line_load_N_m']


def _counts(n):
    return [n] * len(n05.GEOMETRY['ply_thickness_m'])


# Layered beam -------------------------------------------------------------------------------------

def test_layered_beam_reproduces_the_vendor_targets():
    """With the transcribed geometry the beam gives the two stress targets; the deflection is within 1 %."""
    ref = n05.beam_reference(n05.material(PAR), Q)
    assert ref['sigma_E'] == pytest.approx(TGT['sigma_E_Pa'], rel=1e-4)
    assert ref['tau_D'] == pytest.approx(TGT['tau_D_Pa'], rel=2e-3)
    assert ref['tau_D_top'] == pytest.approx(ref['tau_D'], rel=1e-12)
    assert ref['w'] == pytest.approx(TGT['w_E_m'], rel=1e-2)
    assert ref['w_shear'] / ref['w'] == pytest.approx(0.04, abs=0.01)


def test_layered_beam_of_one_material_is_the_textbook_beam():
    E, G, t, L, q = 70e9, 26e9, 2e-3, 0.05, 1e3
    beam = lb.LayeredBeam([-t / 2, 0.0, t / 2], [E, E], [G, G])
    assert beam.EI == pytest.approx(E * t ** 3 / 12, rel=1e-12) and abs(beam.z0) < 1e-18
    assert beam.tau_xz(1.0, 0.0) == pytest.approx(1.5 / t, rel=1e-12)       # resultant 1 N/m
    assert beam.tau_xz(1.0, t / 2) == pytest.approx(0.0, abs=1e-9)
    assert beam.shear_flexibility() == pytest.approx(1.2 / (G * t), rel=1e-10)    # kappa = 5 / 6
    ref = lb.three_point(beam, L, q)
    assert ref['w_bending'] == pytest.approx(-q * L ** 3 / (48 * E * t ** 3 / 12), rel=1e-12)
    assert beam.sigma_xx(ref['M'], -t / 2) == pytest.approx(1.5 * q * L / t ** 2, rel=1e-12)


def test_layered_beam_shear_vanishes_at_both_faces_and_is_continuous():
    ref = n05.beam_reference(n05.material(PAR), Q)
    beam, z = ref['beam'], n05.interfaces()
    assert abs(beam.tau_xz(ref['V'], z[-1])) < 1e-9 * abs(ref['tau_D'])
    for zi in z[1:-1]:
        assert beam.tau_xz(ref['V'], zi - 1e-12) == pytest.approx(beam.tau_xz(ref['V'], zi + 1e-12), rel=1e-6)
    # The bending stress jumps at an interface with the ply modulus.
    assert beam.sigma_xx(ref['M'], z[1], 'below') / beam.sigma_xx(ref['M'], z[1], 'above') == pytest.approx(
        PAR['E1_Pa'] / PAR['E2_Pa'], rel=1e-2)


# Ply stiffness ------------------------------------------------------------------------------------

def test_ply_stiffness_holds_the_constants_and_rotates_with_the_ply():
    mat = n05.material(PAR)
    C0, C90 = n05.ply_stiffness_mesh(mat, [0.0, 90.0])
    S = np.linalg.inv(C0)
    assert 1 / S[0, 0] == pytest.approx(PAR['E1_Pa']) and 1 / S[1, 1] == pytest.approx(PAR['E2_Pa'])
    assert -S[0, 1] * PAR['E1_Pa'] == pytest.approx(PAR['nu12'])
    assert -S[1, 2] * PAR['E2_Pa'] == pytest.approx(PAR['nu23'])
    assert (C0[3, 3], C0[4, 4], C0[5, 5]) == pytest.approx((PAR['G12_Pa'], PAR['G13_Pa'], PAR['G23_Pa']))
    # The 90 degree ply has its fibre along y: x and y swap, G_xz of the ply is G_23.
    assert C90[0, 0] == pytest.approx(C0[1, 1]) and C90[1, 1] == pytest.approx(C0[0, 0])
    assert C90[2, 2] == pytest.approx(C0[2, 2]) and C90[4, 4] == pytest.approx(C0[5, 5])
    assert np.abs(C90[:3, 3:]).max() < 1e-6 * C0[0, 0]
    assert np.allclose(n05.ply_stiffness_mesh(mat, [180.0])[0], C0, rtol=0, atol=1e-6 * C0[0, 0])


def test_rotated_stiffness_maps_rotated_strain_to_rotated_stress():
    rng = np.random.default_rng(5)
    C = n05.ply_stiffness(n05.material(PAR))
    R = ot.rotation_z(37.0)
    eps = rng.normal(size=(3, 3))
    eps = 0.5 * (eps + eps.T)
    sig_local = ot.contract(C, eps)
    sig = ot.contract(ot.rotate_stiffness(C, R), R @ eps @ R.T)
    assert np.allclose(sig, R @ sig_local @ R.T, rtol=0, atol=1e-9 * np.abs(sig_local).max())


# Mesh and loads -----------------------------------------------------------------------------------

@pytest.mark.parametrize('element', ['hex8', 'hex20'])
def test_mesh_sets_plies_and_interfaces(element):
    lay = mesh_n05.Layout(6, 2, [1, 2, 1, 3, 1, 2, 1])
    m = mesh_n05.build(lay, element)
    fem.check_jacobians(m.coords, m.conn)
    z = n05.interfaces()
    plies = n05.element_plies(m, z)
    per_ply = len(m.conn) // lay.nz
    assert [int(np.sum(plies == k)) for k in range(7)] == [per_ply * n for n in lay.ply_elements]
    assert np.allclose(m.coords[m.nsets['sym_x'], 0], 0.015) and np.allclose(m.coords[m.nsets['sym_y'], 1], 0.0)
    A = m.coords[m.nsets['support_A']]
    assert np.allclose(A[:, 0], 0.0) and np.allclose(A[:, 2], z[0])
    assert np.allclose(m.coords[m.nsets['load_C']][:, [0, 2]], [0.015, z[-1]])
    assert len(m.nsets['point_E']) == 1 and np.allclose(m.coords[m.nsets['point_E'][0]], [0.015, 0.0, z[0]])
    D = m.coords[m.nsets['column_D']]
    assert np.allclose(D[:, :2], [0.0075, 0.0]) and all(np.isclose(D[:, 2], zi).any() for zi in z)
    assert m.coords[:, 0].min() == pytest.approx(-0.005) and m.coords[:, 1].max() == pytest.approx(0.005)
    # Neighbouring plies share the interface nodes.
    for k in range(6):
        shared = set(m.conn[plies == k].ravel()) & set(m.conn[plies == k + 1].ravel())
        assert shared and np.allclose(m.coords[list(shared), 2], z[k + 1])


@pytest.mark.parametrize('element', ['hex8', 'hex20'])
def test_line_load_is_consistent(element):
    lay = mesh_n05.Layout(4, 3, _counts(1))
    m = mesh_n05.build(lay, element)
    F = mesh_n05.line_load_forces(m, lay, Q)
    assert F.sum(axis=0) == pytest.approx([0.0, 0.0, -Q * 0.010 / 4], rel=1e-12, abs=1e-15)
    rows = m.nsets['load_C']
    assert np.count_nonzero(F[:, 2]) == len(rows) and np.abs(F[:, :2]).max() == 0.0
    f = -F[rows[np.argsort(m.coords[rows, 1])], 2] / (Q / 2 * 0.005 / 3)
    want = [0.5, 1, 1, 0.5] if element == 'hex8' else [1 / 6, 2 / 3, 1 / 3, 2 / 3, 1 / 3, 2 / 3, 1 / 6]
    assert np.allclose(f, want, rtol=1e-12)


def test_layout_refuses_odd_span_counts():
    with pytest.raises(ValueError, match='even'):
        mesh_n05.Layout(5, 2, _counts(1))
    assert mesh_n05.ply_counts(2, n05.GEOMETRY['ply_thickness_m'], scaled=True) == [2, 2, 2, 8, 2, 2, 2]


# Deck ---------------------------------------------------------------------------------------------

def test_deck_holds_the_constraints_and_the_field_card():
    d = io.read_yaml(FEM / 'inputs' / 'N05.yaml')
    held = {(b['region'], c) for b in d['boundary_conditions']['dirichlet'] for c in b['components']}
    assert held == {('sym_x', 'x'), ('sym_y', 'y'), ('support_A', 'z')}
    el = d['materials'][0]['Elastic']
    assert el['model'] == 'field' and len(d['materials']) == 1
    assert np.allclose(el['C_voigt'], n05.ply_stiffness_mesh(n05.material(PAR), [0.0])[0])
    assert d['physics']['mechanics']['formulation'] == 'small_strain'
    assert d['output']['format'] == 'npz' and d['optimization']['ti_type'] == 'f64'
    assert d['boundary_conditions']['loads'] == []
    assert 'inputs/N05.yaml' in case('N05')['solver_inputs']


@pytest.mark.skipif(importlib.util.find_spec('tifem') is None, reason='TiFEM not installed')
@pytest.mark.parametrize('element', ['hex8', 'hex20'])
def test_deck_passes_the_solver_schema(tmp_path, element):
    run_n05.write_run(FEM, tmp_path / 'run', 4, 1, _counts(1), element)
    code = ('import sys\n'
            'from tifem.Sim_managers.config.loader import ConfigLoader\n'
            'c = ConfigLoader.load(sys.argv[1])\n'
            'print("element", c.mesh.element_type, c.materials[0].Elastic.model, len(c.boundary_conditions.loads))\n')
    run = subprocess.run([sys.executable, '-c', code, str(tmp_path / 'run' / 'resolved.yaml')], capture_output=True,
                         text=True, check=False)
    assert run.returncode == 0, run.stderr[-2000:]
    assert f'element {element} field' in run.stdout


# Extraction on runs solved here -------------------------------------------------------------------

def _solved_run(tmp_path, element, n_span=12, n_ply=1, name='run', C=None):
    run = tmp_path / name
    d, prep, _ = run_n05.write_run(FEM, run, n_span, 2, _counts(n_ply), element, solver_kind='scipy-direct')
    if C is not None:
        prep = dict(prep, C=C)
    run_n05.run_direct(run, d, prep)
    return run


def _rows(out):
    return {(r['quantity'], r['variant'], r['position'].split(' (')[0]): r for r in out['metrics']}


def test_extract_hex20_is_close_to_the_beam_and_the_targets(tmp_path):
    out = n05.extract(_solved_run(tmp_path, 'hex20'), case('N05'))
    r = _rows(out)
    assert r[('deflection', 'vendor', 'E')]['error'] < 1.0
    assert r[('bending_stress', 'layered beam', 'E')]['error'] < 3.0
    for method in ('below', 'above', 'equilibrium'):
        assert r[('interlaminar_shear', f'layered beam, {method}', 'D')]['within_limit'] is True
    assert r[('interlaminar_shear', 'layered beam, equilibrium', 'D')]['error'] < 1.0
    assert r[('stress_field_consistency', '', '')]['observed'] < 1e-12
    assert r[('applied_load_resultant', '', '')]['error'] < 1e-12
    assert any('scipy-direct' in w for w in out['warnings'])
    trace = out['series']['column_D']
    # Each interface appears once from each side.
    for zi in n05.interfaces()[1:-1]:
        sides = {t['where'] for t in trace if abs(t['z_m'] - zi) < 1e-12}
        assert sides == {'top of ply', 'bottom of ply'}


def test_equilibrium_recovery_beats_direct_extrapolation_on_coarse_hex8(tmp_path):
    out = n05.extract(_solved_run(tmp_path, 'hex8'), case('N05'))
    r = _rows(out)
    eq = r[('interlaminar_shear', 'layered beam, equilibrium', 'D')]['error']
    assert eq < 8.0
    assert eq < r[('interlaminar_shear', 'layered beam, below', 'D')]['error']
    assert eq < r[('interlaminar_shear', 'layered beam, above', 'D')]['error']


def test_extract_detects_a_uniform_fill(tmp_path):
    """A run solved with the 0 degree ply everywhere (the deck's uniform fill without the driver) is
    stiffer than the laminate and fails the field consistency check."""
    d = io.read_yaml(FEM / 'inputs' / 'N05.yaml')
    lay = mesh_n05.Layout(12, 2, _counts(1))
    E = len(mesh_n05.build(lay, 'hex8').conn)
    C0 = np.ascontiguousarray(np.broadcast_to(np.asarray(d['materials'][0]['Elastic']['C_voigt']), (E, 8, 6, 6)))
    out = n05.extract(_solved_run(tmp_path, 'hex8', C=C0), case('N05'))
    r = _rows(out)
    assert r[('stress_field_consistency', '', '')]['observed'] > 0.1
    assert r[('deflection', 'vendor', 'E')]['within_limit'] is False


def test_extract_refuses_a_changed_fill_and_a_missing_record(tmp_path):
    run = _solved_run(tmp_path, 'hex8', n_span=4)
    saved = dict(np.load(run / n05.FILL_RECORD))
    saved['C_voigt'] = saved['C_voigt'] * 1.01
    np.savez(run / n05.FILL_RECORD, **saved)
    with pytest.raises(ValueError, match='filled differs'):
        n05.extract(run, case('N05'))
    (run / n05.RUN_RECORD).unlink()
    with pytest.raises(FileNotFoundError, match='run_n05'):
        n05.extract(run, case('N05'))


def test_extract_refuses_material_data_other_than_the_case(tmp_path):
    spec = copy.deepcopy(case('N05'))
    spec['parameters']['G13_Pa'] = 2.5e9
    with pytest.raises(ValueError, match='differs from the case'):
        n05.extract(_solved_run(tmp_path, 'hex8', n_span=4), spec)


def test_evaluate_writes_metrics(tmp_path, capsys):
    run = _solved_run(tmp_path, 'hex8', n_span=4)
    evaluate.main(['N05', str(run)])
    for name in ('metrics.csv', 'series_column_D.csv', 'series_column_E.csv', 'series_equilibrium_D.csv'):
        assert (run / name).exists()
    text = capsys.readouterr().out
    assert 'status NOT_RUN' in text and 'interlaminar_shear' in text
