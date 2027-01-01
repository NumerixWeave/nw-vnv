"""Each extractor fed with fields built from the analytical solution, with falsified fields that
must fail their limits, and with the vvlib default conventions. No solver is involved."""
import math

import numpy as np
import pytest

from synth import (FEM, TEST_CONV, annulus_mesh, case, find, make_run, mesh, n01_bending_steps, n03_steps, n04_steps,
                   v01_step, v03_steps)
from vvlib import conventions, fem, io, n01, n03, n04_pilot, v01, v03
from vvlib.common import reference

REF = reference()
DEFAULT_CONV = dict(stress_components=conventions.STRESS_COMPONENTS, gauss_signs=conventions.GAUSS_SIGNS)


# N03 -------------------------------------------------------------------------------------------

@pytest.mark.parametrize('fmt', ['npz', 'fastdump'])
def test_n03_series_field(tmp_path, fmt):
    run = make_run(tmp_path, 'N03', n03_steps([0, 15, 31, 63, 95, 126, 127]), fmt)
    out = n03.extract(run, case('N03'))
    target = find(out, 'temperature_C', 'target')[0]
    tol = 1e-5 if fmt == 'npz' else 1e-4
    assert target['time_s'] == 32.0 and target['error'] < tol and target['within_limit'] is True
    assert abs(target['reference'] - 36.60311595901317) < 1e-8
    assert all(r['error'] < tol for r in find(out, 'temperature_C', 'history'))
    assert len(out['series']['history']) == 7
    assert find(out, 'dirichlet_residual_temperature')[0]['observed'] < (1e-9 if fmt == 'npz' else 1e-4)
    heat = find(out, 'heat_balance')[0]
    assert heat['observed'] is None and heat['note'].startswith('blocked')
    assert target['source'] == 'tools/reference.py t3'
    assert find(out, 'dirichlet_residual_temperature')[0]['source'] == 'resolved.yaml dirichlet'


def test_n03_target_not_written(tmp_path):
    run = make_run(tmp_path, 'N03', n03_steps(range(0, 128, 8), 500))
    out = n03.extract(run, case('N03'))
    target = find(out, 'temperature_C', 'target')[0]
    assert target['observed'] is None and target['within_limit'] is None
    assert 't = 30.25 s' in target['note']


def test_n03_offset_field_fails(tmp_path):
    run = make_run(tmp_path, 'N03', n03_steps([126, 127], offset_K=1.0))
    out = n03.extract(run, case('N03'))
    target = find(out, 'temperature_C', 'target')[0]
    assert abs(target['error'] - 1.0) < 1e-4 and target['within_limit'] is False
    # The offset also moves the constrained cold and hot faces.
    assert abs(find(out, 'dirichlet_residual_temperature')[0]['observed'] - 1.0) < 1e-6


def test_n03_nan_temperature_propagates(tmp_path):
    steps = n03_steps([126, 127])
    m = mesh('N03')
    steps[0].fields['temperature'][m.nsets['hot'][0]] = np.nan
    out = n03.extract(make_run(tmp_path, 'N03', steps), case('N03'))
    assert math.isnan(find(out, 'dirichlet_residual_temperature')[0]['observed'])
    assert any('temperature' in w and 'NaN' in w for w in out['warnings'])


def test_n03_deck_material_mismatch_refused(tmp_path):
    def edit(d):
        d['materials'][0]['Thermal']['conductivity'] = 40.0
    run = make_run(tmp_path, 'N03', n03_steps([127]), edit=edit)
    with pytest.raises(ValueError, match='conductivity'):
        n03.extract(run, case('N03'))


def test_n03_temperature_column_accepted(tmp_path):
    steps = n03_steps([127])
    steps[0].fields['temperature'] = steps[0].fields['temperature'][:, None]
    out = n03.extract(make_run(tmp_path, 'N03', steps), case('N03'))
    assert find(out, 'temperature_C', 'target')[0]['within_limit'] is True


# V01 -------------------------------------------------------------------------------------------

@pytest.mark.parametrize('conv', [TEST_CONV, None], ids=['test_conv', 'default_conv'])
def test_v01_lame_fields(tmp_path, conv):
    run = make_run(tmp_path, 'V01', v01_step(conv))
    out = v01.extract(run, case('V01'), conv)
    solver = find(out, 'bore_hoop_stress', 'solver_stress')[0]
    # Linear extrapolation of the 1/r^2 Lame field from the Gauss points to the bore of the
    # shipped 4 x 16 mesh under-estimates the hoop stress by about 2 %.
    assert 0 < solver['error'] < 3 and solver['within_limit'] is True
    # Stress recovered from the displacement converges under refinement (see the refinement test);
    # on the 4 x 16 mesh it only has to be finite and of the right sign.
    from_u = find(out, 'bore_hoop_stress', 'from_displacement')[0]
    assert math.isfinite(from_u['observed']) and from_u['observed'] > 0
    assert find(out, 'displacement_L2_relative')[0]['error'] < 0.02
    assert find(out, 'energy_norm_relative')[0]['error'] < 0.25
    assert find(out, 'applied_load_resultant')[0]['error'] < 1e-9
    assert find(out, 'dirichlet_residual_displacement')[0]['observed'] < 1e-15
    for q in ('displacement_L2_order', 'energy_norm_order'):
        r = find(out, q)[0]
        assert r['observed'] is None and r['threshold'] is not None and r['note'].startswith('blocked')


def test_v01_scaled_stress_fails(tmp_path):
    run = make_run(tmp_path, 'V01', v01_step(None, stress_scale=1.1))
    out = v01.extract(run, case('V01'))
    solver = find(out, 'bore_hoop_stress', 'solver_stress')[0]
    assert solver['error'] > 5 and solver['within_limit'] is False


def test_v01_wrong_gauss_order_fails(tmp_path):
    # Data written in TEST_CONV point order, read with the default order.
    run = make_run(tmp_path, 'V01', v01_step(TEST_CONV))
    out = v01.extract(run, case('V01'), DEFAULT_CONV)
    assert find(out, 'bore_hoop_stress', 'solver_stress')[0]['within_limit'] is False


def test_v01_missing_stress_blocked(tmp_path):
    run = make_run(tmp_path, 'V01', v01_step(None, with_stress=False))
    out = v01.extract(run, case('V01'))
    r = find(out, 'bore_hoop_stress', 'solver_stress')[0]
    assert r['observed'] is None and 'stress not written' in r['note']


def test_v01_deck_mismatch_refused(tmp_path):
    def edit(d):
        d['materials'][0]['Elastic']['nu'] = 0.29
    run = make_run(tmp_path, 'V01', v01_step(None), edit=edit)
    with pytest.raises(ValueError, match='nu'):
        v01.extract(run, case('V01'))


def test_v01_final_time_not_written_refused(tmp_path):
    steps = v01_step(None)
    steps[0] = io.Step(0, 0.5, 0.5, steps[0].fields)
    with pytest.raises(ValueError, match='total time'):
        v01.extract(make_run(tmp_path, 'V01', steps), case('V01'))


def test_v01_errors_converge_under_refinement():
    p = case('V01')['parameters']
    args = p['p_Pa'], p['a_m'], p['b_m'], p['E_Pa'], p['nu']
    ref_hoop = REF.lame_stress(p['a_m'])[1]
    l2, en, hoop = [], [], []
    for n in (1, 2, 4):
        m = annulus_mesh(4 * n, 16 * n)
        u = v01.exact_fields(m.coords, *args)[0]
        a, b = v01.field_errors(m, u, *args)
        l2.append(a)
        en.append(b)
        sig, xi = v01.stress_from_displacement(m, u, p['E_Pa'], p['nu'])
        hoop.append(abs(v01.bore_hoop(m, sig, xi)[0] - ref_hoop))
    assert l2[0] / l2[1] > 3 and l2[1] / l2[2] > 3.5
    assert en[0] / en[1] > 1.7 and en[1] / en[2] > 1.8
    assert hoop[0] > hoop[1] > hoop[2]


def test_v01_errors_of_wrong_displacement():
    # A displacement 10 % too large has a relative L2 error of 0.1 up to the interpolation error.
    p = case('V01')['parameters']
    args = p['p_Pa'], p['a_m'], p['b_m'], p['E_Pa'], p['nu']
    m = annulus_mesh(16, 64)
    u = v01.exact_fields(m.coords, *args)[0]
    l2, en = v01.field_errors(m, 1.1 * u, *args)
    assert abs(l2 - 0.1) < 0.01 and en > 0.05


# N01 -------------------------------------------------------------------------------------------

def test_n01_uniform_target_state(tmp_path):
    m = mesh('N01')
    p = case('N01')['parameters']
    E, nu, s0 = p['E_Pa'], p['nu'], p['target_Pa']
    eps = np.diag([-nu * s0 / E, s0 / E, -nu * s0 / E])
    u = m.coords @ eps
    sig = np.zeros((len(m.conn), 8, 3, 3))
    sig[..., 1, 1] = s0
    run = make_run(tmp_path, 'N01', [io.Step(0, 1.0, 1.0, {
        'displacement': u, 'stress': fem.tensor_to_voigt(sig, TEST_CONV['stress_components'])})])
    out = n01.extract(run, case('N01'), TEST_CONV)
    for variant in ('solver_extrapolated', 'solver_nearest_gp', 'from_displacement'):
        r = find(out, 'sigma_yy', variant)[0]
        assert r['error'] < 1e-8 and r['within_limit'] is True, variant
    load = find(out, 'applied_load_resultant')[0]
    assert load['error'] < 1e-10 and load['threshold'] is None and load['within_limit'] is None
    assert len(load['observed']) == 3 and load['observed'][:2] == [0.0, 0.0]
    for q in ('force_balance', 'moment_resultant'):
        r = find(out, q)[0]
        assert r['observed'] is None and r['threshold'] == case('N01')['proposed_acceptance']['force_balance_relative_max']
        assert 'reactions' in r['note']
    area = find(out, 'loaded_area')[0]
    assert 0 < area['error'] < 0.01


def _nearest_gp_fraction(m):
    """sigma_yy / target at the upper Gauss point layer of the top element layer."""
    z = np.unique(np.round(m.coords[:, 2], 12))
    z1, z2 = z[-2], z[-1]
    zg = (z1 + z2) / 2 + (z2 - z1) / 2 / np.sqrt(3)
    return 2 * zg / z2 - 1


@pytest.mark.parametrize('conv', [None, TEST_CONV], ids=['default_conv', 'test_conv'])
def test_n01_bending_field(tmp_path, conv):
    run = make_run(tmp_path, 'N01', n01_bending_steps(conv))
    out = n01.extract(run, case('N01'), conv)
    target = case('N01')['parameters']['target_Pa']
    r = find(out, 'sigma_yy', 'solver_extrapolated')[0]
    assert r['error'] < 1e-8 and r['within_limit'] is True
    near = find(out, 'sigma_yy', 'solver_nearest_gp')[0]
    assert near['observed'] == pytest.approx(target * _nearest_gp_fraction(mesh('N01')), rel=1e-9)
    assert near['within_limit'] is False
    assert math.isfinite(find(out, 'sigma_yy', 'from_displacement')[0]['observed'])


def test_n01_wrong_sign_fails(tmp_path):
    run = make_run(tmp_path, 'N01', n01_bending_steps(None, scale=-1.0))
    out = n01.extract(run, case('N01'))
    r = find(out, 'sigma_yy', 'solver_extrapolated')[0]
    assert abs(r['error'] - 200) < 1e-6 and r['within_limit'] is False


def test_n01_wrong_gauss_order_fails(tmp_path):
    run = make_run(tmp_path, 'N01', n01_bending_steps(TEST_CONV))
    out = n01.extract(run, case('N01'), DEFAULT_CONV)
    r = find(out, 'sigma_yy', 'solver_extrapolated')[0]
    assert r['error'] > 5 and r['within_limit'] is False


def test_n01_missing_stress_blocked(tmp_path):
    steps = n01_bending_steps(None)
    del steps[0].fields['stress']
    out = n01.extract(make_run(tmp_path, 'N01', steps), case('N01'))
    for v in ('solver_extrapolated', 'solver_nearest_gp'):
        r = find(out, 'sigma_yy', v)[0]
        assert r['observed'] is None and 'stress not written' in r['note']


def test_n01_nonzero_dirichlet_residual(tmp_path):
    steps = n01_bending_steps(None)
    m = mesh('N01')
    u = steps[0].fields['displacement']
    u[:] = 0.0
    u[m.nsets['rim'][0], 2] = 3e-6
    out = n01.extract(make_run(tmp_path, 'N01', steps), case('N01'))
    assert find(out, 'dirichlet_residual_displacement')[0]['observed'] == pytest.approx(3e-6, rel=1e-12)


# N04 -------------------------------------------------------------------------------------------

@pytest.mark.parametrize('fmt', ['npz', 'fastdump'])
def test_n04_return_map_path(tmp_path, fmt):
    run = make_run(tmp_path, 'N04_pilot', n04_steps(TEST_CONV), fmt)
    out = n04_pilot.extract(run, case('N04_pilot'), TEST_CONV)
    tight = fmt == 'npz'
    stress = find(out, 'axial_stress')
    peeq = find(out, 'peeq')
    assert len(stress) == 3 and len(peeq) == 3
    assert all(r['error'] < (1e-9 if tight else 1e-4) and r['within_limit'] for r in stress)
    assert all(r['error'] < (1e-12 if tight else 1e-8) and r['within_limit'] for r in peeq)
    slope = find(out, 'unloading_slope')[0]
    assert slope['error'] < (1e-6 if tight else 1e-2) and slope['within_limit'] is True
    assert slope['reference'] == 210e9
    if not tight:
        assert 'X0.bin matches the mesh node order' in out['warnings']
        assert 'conn.bin read as int32 matches the mesh connectivity' in out['warnings']


def test_n04_default_conventions(tmp_path):
    run = make_run(tmp_path, 'N04_pilot', n04_steps())
    out = n04_pilot.extract(run, case('N04_pilot'))
    assert all(r['within_limit'] is True for r in find(out, 'axial_stress'))
    assert find(out, 'unloading_slope')[0]['within_limit'] is True


def test_n04_stress_blocked_without_component_order(tmp_path):
    run = make_run(tmp_path, 'N04_pilot', n04_steps())
    out = n04_pilot.extract(run, case('N04_pilot'), dict(stress_components=None))
    assert all(r['observed'] is None for r in find(out, 'axial_stress'))
    assert all(r['error'] < 1e-12 for r in find(out, 'peeq'))
    assert find(out, 'unloading_slope')[0]['observed'] is None


def test_n04_scaled_stress_fails(tmp_path):
    run = make_run(tmp_path, 'N04_pilot', n04_steps(stress_scale=1.02))
    out = n04_pilot.extract(run, case('N04_pilot'))
    assert all(r['within_limit'] is False for r in find(out, 'axial_stress'))
    slope = find(out, 'unloading_slope')[0]
    assert abs(slope['error'] - 2.0) < 1e-6 and slope['within_limit'] is False


def test_n04_peeq_offset_fails(tmp_path):
    run = make_run(tmp_path, 'N04_pilot', n04_steps(peeq_offset=1e-4))
    out = n04_pilot.extract(run, case('N04_pilot'))
    assert all(r['within_limit'] is False for r in find(out, 'peeq'))


def test_n04_turning_point_not_written(tmp_path):
    steps = [s for s in n04_steps() if s.step != 19]
    out = n04_pilot.extract(make_run(tmp_path, 'N04_pilot', steps), case('N04_pilot'))
    first = [r for r in find(out, 'axial_stress') if r['position'].startswith('turning point 1')]
    assert first and first[0]['observed'] is None and 'no step written' in first[0]['note']
    assert find(out, 'unloading_slope')[0]['observed'] is None


def test_n04_slope_blocked_on_skipped_step(tmp_path):
    steps = [s for s in n04_steps() if s.step != 20]
    out = n04_pilot.extract(make_run(tmp_path, 'N04_pilot', steps), case('N04_pilot'))
    r = find(out, 'unloading_slope')[0]
    assert r['observed'] is None and 'not consecutive' in r['note']


def test_n04_slope_blocked_when_strain_does_not_decrease(tmp_path):
    steps = n04_steps()
    steps[20].fields['displacement'] = steps[19].fields['displacement'].copy()
    out = n04_pilot.extract(make_run(tmp_path, 'N04_pilot', steps), case('N04_pilot'))
    r = find(out, 'unloading_slope')[0]
    assert r['observed'] is None and 'does not decrease' in r['note']


def test_n04_slope_blocked_beyond_elastic_range(tmp_path):
    steps = n04_steps()
    m = mesh('N04_pilot')
    steps[20].fields['displacement'] = m.coords * [0.0, 0.0, -0.001]
    out = n04_pilot.extract(make_run(tmp_path, 'N04_pilot', steps), case('N04_pilot'))
    r = find(out, 'unloading_slope')[0]
    assert r['observed'] is None and 'elastic unloading range' in r['note']


def test_n04_table_mismatch_warns(tmp_path):
    def edit(d):
        z1 = next(b for b in d['boundary_conditions']['dirichlet'] if b['region'] == 'z1')
        z1['value']['table'][1][1] = 3.1e-5
    out = n04_pilot.extract(make_run(tmp_path, 'N04_pilot', n04_steps(), edit=edit), case('N04_pilot'))
    assert any('differs from the case strain path' in w for w in out['warnings'])


@pytest.mark.parametrize('case_id, line, inverted', [
    ('N03', '1, 1, 2, 8, 7, 13, 14, 20, 19', '1, 13, 14, 20, 19, 1, 2, 8, 7'),
    ('N04_pilot', '1, 1, 2, 4, 3, 5, 6, 8, 7', '1, 5, 6, 8, 7, 1, 2, 4, 3')])
def test_inverted_element_refused(tmp_path, case_id, line, inverted):
    # Element 1 with its bottom and top faces swapped: same nodes, negative Jacobian determinant.
    name = 'N04' if case_id == 'N04_pilot' else case_id
    text = (FEM / 'meshes' / f'{name}.inp').read_text()
    assert text.splitlines().count(line) == 1
    bad = tmp_path / f'{name}_inverted.inp'
    bad.write_text(text.replace(line, inverted, 1))
    steps = n03_steps([127]) if case_id == 'N03' else n04_steps()
    run = make_run(tmp_path, case_id, steps, mesh_file=bad)
    module = n03 if case_id == 'N03' else n04_pilot
    with pytest.raises(ValueError, match='Jacobian'):
        module.extract(run, case(case_id))


# V03 -------------------------------------------------------------------------------------------

def _shift_conv(shift):
    return dict(TEST_CONV, velocity_time_shift_dt=shift)


@pytest.mark.parametrize('stagger', [0.0, -0.5])
def test_v03_wave_solution(tmp_path, stagger):
    run = make_run(tmp_path, 'V03', v03_steps(stagger))
    out = v03.extract(run, case('V03'), _shift_conv(stagger))
    tp = find(out, 'free_face_first_peak_time')[0]
    vp = find(out, 'free_face_first_peak_velocity')[0]
    assert tp['error'] < 0.01 and tp['within_limit'] is True
    assert vp['error'] < 0.05 and vp['within_limit'] is True
    assert find(out, 'free_face_velocity_history')[0]['error'] < 1e-12
    assert find(out, 'gauge_velocity_history')[0]['error'] < 1e-12
    refl = find(out, 'gauge_reflected_peak_velocity')[0]
    assert refl['reference'] == pytest.approx(1.0, rel=1e-12)
    assert refl['error'] < 0.05 and refl['within_limit'] is True
    sign = find(out, 'gauge_reflected_sign')[0]
    assert sign['observed'] == 1.0 and sign['within_limit'] is True
    assert find(out, 'drive_velocity_residual')[0]['observed'] < 1e-3
    assert find(out, 'dirichlet_residual_displacement')[0]['observed'] == 0.0
    p = case('V03')['parameters']
    exact_energy = p['rho_kg_m3'] * 1e-4 * REF.v03_wave_speed() * 3 * REF.V03_PULSE_S / 8
    for r in find(out, 'post_drive_energy_drift'):
        # Interpolating the continuum pulse on 1 cm elements changes the discrete energy slightly
        # while the pulse reflects; this bounds that change, not a solver error.
        assert r['error'] < 1.5, r['variant']
        e0 = float(r['note'].split('E(t0) = ')[1].split(' J')[0])
        assert abs(e0 - exact_energy) / exact_energy < 0.02
    series = out['series']['velocity']
    assert len(series) == 1400 and series[0]['gauge_reference_m_s'] is not None


def test_v03_default_conventions_judge_time_quantities(tmp_path):
    run = make_run(tmp_path, 'V03', v03_steps())
    out = v03.extract(run, case('V03'))
    tp = find(out, 'free_face_first_peak_time')[0]
    assert tp['observed'] is not None and tp['within_limit'] is True
    drift = find(out, 'post_drive_energy_drift')
    assert {r['variant'] for r in drift} == {'consistent_mass', 'lumped_mass'}
    assert all(r['observed'] is not None and r['within_limit'] is not None for r in drift)
    assert len(find(out, 'drive_velocity_residual')) == 1
    assert out['series']['velocity'][0]['velocity_time_s'] is not None


def test_v03_unsettled_shift_blocks_time_quantities(tmp_path):
    run = make_run(tmp_path, 'V03', v03_steps())
    out = v03.extract(run, case('V03'), dict(velocity_time_shift_dt=None))
    tp = find(out, 'free_face_first_peak_time')[0]
    assert tp['observed'] is None and 'velocity_time_shift_dt' in tp['note']
    vp = find(out, 'free_face_first_peak_velocity')[0]
    assert vp['within_limit'] is True
    assert find(out, 'gauge_reflected_peak_velocity')[0]['within_limit'] is True
    for q in ('free_face_velocity_history', 'gauge_velocity_history', 'post_drive_energy_drift'):
        assert all(r['observed'] is None and r['note'].startswith('blocked') for r in find(out, q)), q
    drive = find(out, 'drive_velocity_residual')
    assert {r['variant'] for r in drive} == {'shift_0', 'shift_-0.5'}
    assert out['series']['velocity'][0]['velocity_time_s'] is None


@pytest.mark.parametrize('stagger', [0.0, -0.5])
def test_v03_drive_residual_rows_separate(tmp_path, stagger):
    # The drive table follows sin^2(pi t / T); a half-step error in the velocity time moves the
    # table value by about pi dt / (2 T) = 9.8e-3 m/s at the steepest slope. Linear interpolation of
    # the 0.5 us table against the exact pulse is below 3.9e-4 m/s.
    run = make_run(tmp_path, 'V03', v03_steps(stagger))
    out = v03.extract(run, case('V03'), dict(velocity_time_shift_dt=None))
    rows = {r['variant']: r['observed'] for r in find(out, 'drive_velocity_residual')}
    half_step = math.pi * 2.5e-7 / (2 * REF.V03_PULSE_S)
    right, wrong = ('shift_0', 'shift_-0.5') if stagger == 0.0 else ('shift_-0.5', 'shift_0')
    assert rows[right] < 5e-4
    assert rows[wrong] == pytest.approx(half_step, rel=0.05)


def test_v03_truncated_run_refused(tmp_path):
    # Output ends at 295 us, after the reflected pulse has passed the midspan gauge but before
    # the total time of 350 us.
    run = make_run(tmp_path, 'V03', v03_steps(n=1180))
    with pytest.raises(ValueError, match='total time'):
        v03.extract(run, case('V03'), _shift_conv(0.0))


def test_v03_zero_shift_without_dt(tmp_path):
    steps = [io.Step(s.step, s.time, float('nan'), s.fields) for s in v03_steps()]
    out = v03.extract(make_run(tmp_path, 'V03', steps), case('V03'), _shift_conv(0.0))
    r = find(out, 'drive_velocity_residual')[0]
    assert math.isfinite(r['observed']) and r['observed'] < 5e-4
    drift = find(out, 'post_drive_energy_drift')
    assert len(drift) == 2 and all(d['observed'] is not None and d['within_limit'] is not None for d in drift)


def test_v03_peak_fitted_at_velocity_times_with_variable_dt(tmp_path):
    # Alternating step sizes 0.15 us and 0.35 us; velocity written half a step before each step time.
    dts = np.tile([1.5e-7, 3.5e-7], 700)
    out = v03.extract(make_run(tmp_path, 'V03', v03_steps(-0.5, dts=dts)), case('V03'), _shift_conv(-0.5))
    tv = np.array([s['velocity_time_s'] for s in out['series']['velocity']])
    vff = np.array([s['free_face_vz_m_s'] for s in out['series']['velocity']])
    window = tv < 3 * case('V03')['parameters']['length_m'] / REF.v03_wave_speed()
    tp, vp, _ = v03.parabolic_peak(tv[window], vff[window])
    peak = find(out, 'free_face_first_peak_velocity')[0]
    assert peak['observed'] == pytest.approx(vp, rel=1e-12) and peak['time_s'] == pytest.approx(tp, rel=1e-12)
    assert peak['within_limit'] is True and 'velocity times' in peak['note']
    assert find(out, 'free_face_first_peak_time')[0]['within_limit'] is True
    refl = find(out, 'gauge_reflected_peak_velocity')[0]
    assert refl['within_limit'] is True and 'velocity times' in refl['note']


def test_v03_invalid_shift_refused(tmp_path):
    run = make_run(tmp_path, 'V03', v03_steps(n=10))
    with pytest.raises(ValueError):
        v03.extract(run, case('V03'), _shift_conv(0.5))


def test_v03_sparse_output_blocks_peak(tmp_path):
    steps = v03_steps()
    run = make_run(tmp_path, 'V03', [steps[0], steps[700], steps[1399]])
    out = v03.extract(run, case('V03'), _shift_conv(0.0))
    for q in ('free_face_first_peak_time', 'free_face_first_peak_velocity', 'gauge_reflected_peak_velocity'):
        r = find(out, q)[0]
        assert r['observed'] is None and r['within_limit'] is None, q
    # Steps 700 and 1399 are not consecutive; the energy is still compared at written steps.
    assert len(find(out, 'post_drive_energy_drift')) == 2


def test_v03_low_amplitude_fails(tmp_path):
    run = make_run(tmp_path, 'V03', v03_steps(vscale=0.9))
    out = v03.extract(run, case('V03'), _shift_conv(0.0))
    assert find(out, 'free_face_first_peak_velocity')[0]['within_limit'] is False
    assert find(out, 'gauge_reflected_peak_velocity')[0]['within_limit'] is False


def test_v03_late_peak_fails(tmp_path):
    run = make_run(tmp_path, 'V03', v03_steps(delay=2e-6))
    out = v03.extract(run, case('V03'), _shift_conv(0.0))
    tp = find(out, 'free_face_first_peak_time')[0]
    assert tp['error'] > 0.5 and tp['within_limit'] is False


def test_v03_inverted_reflection_fails(tmp_path):
    run = make_run(tmp_path, 'V03', v03_steps(free_sign=-1.0))
    out = v03.extract(run, case('V03'), _shift_conv(0.0))
    sign = find(out, 'gauge_reflected_sign')[0]
    assert sign['observed'] == -1.0 and sign['within_limit'] is False
    assert find(out, 'gauge_reflected_peak_velocity')[0]['within_limit'] is False


def test_v03_energy_gain_fails(tmp_path):
    steps = v03_steps()
    for s in steps:
        if s.time > 2.5e-4:
            s.fields['velocity'] *= 1.1
    out = v03.extract(make_run(tmp_path, 'V03', steps), case('V03'), _shift_conv(0.0))
    for r in find(out, 'post_drive_energy_drift'):
        assert r['error'] > 1 and r['within_limit'] is False, r['variant']


def test_v03_roller_residual_and_nan(tmp_path):
    steps = v03_steps()
    m = mesh('V03')
    steps[50].fields['displacement'][m.nsets['rollers'][3], 0] = 2e-9
    steps[60].fields['velocity'][m.nsets['drive'][0], 2] = np.nan
    out = v03.extract(make_run(tmp_path, 'V03', steps), case('V03'), _shift_conv(0.0))
    assert find(out, 'dirichlet_residual_displacement')[0]['observed'] == pytest.approx(2e-9, rel=1e-12)
    assert math.isnan(find(out, 'drive_velocity_residual')[0]['observed'])
    assert any('velocity' in w and 'NaN' in w for w in out['warnings'])
