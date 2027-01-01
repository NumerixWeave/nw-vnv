"""V05 cylinder mesh, deck variants, probe arithmetic and the final-shape extractor on synthetic run
folders. No solver is involved: the final state is a hand-made mushroom, the radius growing
linearly toward the impact face, with an axial shortening, so length, diameter and profile are
known in closed form."""
import copy
import csv
import dataclasses
import enum
import json
import logging
import math
import types

import numpy as np
import pytest
import yaml

import compare_v05
import evaluate
import mesh_v05
import run_v05
from synth import FEM, case
from vvlib import fem, io, v05

CASE = case('V05')
PAR = CASE['parameters']
R0, L0 = PAR['diameter_m'] / 2, PAR['length_m']
# Synthetic final shape: length c L0, radius R0 (1 + a (1 - z / L0)) at reference height z.
C_LEN, A_RAD = 0.7, 0.6


# Mesh -------------------------------------------------------------------------------------------

@pytest.mark.parametrize('quarter', [True, False])
@pytest.mark.parametrize('radial', [2, 3, 8])
def test_mesh_positive_and_sets(radial, quarter):
    m = mesh_v05.cylinder(radial, quarter=quarter)
    fem.check_jacobians(m['coords'], m['conn'])
    x, y, z = m['coords'].T
    r = np.hypot(x, y)
    assert m['n_z'] == round(mesh_v05.LENGTH_MM * radial / mesh_v05.RADIUS_MM)
    assert np.all(z[m['nsets']['impact_face']] == 0.0)
    assert np.allclose(z[m['nsets']['rear_face']], mesh_v05.LENGTH_MM, rtol=1e-14)
    assert np.allclose(r[m['nsets']['lateral']], mesh_v05.RADIUS_MM, rtol=1e-12)
    assert r.max() == pytest.approx(mesh_v05.RADIUS_MM, rel=1e-14)
    assert len(m['nsets']['axis']) == m['n_z'] + 1
    assert len(np.unique(m['conn'])) == len(m['coords'])
    per_layer = len(m['coords']) // (m['n_z'] + 1)
    assert len(m['nsets']['impact_face']) == len(m['nsets']['rear_face']) == per_layer
    if quarter:
        assert x.min() == 0.0 and y.min() == 0.0
        assert np.all(x[m['nsets']['sym_x']] == 0.0) and np.all(y[m['nsets']['sym_y']] == 0.0)
    else:
        assert 'sym_x' not in m['nsets'] and x.min() == pytest.approx(-mesh_v05.RADIUS_MM, rel=1e-14)


def test_mesh_volume_converges_and_full_is_four_quarters():
    exact = math.pi * mesh_v05.RADIUS_MM ** 2 * mesh_v05.LENGTH_MM
    errs = []
    for n in (8, 16):
        q, f = mesh_v05.cylinder(n), mesh_v05.cylinder(n, quarter=False)
        vq, vf = fem.volume(q['coords'], q['conn']), fem.volume(f['coords'], f['conn'])
        assert vf == pytest.approx(4 * vq, rel=1e-12)
        assert len(f['conn']) == 4 * len(q['conn'])
        errs.append(1 - vf / exact)
    # Polygonal circle with 2 N chords per quarter: deficit 1 - sin(t)/t, t = pi / (2 N).
    for n, e in zip((8, 16), errs):
        t = math.pi / (4 * n)
        assert e == pytest.approx(1 - math.sin(2 * t) / (2 * t), rel=1e-9)


def test_mesh_inp_round_trip(tmp_path):
    m = mesh_v05.cylinder(4)
    r = io.read_inp(mesh_v05.write_inp(tmp_path / 'c.inp', m))
    assert np.array_equal(r.coords, m['coords']) and np.array_equal(r.conn, m['conn'])
    for k in mesh_v05.QUARTER_SETS:
        assert np.array_equal(np.sort(r.nsets[k]), m['nsets'][k]), k
    assert list(r.elsets) == ['0'] and np.array_equal(r.elsets['0'], np.arange(len(m['conn'])))


def test_mesh_rejects_bad_input():
    with pytest.raises(ValueError):
        mesh_v05.cylinder(1)
    with pytest.raises(ValueError):
        mesh_v05.cylinder(4, radius=0.0)


# Deck -------------------------------------------------------------------------------------------

def test_shipped_deck_matches_case():
    d = io.read_yaml(FEM / 'inputs' / 'V05.yaml')
    dv = v05.deck_values(d)
    assert dv['speed'] == dv['ramp_speed'] == PAR['speed_m_s']
    assert dv['T0'] == PAR['initial_T_K'] and dv['ramp_s'] in PAR['ramp_s'] and dv['after_ramp'] == 'contact'
    assert d['mesh']['scale_factor'] == 1e-3 and d['solver']['time']['total'] == PAR['first_stop_s']
    assert d['output']['format'] == 'npz' and d['output']['mode'] == 'time_interval'
    assert {b['region'] for b in d['boundary_conditions']['dirichlet']} == {'impact_face', 'sym_x', 'sym_y'}


@pytest.mark.parametrize('quarter', [True, False])
def test_build_deck_applies_variant(tmp_path, quarter):
    d, m = run_v05.build_deck(FEM, tmp_path, 4, ramp=2.5e-7, total=3e-5, interval=1e-6, cfl=0.5, quarter=quarter)
    assert run_v05.wall_bc(d)['value']['t_end'] == 2.5e-7
    assert d['solver']['time']['total'] == 3e-5 and d['solver']['time']['cfl_factor'] == 0.5
    assert d['output']['time_interval'] == 1e-6 and d['output']['directory'] == str((tmp_path / 'results').resolve())
    regions = {b['region'] for b in d['boundary_conditions']['dirichlet']}
    assert regions == ({'impact_face', 'sym_x', 'sym_y'} if quarter else {'impact_face'})
    mesh = io.read_inp(d['mesh']['file'])
    assert len(mesh.conn) == len(m['conn']) and regions <= set(mesh.nsets)
    # The shipped deck itself is not changed by a variant.
    assert run_v05.wall_bc(io.read_yaml(FEM / 'inputs' / 'V05.yaml'))['value']['t_end'] == 5e-7


# Probe arithmetic ----------------------------------------------------------------------------------

def test_wall_work_of_a_rigid_body_stop():
    """A rigid body of mass M slowed from V to 0 by the wall: work -M V^2 / 2, exact for any sampling
    of a velocity linear between samples; samples after the ramp add nothing."""
    M, V, ramp = 2.0, -210.0, 5e-7
    w = run_v05.WallWork(ramp)
    t = np.concatenate([np.linspace(0.0, ramp, 13), [6e-7, 8e-7]])
    v = np.interp(t, [0.0, ramp], [V, 0.0])
    for ti, vi in zip(t, v):
        total = w.add(ti, M * vi, vi)
    assert total == pytest.approx(-0.5 * M * V ** 2, rel=1e-12)
    w.add(9e-7, M * 50.0, 50.0)
    assert w.total == pytest.approx(-0.5 * M * V ** 2, rel=1e-12)


def test_plastic_work_and_gauss_volumes():
    m = mesh_v05.cylinder(4)
    X = m['coords'] * 1e-3
    vol = run_v05.gauss_volumes(X, m['conn'])
    assert vol.shape == (len(m['conn']), 8) and vol.sum() == pytest.approx(fem.volume(X, m['conn']), rel=1e-12)
    T = np.full(vol.shape, 308.0)
    wp = run_v05.plastic_work(T, 298.0, 8960.0, 385.0, 0.9, vol)
    assert wp == pytest.approx(8960.0 * 385.0 * 10.0 / 0.9 * vol.sum(), rel=1e-12)
    assert math.isnan(run_v05.plastic_work(T, 298.0, 8960.0, 385.0, 0.0, vol))


def test_material_inputs_and_step_estimate():
    mat = run_v05.material_inputs(io.read_yaml(FEM / 'inputs' / 'V05.yaml'))
    assert mat == dict(rho=8960.0, cp=385.0, beta=0.9, T0=298.0)
    assert run_v05.step_estimate([], 1.25) == 'assembled'
    assert run_v05.step_estimate([], math.inf) == 'not measured'
    line = 'WARNING: ExplicitDynamicStrategy: the largest frequency of the mesh could not be estimated; ...'
    assert run_v05.step_estimate([line], 1.25) == 'fallback'


def test_step_log_keeps_step_lines_only():
    h = run_v05.StepLog()
    log = logging.getLogger('tifem.test_v05')
    log.addHandler(h)
    log.setLevel(logging.INFO)
    try:
        log.warning('ExplicitDynamicStrategy: the largest frequency of the mesh could not be estimated; x')
        log.info('something else')
    finally:
        log.removeHandler(h)
    assert len(h.lines) == 1 and h.lines[0].startswith('WARNING: ')


# Synthetic runs -------------------------------------------------------------------------------------

def mushroom(X, c=C_LEN, a=A_RAD):
    """Displacement of the synthetic final shape: z -> c z, radius scaled by 1 + a (1 - z / L0)."""
    f = 1 + a * (1 - X[:, 2] / L0)
    x = np.column_stack([X[:, 0] * f, X[:, 1] * f, c * X[:, 2]])
    return x - X


def build_run(tmp, radial=4, ramp=5e-7, total=1e-4, completed=True, probe_end=None, c=C_LEN, a=A_RAD,
              settle=True, edit=None, volumetric='standard', fbar_jbar=None, stress=None, info_edit=None):
    """Run folder with the deck of run_v05.build_deck, a step at 5 us and one at the total time,
    probes.csv and probe.json. The probe length and largest radius reach their final values 20 us
    before the end when `settle`, otherwise they still change at the end. `stress(ne)` gives the
    Gauss-point stress (default zero); `info_edit(info)` changes probe.json before it is written."""
    run = tmp / (f'cpu-synthetic-r{radial}-{ramp:g}' + ('-fbar' if volumetric == 'fbar' else ''))
    run.mkdir(parents=True)
    d, m = run_v05.build_deck(FEM, run, radial, ramp=ramp, total=total, volumetric=volumetric, fbar_jbar=fbar_jbar)
    if edit is not None:
        edit(d)
    (run / 'resolved.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    X = m['coords'] * 1e-3
    ne = len(m['conn'])
    u = mushroom(X, c, a)
    fields = dict(displacement=u, velocity=np.zeros_like(u),
                  stress=np.zeros((ne, 8, 6)) if stress is None else stress(ne),
                  peeq=np.full((ne, 8), 0.5), temperature=np.full((ne, 8), 350.0))
    io.write_npz_step(run / 'results', 100, 5e-6, 1e-8, dict(fields, displacement=0.1 * u))
    io.write_npz_step(run / 'results', 200, total, 1e-8, fields)
    t_end = total if probe_end is None else probe_end
    t = np.linspace(0.0, t_end, 201)
    L_f, R_f = c * L0, R0 * (1 + a)
    k = np.clip(t / (t_end - (2e-5 if settle else 0.0)), 0.0, 1.0)
    ke0 = 50.0
    rows = []
    for i, ti in enumerate(t):
        rows.append((i, i, float(ti), math.nan if i == 0 else 1e-8, L0 + k[i] * (L_f - L0), -5e-5, 0.0,
                     R0 + k[i] * (R_f - R0), R0 + k[i] * (R_f - R0), 0.0, 0.0, 0.0, ke0 * (1 - 0.9 * k[i]),
                     -1.0 if ti >= ramp else -1.0 * ti / ramp, 40.0 * k[i], 298.0, 298.0 + 52.0 * k[i],
                     0.5 * k[i], -1 if ti < ramp else 0))
    run_v05.write_probes(run / 'probes.csv', rows)
    mode, jbar = v05.volumetric_of(d)
    info = dict(completed=completed, radial_elements=radial, ramp_s=ramp, total_s=total, cfl_factor=0.6,
                model='quarter', volumetric=mode, fbar_jbar=jbar, backend='cpu',
                stable_step_estimate='assembled', stable_courant_start=1.25, courant_used=0.6)
    if info_edit is not None:
        info_edit(info)
    (run / 'probe.json').write_text(json.dumps(info))
    return run


def by_quantity(out):
    return {r['quantity']: r for r in out['metrics']}


def test_extract_final_shape_with_the_contour_held(tmp_path):
    out = v05.extract(build_run(tmp_path), CASE)
    rows = by_quantity(out)
    assert rows['final_length']['observed'] == pytest.approx(C_LEN * L0, rel=1e-12)
    assert rows['max_diameter']['observed'] == pytest.approx(2 * R0 * (1 + A_RAD), rel=1e-12)
    for q in ('final_length', 'max_diameter', 'profile_L2'):
        assert rows[q]['note'].startswith('blocked: measured contour not frozen') and rows[q]['within_limit'] is None
    assert rows['length_ratio']['observed'] == pytest.approx(C_LEN, rel=1e-12)
    assert rows['face_rim_radius']['observed'] == pytest.approx(R0 * (1 + A_RAD), rel=1e-12)
    assert rows['profile_asymmetry']['observed'] < 1e-12
    for q in ('final_length_change', 'max_diameter_change'):
        assert rows[q]['observed'] == pytest.approx(0.0, abs=1e-12) and rows[q]['within_limit'] is True
    assert rows['initial_gp_temperature']['observed'] == [298.0, 298.0] and rows['initial_gp_temperature']['error'] == 0
    assert rows['max_gp_temperature']['observed'] == 350.0 and rows['max_peeq']['observed'] == 0.5
    assert rows['wall_work_ramp_share']['observed'] == pytest.approx(-1.0 / 50.0, rel=1e-12)
    assert rows['kinetic_energy_share']['observed'] == pytest.approx(0.1, rel=1e-12)
    assert rows['plastic_work_share']['observed'] == pytest.approx(0.8, rel=1e-12)
    assert rows['energy_remainder_share']['observed'] == pytest.approx((50 - 1 - 5 - 40) / 50, rel=1e-12)
    prof = out['series']['profile']
    assert prof[0]['xi'] == 0.0 and prof[-1]['xi'] == pytest.approx(1.0, rel=1e-12)
    xi = np.array([p['xi'] for p in prof])
    assert np.allclose([p['r_over_R0'] for p in prof], 1 + A_RAD * (1 - xi), rtol=1e-12)
    assert not out['warnings']


def write_contour(path, scale=1.0, meta=True):
    xi = np.linspace(0.0, 1.0, 21)
    lines = ['# synthetic contour, mm']
    if meta:
        lines += [f'# final_length_mm: {C_LEN * L0 * 1e3!r}', f'# max_diameter_mm: {2 * R0 * (1 + A_RAD) * 1e3!r}']
    lines.append('z_mm,r_mm')
    lines += [f'{float(x * C_LEN * L0 * 1e3)!r},{float(scale * R0 * (1 + A_RAD * (1 - x)) * 1e3)!r}' for x in xi]
    path.write_text('\n'.join(lines) + '\n')
    return path


def test_extract_with_a_measured_contour(tmp_path):
    run = build_run(tmp_path)
    rows = by_quantity(v05.extract(run, CASE, contour=write_contour(tmp_path / 'same.csv')))
    for q in ('final_length', 'max_diameter', 'profile_L2'):
        assert rows[q]['error'] == pytest.approx(0.0, abs=1e-9) and rows[q]['within_limit'] is True
    # Radii 2 % larger in the contour: the profile error is 100 * 0.02 / 1.02 in L2 over the points.
    rows = by_quantity(v05.extract(run, CASE, contour=write_contour(tmp_path / 'big.csv', scale=1.02, meta=False)))
    assert rows['profile_L2']['error'] == pytest.approx(100 * 0.02 / 1.02, rel=1e-9)
    assert rows['max_diameter']['error'] == pytest.approx(100 * 0.02 / 1.02, rel=1e-9)
    assert rows['final_length']['error'] == pytest.approx(0.0, abs=1e-9)


def test_read_contour_needs_columns(tmp_path):
    p = tmp_path / 'bad.csv'
    p.write_text('z,r\n0,1\n1,2\n')
    with pytest.raises(ValueError, match='z_mm and r_mm'):
        v05.read_contour(p)


def test_extract_reports_unsettled_dimensions(tmp_path):
    rows = by_quantity(v05.extract(build_run(tmp_path, settle=False), CASE))
    # Length falls linearly from L0 to c L0 over the whole 100 us trace; window 10 us.
    want = 100 * (L0 - C_LEN * L0) * 0.1 / (C_LEN * L0)
    assert rows['final_length_change']['observed'] == pytest.approx(want, rel=1e-9)
    assert rows['final_length_change']['within_limit'] is False


def test_extract_refuses_incomplete_runs(tmp_path):
    with pytest.raises(ValueError, match='did not complete'):
        v05.extract(build_run(tmp_path / 'a', completed=False), CASE)
    with pytest.raises(ValueError, match='probe trace ends'):
        v05.extract(build_run(tmp_path / 'b', probe_end=5e-5), CASE)


def test_extract_refuses_a_deck_off_the_case(tmp_path):
    def edit(d):
        d['boundary_conditions']['initial_velocity'][0]['value'] = -200.0
    with pytest.raises(ValueError, match='speed_m_s'):
        v05.extract(build_run(tmp_path, edit=edit), CASE)


def test_evaluate_writes_records(tmp_path):
    run = build_run(tmp_path)
    evaluate.main(['V05', str(run)])
    man = json.loads((run / 'manifest.json').read_text())
    assert man['case_id'] == 'V05' and man['status'] == 'NOT_RUN'
    assert {'DEV-100', 'DEV-101'} <= set(man['deviation_ids'])
    assert v05.FBAR_DEV not in man['deviation_ids']
    assert (run / 'series_profile.csv').exists() and (run / 'series_history.csv').exists()
    with pytest.raises(SystemExit):
        evaluate.main(['V07', str(run), '--contour', str(tmp_path / 'x.csv')])


def test_compare_ramp_sensitivity(tmp_path):
    a = build_run(tmp_path / 'a', ramp=5e-7, c=0.700)
    b = build_run(tmp_path / 'b', ramp=2.5e-7, c=0.707)
    res = compare_v05.compare(a, b)
    assert res['differs_in'] == ['ramp_s']
    assert res['length_difference_pct'] == pytest.approx(100 * 0.007 / 0.707, rel=1e-9)
    assert res['ramp_sensitivity_pct'] == pytest.approx(100 * 0.007 / 0.707, rel=1e-9)
    assert res['within_limit'] is True
    c = build_run(tmp_path / 'c', radial=6, ramp=5e-7)
    assert 'ramp_sensitivity_pct' not in compare_v05.compare(c, a)


# Volumetric treatment: plain HEX8 against F-bar ---------------------------------------------------

def volumetric_section(d):
    for k in v05.VOLUMETRIC_SECTION:
        d = d[k]
    return d


def without_run_paths(d):
    """Deck without the volumetric keys and the paths that name the run folder."""
    d = copy.deepcopy(d)
    sec = volumetric_section(d)
    sec.pop('volumetric', None)
    sec.pop('fbar_jbar', None)
    d['mesh']['file'] = d['output']['directory'] = None
    return d


def test_build_deck_plain_by_default_and_fbar_on_request(tmp_path):
    shipped = io.read_yaml(FEM / 'inputs' / 'V05.yaml')
    assert v05.volumetric_of(shipped) == ('standard', None)
    for name in ('p', 'f', 'v'):
        (tmp_path / name).mkdir()
    plain, _ = run_v05.build_deck(FEM, tmp_path / 'p', 4)
    sec = volumetric_section(plain)
    assert 'volumetric' not in sec and 'fbar_jbar' not in sec
    assert v05.volumetric_of(plain) == ('standard', None)
    fbar, _ = run_v05.build_deck(FEM, tmp_path / 'f', 4, volumetric='fbar')
    assert volumetric_section(fbar)['volumetric'] == 'fbar' and volumetric_section(fbar)['fbar_jbar'] == 'centroid'
    assert v05.volumetric_of(fbar) == ('fbar', 'centroid')
    avg, _ = run_v05.build_deck(FEM, tmp_path / 'v', 4, volumetric='fbar', fbar_jbar='volume_average')
    assert v05.volumetric_of(avg) == ('fbar', 'volume_average')
    # Same mesh, ramp and everything else: only the two volumetric keys differ.
    assert without_run_paths(fbar) == without_run_paths(plain) == without_run_paths(avg)
    assert v05.variant_label('standard') == 'plain' and v05.variant_label('fbar', 'centroid') == 'fbar-centroid'
    assert v05.variant_label('fbar') == 'fbar'


@pytest.mark.parametrize('mode, jbar', [('bbar', None), ('standard', 'centroid'), ('fbar', 'nodal')])
def test_build_deck_rejects_bad_volumetric(tmp_path, mode, jbar):
    with pytest.raises(ValueError):
        run_v05.build_deck(FEM, tmp_path, 4, volumetric=mode, fbar_jbar=jbar)


def test_volumetric_of_rejects_unknown_values():
    d = io.read_yaml(FEM / 'inputs' / 'V05.yaml')
    volumetric_section(d)['volumetric'] = 'bbar'
    with pytest.raises(ValueError, match='bbar'):
        v05.volumetric_of(d)
    volumetric_section(d).update(volumetric='fbar', fbar_jbar='nodal')
    with pytest.raises(ValueError, match='nodal'):
        v05.volumetric_of(d)


def test_driver_refuses_jbar_without_fbar(tmp_path):
    for argv in (['--fbar-jbar', 'centroid'], ['--volumetric', 'bbar']):
        with pytest.raises(SystemExit) as e:
            run_v05.main(argv + ['--root', str(tmp_path)])
        assert e.value.code == 2
    assert not (tmp_path / 'runs').exists()


class Vol(enum.Enum):
    STANDARD = 'standard'
    FBAR = 'fbar'


@dataclasses.dataclass
class MeshCfg:
    element_type: str = 'hex8'
    volumetric: object = Vol.STANDARD
    fbar_jbar: object = None


class Dumped:
    """Stands for a pydantic model: the walker reads model_dump()."""

    def __init__(self, tree):
        self._tree = tree

    def model_dump(self):
        return copy.deepcopy(self._tree)


def test_check_volumetric_on_loaded_configurations():
    cfg = Dumped({'mesh': {'volumetric': 'fbar', 'fbar_jbar': 'centroid'},
                  'materials': [{'type': 'JohnsonCook'}], 'physics': {'mechanics': {'formulation': 'total_lagrangian'}}})
    assert run_v05.check_volumetric(cfg, 'fbar', 'centroid') == {'mesh.volumetric': 'fbar',
                                                                 'mesh.fbar_jbar': 'centroid'}
    with pytest.raises(ValueError, match='fbar_jbar volume_average'):
        run_v05.check_volumetric(cfg, 'fbar', 'volume_average')
    with pytest.raises(ValueError, match='not standard'):
        run_v05.check_volumetric(cfg, 'standard')
    # Key dropped by the loader: the solver keeps its default and the F-bar run is refused.
    plain = types.SimpleNamespace(mesh=MeshCfg(), materials=[types.SimpleNamespace(type='JohnsonCook')], _cache={})
    plain.myself = plain
    assert run_v05.check_volumetric(plain, 'standard') == {'mesh.volumetric': 'standard', 'mesh.fbar_jbar': None}
    with pytest.raises(ValueError, match='does not carry volumetric fbar'):
        run_v05.check_volumetric(plain, 'fbar', 'centroid')
    fbar = types.SimpleNamespace(mesh=MeshCfg(volumetric=Vol.FBAR, fbar_jbar='volume_average'))
    assert run_v05.check_volumetric(fbar, 'fbar', 'volume_average')['mesh.volumetric'] == 'fbar'
    # No volumetric field at all: a plain deck is not contradicted, an F-bar deck is refused.
    bare = types.SimpleNamespace(mesh=types.SimpleNamespace(element_type='hex8'))
    assert run_v05.check_volumetric(bare, 'standard') == {}
    with pytest.raises(ValueError, match='none'):
        run_v05.check_volumetric(bare, 'fbar', 'centroid')


def test_volumetric_log_keeps_fbar_lines_only():
    h = run_v05.StepLog(run_v05.VOLUMETRIC_LOG_KEYS)
    log = logging.getLogger('tifem.test_v05_fbar')
    log.addHandler(h)
    log.setLevel(logging.INFO)
    try:
        log.info('ExplicitDynamicStrategy: HEX8 F-bar with centroid J-bar')
        log.info('ExplicitDynamicStrategy: element shapes changed by a factor 2.1')
    finally:
        log.removeHandler(h)
    assert h.lines == ['INFO: ExplicitDynamicStrategy: HEX8 F-bar with centroid J-bar']


def checkerboard(ne, amplitude=50e6):
    """Uniaxial 100 MPa in z plus a hydrostatic part alternating +-amplitude over the points: the
    in-element pressure range over the von Mises stress is 2 amplitude / 100 MPa everywhere."""
    s = np.zeros((ne, 8, 6))
    s[:, :, 0:3] = (amplitude * np.array([1.0, -1.0] * 4))[None, :, None]
    s[:, :, 2] += 100e6
    return s


def test_extract_labels_plain_and_fbar(tmp_path):
    plain = v05.extract(build_run(tmp_path / 'p'), CASE)
    assert plain['volumetric'] == dict(mode='standard', fbar_jbar=None, label='plain')
    assert plain['variant'] == 'quarter, plain' and {r['variant'] for r in plain['metrics']} == {'plain'}
    assert plain['deviation_ids'] == []
    fbar = v05.extract(build_run(tmp_path / 'f', volumetric='fbar', fbar_jbar='volume_average'), CASE)
    assert fbar['volumetric'] == dict(mode='fbar', fbar_jbar='volume_average', label='fbar-volume_average')
    assert {r['variant'] for r in fbar['metrics']} == {'fbar-volume_average'}
    assert fbar['deviation_ids'] == [v05.FBAR_DEV]
    assert by_quantity(fbar)['pressure_oscillation_p95']['note'].endswith('F-bar (volume_average J-bar)')
    assert by_quantity(plain)['pressure_oscillation_p95']['note'].endswith('plain fully integrated HEX8')
    assert not fbar['warnings']
    # The figures of the synthetic shape do not depend on the label.
    for q in ('final_length', 'max_diameter', 'length_ratio', 'plastic_work_share'):
        assert by_quantity(fbar)[q]['observed'] == by_quantity(plain)[q]['observed']


def test_extract_warns_when_fbar_keeps_the_checkerboard(tmp_path):
    plain = v05.extract(build_run(tmp_path / 'p', stress=checkerboard), CASE)
    assert by_quantity(plain)['pressure_oscillation_p95']['observed'] == pytest.approx(1.0, rel=1e-12)
    assert not plain['warnings']
    fbar = v05.extract(build_run(tmp_path / 'f', volumetric='fbar', stress=checkerboard), CASE)
    assert len(fbar['warnings']) == 1 and 'check that the solver applied F-bar' in fbar['warnings'][0]
    flat = v05.extract(build_run(tmp_path / 'g', volumetric='fbar', stress=lambda ne: checkerboard(ne, 0.0)), CASE)
    assert by_quantity(flat)['pressure_oscillation_p95']['observed'] == pytest.approx(0.0, abs=1e-12)
    assert not flat['warnings']


def test_extract_refuses_a_volumetric_record_off_the_deck(tmp_path):
    def edit(info):
        info.update(volumetric='fbar', fbar_jbar='centroid')
    with pytest.raises(ValueError, match='probe.json records volumetric'):
        v05.extract(build_run(tmp_path, info_edit=edit), CASE)


def test_runs_recorded_before_the_option_are_plain(tmp_path):
    def edit(info):
        del info['volumetric'], info['fbar_jbar']
    run = build_run(tmp_path / 'old', info_edit=edit)
    assert v05.extract(run, CASE)['volumetric']['label'] == 'plain'
    new = build_run(tmp_path / 'new', ramp=2.5e-7, c=0.707)
    assert compare_v05.compare(run, new)['differs_in'] == ['ramp_s']


def test_evaluate_cites_the_fbar_deviation(tmp_path):
    assert f'| {v05.FBAR_DEV} |' in (FEM / 'DEVIATIONS.md').read_text()
    run = build_run(tmp_path, volumetric='fbar')
    evaluate.main(['V05', str(run)])
    man = json.loads((run / 'manifest.json').read_text())
    assert v05.FBAR_DEV in man['deviation_ids'] and {'DEV-100', 'DEV-101'} <= set(man['deviation_ids'])
    with open(run / 'metrics.csv', newline='') as f:
        rows = list(csv.DictReader(f))
    assert rows and {r['variant'] for r in rows if r['variant'] != 'history'} == {'fbar-centroid'}


def test_compare_plain_against_fbar(tmp_path):
    plain = build_run(tmp_path / 'p', c=0.700, a=0.60)
    fbar = build_run(tmp_path / 'f', volumetric='fbar', c=0.690, a=0.62)
    res = compare_v05.compare(plain, fbar)
    assert res['differs_in'] == ['fbar_jbar', 'volumetric']
    assert (res['label_a'], res['label_b']) == ('plain', 'fbar-centroid')
    assert res['volumetric_reference'] == 'b'
    d_len, d_dia = 100 * 0.010 / 0.690, 100 * 0.02 / 1.62
    assert res['volumetric_length_difference_pct'] == pytest.approx(d_len, rel=1e-9)
    assert res['volumetric_diameter_difference_pct'] == pytest.approx(d_dia, rel=1e-9)
    assert res['volumetric_effect_pct'] == pytest.approx(max(d_len, d_dia), rel=1e-9)
    assert res['volumetric_profile_difference_pct'] > 0
    assert 'ramp_sensitivity_pct' not in res and res['pressure_oscillation_p95_a'] is None
    assert res['builds_differ'] == []
    newer = build_run(tmp_path / 'n', volumetric='fbar', c=0.690, a=0.62,
                      info_edit=lambda info: info.update(numerixweave_commit='abc'))
    res_n = compare_v05.compare(plain, newer)
    assert res_n['builds_differ'] == ['numerixweave_commit'] and 'volumetric_effect_pct' in res_n
    # Either order: the differences are taken against the F-bar run.
    rev = compare_v05.compare(fbar, plain)
    assert rev['volumetric_reference'] == 'a'
    for k in ('volumetric_length_difference_pct', 'volumetric_diameter_difference_pct',
              'volumetric_profile_difference_pct', 'volumetric_effect_pct'):
        assert rev[k] == pytest.approx(res[k], rel=1e-12), k
    # Two F-bar runs that differ in the ramp give the ramp sensitivity; another mesh gives no
    # volumetric rows.
    short = build_run(tmp_path / 's', volumetric='fbar', ramp=2.5e-7, c=0.693, a=0.62)
    assert compare_v05.compare(fbar, short)['differs_in'] == ['ramp_s']
    other = build_run(tmp_path / 'o', radial=6, volumetric='fbar')
    res = compare_v05.compare(plain, other)
    assert 'radial_elements' in res['differs_in'] and 'volumetric_effect_pct' not in res
