"""V08 quarter-ring mesh, driver helpers, extractor and pair comparison on synthetic run folders. No
solver is involved: probe traces are hand-built ramps and the damage fields are closed-form
functions of the reference position."""
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

import evaluate
import mesh_v08
import run_v08
from synth import FEM, case, deck, make_run
from vvlib import fem, io, v08

CASE = case('V08')
PAR = CASE['parameters']
ACC = CASE['proposed_acceptance']
NR, NT = 3, 8
TOTAL = 4.0e-7
INTERVAL = 1.0e-7


def small_mesh(tmp, nz=1, height=1e-4):
    m = mesh_v08.ring(NR, NT, nz, height)
    return m, mesh_v08.write_inp(tmp / 'ring.inp', m)


# Mesh -------------------------------------------------------------------------------------------

@pytest.mark.parametrize('h, nz, height, counts', [
    (25e-6, 1, None, (30, 158, 1, 25e-6)), (5e-6, 1, None, (150, 786, 1, 5e-6)),
    (10e-6, None, 1e-3, (75, 393, 100, 1e-3))])
def test_ring_counts_match_demo_table(h, nz, height, counts):
    got = mesh_v08.ring_counts(h, nz, height)
    assert got[:3] == counts[:3] and got[3] == pytest.approx(counts[3], rel=1e-12)


def test_ring_round_trip_sets_and_volume(tmp_path):
    m, path = small_mesh(tmp_path, nz=2, height=2e-4)
    r = io.read_inp(path)
    assert np.array_equal(r.coords, m['coords']) and np.array_equal(r.conn, m['conn'])
    for k in mesh_v08.NODE_SETS:
        assert np.array_equal(np.sort(r.nsets[k]), m['nsets'][k]), k
    assert list(r.elsets) == ['0'] and len(r.elsets['0']) == NR * NT * 2
    fem.check_jacobians(r.coords, r.conn)
    rad = np.hypot(r.coords[:, 0], r.coords[:, 1])
    assert np.allclose(rad[r.nsets['inner']], mesh_v08.R_INNER) and np.allclose(rad[r.nsets['outer']], mesh_v08.R_OUTER)
    assert np.all(r.coords[r.nsets['sym_x'], 0] == 0.0) and np.all(r.coords[r.nsets['sym_y'], 1] == 0.0)
    # Chordal quarter ring: area of NT trapezoids between the two polygons.
    chord = NT * 0.5 * np.sin(0.5 * np.pi / NT) * (mesh_v08.R_OUTER ** 2 - mesh_v08.R_INNER ** 2)
    assert fem.volume(r.coords, r.conn) == pytest.approx(chord * 2e-4, rel=1e-12)
    assert v08.element_volumes(r.coords, r.conn, chunk=7).sum() == pytest.approx(chord * 2e-4, rel=1e-12)


def test_probe_nodes_are_seeded_outer_mid_plane():
    m = mesh_v08.ring(*mesh_v08.ring_counts(125e-6, None, 1e-3))
    a = run_v08.probe_nodes(m['coords'], m['nsets']['outer'])
    assert np.array_equal(a, run_v08.probe_nodes(m['coords'], m['nsets']['outer'])) and len(a) == 5
    assert set(a) <= set(m['nsets']['outer'])
    z = m['coords'][a, 2]
    assert np.allclose(z, z[0]) and abs(z[0] - 0.5e-3) <= 0.5 * 1e-3 / m['n_z']


def test_mapped_yield_field_is_shared_by_meshes():
    w, seed, cell = 0.2, 20230105, 150e-6
    coarse = mesh_v08.ring(*mesh_v08.ring_counts(100e-6, 1, None))
    fine = mesh_v08.ring(*mesh_v08.ring_counts(25e-6, 1, None))
    yc, grid = run_v08.mapped_yield_field(coarse['coords'], coarse['conn'], cell, seed, w, coarse['height'])
    yf, _ = run_v08.mapped_yield_field(fine['coords'], fine['conn'], cell, seed, w, fine['height'])
    assert grid[0] == grid[1] == math.ceil(2.5e-3 / cell)
    assert yc.min() >= 1 - w and yc.max() <= 1 + w and yf.min() >= 1 - w and yf.max() <= 1 + w
    # Elements of either mesh whose centroids fall in the same cell carry the same value.
    def cells(m):
        c = m['coords'][m['conn']].mean(axis=1)
        return [tuple(x) for x in np.floor(c[:, :2] / cell).astype(int)]
    lookup = dict(zip(cells(coarse), yc))
    hits = [(lookup[k], v) for k, v in zip(cells(fine), yf) if k in lookup]
    assert len(hits) > 100 and all(a == b for a, b in hits)
    y2, _ = run_v08.mapped_yield_field(coarse['coords'], coarse['conn'], cell, seed + 1, w, coarse['height'])
    assert not np.array_equal(yc, y2)


def test_build_deck_applies_variant_only(tmp_path):
    d, m = run_v08.build_deck(FEM, tmp_path, 'subcycled', 125e-6, 2.5e-4, None, 20230106, 0.4, 1e-7, 2e-8)
    ref = deck('V08_subcycled')
    assert d['mesh']['file'] == str((tmp_path / 'mesh.inp').resolve()) and (tmp_path / 'mesh.inp').exists()
    assert d['output']['format'] == 'npz' and d['output']['time_interval'] == 2e-8
    assert d['solver']['time']['cfl_factor'] == 0.4 and d['solver']['time']['total'] == 1e-7
    assert d['materials'][0]['yield_scatter_seed'] == 20230106 and m['n_z'] == 2
    for k in ('physics', 'boundary_conditions'):
        assert d[k] == ref[k]
    with pytest.raises(ValueError):
        run_v08.build_deck(FEM, tmp_path / 'q', 'quick', 125e-6, 1e-3, None, None, None, None, None)


def test_stable_step_record_reads_fallback():
    assert run_v08.stable_step_record('x', False)['initial_mesh'] == 'assembled mesh estimate'
    rec = run_v08.stable_step_record('W: ExplicitDynamicStrategy: the ' + run_v08.FALLBACK_TEXT + '; ...', True)
    assert rec['fallback_logged'] and rec['initial_mesh'].startswith('single free element')


# Decks against the case -------------------------------------------------------------------------

@pytest.mark.parametrize('name', ['V08_quick', 'V08_3d', 'V08_subcycled'])
def test_decks_carry_case_parameters(name):
    inp = v08.deck_inputs(deck(name))
    assert inp['p1'] == PAR['pressure_Pa'][0] and inp['p2'] == PAR['pressure_Pa'][1]
    assert inp['spall']['ell'] == PAR['lengths_m'][0] and inp['shear']['ell'] == PAR['lengths_m'][1]
    assert inp['seed'] == PAR['seeds'][0] and inp['halfwidth'] == 0.2
    if name != 'V08_quick':
        assert inp['total'] == PAR['mechanical_end_3d_s'] and inp['erosion']
    assert inp['subcycling'] == (name == 'V08_subcycled')
    if inp['subcycling']:
        assert inp['max_substeps'] == PAR['subcycle_cap']


def test_3d_decks_differ_only_in_subcycling():
    a, b = deck('V08_3d'), deck('V08_subcycled')
    b['solver']['time'].pop('damage_subcycling')
    for d in (a, b):
        d.pop('name')
        d['output'].pop('directory')
    assert a == b


def test_case_lists_the_decks():
    assert CASE['solver_inputs'] == ['inputs/V08_quick.yaml', 'inputs/V08_3d.yaml', 'inputs/V08_subcycled.yaml']
    assert evaluate.CASES['V08'] is v08


# Pieces of the extraction -----------------------------------------------------------------------

def box(n=2, L=1e-3):
    """n^3 cube of HEX8 elements of edge L / n in C3D8 order."""
    g = np.linspace(0, L, n + 1)
    coords = np.array([[x, y, z] for z in g for y in g for x in g])
    nid = lambda i, j, k: i + (n + 1) * (j + (n + 1) * k)  # noqa: E731
    conn = np.array([[nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
                      nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)]
                     for k in range(n) for j in range(n) for i in range(n)])
    return coords, conn


@pytest.mark.parametrize('xi', [0.0, 2.0])
def test_crack_energy_exact_for_linear_damage(xi):
    L, Gc, ell, ca = 1e-3, 1000.0, 1e-5, 2.0
    coords, conn = box(3, L)
    a, b = 0.2, 0.5 / L
    d = a + b * coords[:, 0]
    # integral over the cube of xi d + (1 - xi) d^2 with d = a + b x, plus ell^2 b^2 times the volume.
    int_d = L ** 2 * (a * L + b * L ** 2 / 2)
    int_d2 = L ** 2 * (a * a * L + a * b * L ** 2 + b * b * L ** 3 / 3)
    want = Gc / ca * ((xi * int_d + (1 - xi) * int_d2) / ell + ell * b * b * L ** 3)
    assert v08.crack_energy(coords, conn, d, Gc, ell, ca, xi, chunk=5) == pytest.approx(want, rel=1e-12)


def test_components_and_fragments():
    pairs = np.array([[0, 1], [1, 2], [3, 4]])
    assert list(v08.components(6, pairs)) == [0, 0, 0, 3, 3, 5]
    m = mesh_v08.ring(4, 20, 1, 1e-4)
    mesh = io.Mesh(np.arange(len(m['coords'])) + 1, m['coords'], np.arange(len(m['conn'])) + 1, m['conn'],
                   m['nsets'], m['elsets'])
    d = np.zeros(len(m['coords']))
    assert v08.fragments(mesh, d, min_elements=1)['n_fragments'] == 1
    # A fully damaged radial line of nodes at theta index 10 cuts the quarter in two.
    j = (np.arange(len(m['coords'])) // 5) % 21
    d[j == 10] = 1.0
    fr = v08.fragments(mesh, d, min_elements=1)
    assert fr['n_fragments'] == 2 and fr['n_fragments_on_symmetry'] == 2
    assert fr['largest_mass_fraction'] == pytest.approx(0.5)
    eroded = np.zeros(len(m['conn']), int)
    eroded[:4] = 1
    assert v08.fragments(mesh, d, eroded, min_elements=1)['n_live'] == len(m['conn']) - 4
    assert v08.fragments(mesh, d, min_elements=50)['n_fragments'] == 0


def probe_rows(t, v, d_t, d_s, frozen_after=None, pre=None, n_eroded=None):
    """probes.csv rows: velocity v(t) at all five probes, damage maxima d_t(t), d_s(t); probe 0
    frozen (velocity 0) after `frozen_after`; `pre` adds a kind 1 row at that time."""
    rows = []
    prev = None
    for i, ti in enumerate(t):
        vr = [float(v(ti))] * 5
        fr = [0] * 5
        if frozen_after is not None and ti > frozen_after:
            vr[0], fr[0] = 0.0, 1
        dt_, ds_ = float(d_t(ti)), float(d_s(ti))
        dec = (math.nan, math.nan) if prev is None else (prev[0] - dt_, prev[1] - ds_)
        prev = (dt_, ds_)
        ne = 0 if n_eroded is None else int(n_eroded(ti))
        rows.append([0, i, float(ti), 1e-9, 0.01 * i, i, *vr, *fr, dt_, ds_, 1 - (1 - dt_) * (1 - ds_), dt_ / 2,
                     ds_ / 2, *dec, 1.0, ne, 0, 0.0, 0.0, 0.0, 0.0, 0.0])
        if pre is not None and abs(ti - pre) < 1e-15:
            rows.append([1, i, float(ti), 1e-9, 0.01 * i, i, *[float(v(ti))] * 5, *[0] * 5, dt_, ds_,
                         1 - (1 - dt_) * (1 - ds_), dt_ / 2, ds_ / 2, 0.0, 0.0, 1.0, ne, 0, 0.0, 0.0, 0.0, 0.0, 0.0])
    return rows


def ramp(t0, t1):
    return lambda t: float(np.clip((t - t0) / (t1 - t0), 0.0, 1.0))


def build_run(tmp, name='V08_3d', vscale=1.0, onset_shift=0.0, energy_scale=1.0, seed=None, completed=True,
              steps=100, wall=10.0, frozen_after=None, pre=None, n_eroded=None, t_offset=0.0):
    tmp.mkdir(parents=True, exist_ok=True)
    m, path = small_mesh(tmp)
    r = np.hypot(m['coords'][:, 0], m['coords'][:, 1])
    s = (r - mesh_v08.R_INNER) / (mesh_v08.R_OUTER - mesh_v08.R_INNER)
    N = len(m['coords'])
    out = []
    for k in range(1, 5):
        t = INTERVAL * k + (t_offset if k < 4 else 0.0)
        a = min(1.0, energy_scale * t / TOTAL)
        out.append(io.Step(100 * k, t, 1e-9, {'displacement': np.zeros((N, 3)), 'velocity': np.zeros((N, 3)),
                                               'phi_spall': a * s, 'phi_shear': 0.5 * a * (1 - s),
                                               'eroded': np.zeros(len(m['conn']))}))

    def edit(d):
        d['solver']['time']['total'] = TOTAL
        d['output']['time_interval'] = INTERVAL
        if seed is not None:
            d['materials'][0]['yield_scatter_seed'] = seed

    run = make_run(tmp, name, out, mesh_file=path, edit=edit)
    t = np.linspace(0.0, TOTAL, 401)
    rows = probe_rows(t, lambda x: vscale * 200.0 * math.sin(math.pi * x / TOTAL),
                      ramp(1e-7 + onset_shift, 2e-7 + onset_shift), ramp(2e-7 + onset_shift, 3e-7 + onset_shift),
                      frozen_after, pre, n_eroded)
    run_v08.write_probes(run / 'probes.csv', rows)
    info = dict(completed=completed, error=None if completed else 'stopped', n_nodes=N, n_elements=len(m['conn']),
                h_m=1e-4, height_m=1e-4, yield_scatter_seed=seed or 20230105, yield_field_cell_m=None, total_s=TOTAL,
                output_interval_s=INTERVAL, solver_steps=steps, damage_sweeps=steps, solver_wall_s=wall,
                first_step_wall_s=1.0, backend='cpu', probe_nodes=[0, 1, 2, 3, 4],
                lumped_mass_total_kg=float(fem.lumped_mass(m['coords'], m['conn'], 7900.0).sum()),
                stable_step_frequency={'initial_mesh': 'assembled mesh estimate', 'fallback_logged': False})
    (run / 'probe.json').write_text(json.dumps(info))
    return run


def rows_of(out):
    return {(r['quantity'], r['variant'], r['position']): r for r in out['metrics']}


def test_probe_records_end_before_freeze():
    t = np.linspace(0, 1e-7, 11)
    rows = probe_rows(t, lambda x: 1.0 + x * 1e7, ramp(0, 1e-7), ramp(0, 1e-7), frozen_after=5e-8, pre=6e-8)
    pr = {k: np.array([r[i] for r in rows], float) for i, k in enumerate(run_v08.PROBE_COLUMNS)}
    recs = v08.probe_records(pr)
    t0, v0, at = recs[0]
    # Probe 0 is frozen in the periodic row at 6e-8; the kind 1 row read before the pass is kept.
    assert at == pytest.approx(6e-8) and t0[-1] == pytest.approx(6e-8) and v0[-1] == pytest.approx(1.6)
    assert np.all(v0 > 0) and len(recs[1][0]) == len(t) + 1 and recs[1][2] is None


def test_extract_synthetic_run(tmp_path):
    run = build_run(tmp_path / 'a')
    out = v08.extract(run, CASE)
    rows = rows_of(out)
    assert rows[('damage_onset_time', 'spall', 'all nodes')]['observed'] == pytest.approx(1.5e-7, rel=1e-9)
    assert rows[('damage_onset_time', 'shear', 'all nodes')]['observed'] == pytest.approx(2.5e-7, rel=1e-9)
    for fld in ('spall', 'shear'):
        for var in ('probe', 'written_steps'):
            r = rows[('damage_decrease', f'{fld}:{var}', 'all nodes')]
            assert r['observed'] == 0.0 and r['within_limit'] is True and r['threshold'] == ACC['damage_decrease_max']
    m = io.read_inp(tmp_path / 'a' / 'ring.inp')
    r_ = np.hypot(m.coords[:, 0], m.coords[:, 1])
    s = (r_ - mesh_v08.R_INNER) / (mesh_v08.R_OUTER - mesh_v08.R_INNER)
    inp = v08.deck_inputs(deck('V08_3d'))
    want = v08.crack_energy(m.coords, m.conn, s, inp['spall']['Gc'], 1e-5, math.pi, 2.0)
    assert rows[('crack_energy', 'spall', 'quarter model')]['observed'] == pytest.approx(want, rel=1e-12)
    assert rows[('outer_radial_velocity_peak', '', 'outer probe 0, node row 0')]['observed'] == pytest.approx(200.0)
    assert rows[('lumped_mass_total', '', '')]['error'] < 1e-10
    assert rows[('dirichlet_residual_displacement', '', 'rollers')]['observed'] == 0.0
    assert rows[('wall_per_step', 'cost', '')]['observed'] == pytest.approx(9.0 / 99)
    assert rows[('fragments', '', 'quarter model')]['observed'] == 0  # 24 elements, below the size rule
    assert rows[('eroded_mass', '', 'all elements')]['observed'] == 0.0
    assert len(out['series']['crack_energy']) == 4


def test_extract_refuses_incomplete_unless_partial(tmp_path):
    run = build_run(tmp_path / 'a', completed=False)
    with pytest.raises(ValueError, match='did not complete'):
        v08.extract(run, CASE)
    rows = rows_of(v08.extract(run, CASE, allow_partial=True))
    assert rows[('damage_onset_time', 'spall', 'all nodes')]['note'].startswith('partial run (stopped)')
    assert rows[('crack_energy', 'shear', 'quarter model')]['note'].startswith('partial run')


def test_extract_flags_damage_decrease(tmp_path):
    def edit_steps(run):
        p = run / 'results' / 'step_00000300' / 'phi_spall.npy'
        a = np.load(p)
        a[0] -= 1e-3
        np.save(p, a)
    run = build_run(tmp_path / 'a')
    edit_steps(run)
    r = rows_of(v08.extract(run, CASE))[('damage_decrease', 'spall:written_steps', 'all nodes')]
    assert r['observed'] == pytest.approx(1e-3) and r['within_limit'] is False


def test_compare_pair_known_differences(tmp_path):
    ref = build_run(tmp_path / 'ref', steps=1000, wall=100.0)
    test = build_run(tmp_path / 'test', vscale=1.02, onset_shift=3e-9, energy_scale=1.1, steps=100, wall=19.0)
    rows = rows_of({'metrics': v08.compare_runs(test, ref, CASE)})
    r = rows[('probe_velocity_nrmse', 'before_first_erosion', 'largest over the five probes')]
    # RMS of 0.02 * 200 sin over the 401 samples of a half period, over the peak 200.
    sin = np.sin(np.pi * np.linspace(0.0, 1.0, 401))
    assert r['error'] == pytest.approx(100 * 0.02 * np.sqrt(np.mean(sin ** 2)), rel=1e-9) and r['within_limit']
    on = rows[('onset_time_change', 'spall', 'all nodes')]
    assert on['error'] == pytest.approx(100 * 3e-9 / 1.5e-7, rel=1e-6) and on['threshold'] == 5
    en = rows[('damage_energy_change', 'shear', 'quarter model')]
    assert en['time_s'] == pytest.approx(4e-7) and en['within_limit'] is True
    en3 = rows[('damage_energy_change', 'spall', 'quarter model')]
    assert en3['error'] == pytest.approx(0.0, abs=1e-9)  # both saturate at a = 1 by the last step
    early = [x for x in v08.compare_runs(test, ref, CASE) if x['quantity'] == 'damage_energy_change']
    assert all(x['threshold'] == ACC['each_damage_energy_change_pct_max'] for x in early)
    assert rows[('step_ratio', 'cost', '')]['observed'] == pytest.approx(0.1)
    assert rows[('wall_per_step_ratio', 'cost', '')]['observed'] == pytest.approx((18 / 99) / (99 / 999))
    low = build_run(tmp_path / 'low', energy_scale=0.5)
    en_low = rows_of({'metrics': v08.compare_runs(low, ref, CASE)})[('damage_energy_change', 'spall', 'quarter model')]
    assert en_low['error'] > ACC['each_damage_energy_change_pct_max'] and en_low['within_limit'] is False
    assert rows[('wall_ratio', 'cost', '')]['observed'] == pytest.approx(
        rows[('step_ratio', 'cost', '')]['observed'] * rows[('wall_per_step_ratio', 'cost', '')]['observed'])


def test_compare_window_ends_at_first_erosion(tmp_path):
    ref = build_run(tmp_path / 'ref')
    test = build_run(tmp_path / 'test', vscale=1.0, n_eroded=lambda t: t > 2e-7, frozen_after=2e-7, pre=2.01e-7)
    rows = rows_of({'metrics': v08.compare_runs(test, ref, CASE)})
    before = rows[('probe_velocity_nrmse', 'before_first_erosion', 'outer probe 0')]
    assert before['time_s'] == pytest.approx(2.01e-7) and before['error'] == pytest.approx(0.0, abs=1e-9)


def test_compare_refuses_unmatched_pair(tmp_path):
    a = build_run(tmp_path / 'a', seed=20230106)
    b = build_run(tmp_path / 'b')
    with pytest.raises(ValueError, match='matched pair'):
        v08.compare_runs(a, b, CASE)


def test_compare_matches_written_steps_by_output_slot(tmp_path):
    ref = build_run(tmp_path / 'ref', energy_scale=0.5)
    test = build_run(tmp_path / 'test', energy_scale=0.5, t_offset=3e-10)
    rows = v08.compare_runs(test, ref, CASE)
    en = [r for r in rows if r['quantity'] == 'damage_energy_change']
    assert len(en) == 2 and all(r['error'] == pytest.approx(0.0, abs=1e-9) for r in en)
    ref_late = build_run(tmp_path / 'late', energy_scale=0.5, t_offset=0.0)
    # Drop the last written step of one run: the latest shared slot is the third.
    import shutil
    shutil.rmtree(ref_late / 'results' / 'step_00000400')
    en = [r for r in v08.compare_runs(test, ref_late, CASE, allow_partial=True) if r['quantity'] == 'damage_energy_change']
    assert all(r['time_s'] == pytest.approx(3e-7 + 3e-10) for r in en)


def test_subcycle_option_uses_the_settings_of_the_subcycled_deck(tmp_path):
    plain, _ = run_v08.build_deck(FEM, tmp_path / 'a', 'quick', 125e-6, None, None, None, None, None, None)
    d, _ = run_v08.build_deck(FEM, tmp_path / 'b', 'quick', 125e-6, None, None, None, None, None, None, subcycle=True)
    assert d['solver']['time'].pop('damage_subcycling') == deck('V08_subcycled')['solver']['time']['damage_subcycling']
    assert d['solver'] == plain['solver'] and d['physics'] == plain['physics']


class Settings:
    def __init__(self, max_substeps):
        self.max_substeps = max_substeps

    def model_copy(self, update):
        return Settings(**update)


def test_single_substep_applies_only_before_the_given_time():
    class Strategy:
        _subcycling, _time, _last_subcycle = Settings(32), 0.0, None

        def _step(self):
            seen.append(self._subcycling.max_substeps)
            self._time += 1.0
            return SimpleNamespace(time=self._time, dt=1.0)

    seen = []
    probe = run_v08.Probe.__new__(run_v08.Probe)
    probe.strategy, probe.single_until, probe.subcycling = Strategy(), 2.0, True
    probe.rows, probe.n, probe.every, probe.total, probe.stop_after = [None], 0, 100, 100.0, None
    probe.solver_wall, probe.sweeps, probe.pre = 0.0, 0, None
    probe.attach()
    for _ in range(4):
        probe.strategy._step()
    assert seen == [1, 1, 32, 32]


def test_single_substep_needs_subcycling():
    with pytest.raises(SystemExit):
        run_v08.main(['--deck', 'quick', '--single-substep-until', '5e-7'])
