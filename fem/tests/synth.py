"""Synthetic run folders for the tests. No solver is involved."""
from pathlib import Path

import numpy as np
import yaml

from vvlib import fem, io
from vvlib.conventions import resolve

FEM = Path(__file__).resolve().parents[1]

# Conventions used only by the synthetic data. Deliberately different from the vvlib default Gauss
# point order, so the tests exercise the order mapping.
TEST_CONV = dict(
    stress_components=('xx', 'yy', 'zz', 'xy', 'yz', 'xz'),
    gauss_signs=np.array([[-1, -1, -1], [1, -1, -1], [-1, 1, -1], [1, 1, -1],
                          [-1, -1, 1], [1, -1, 1], [-1, 1, 1], [1, 1, 1]], dtype=float),
    velocity_time_shift_dt=0.0)


def case(case_id):
    return io.read_yaml(FEM / 'cases' / (('N04' if case_id == 'N04_pilot' else case_id) + '.yaml'))


def deck(name):
    return io.read_yaml(FEM / 'inputs' / f'{name}.yaml')


def mesh(name):
    return io.read_inp(FEM / deck(name)['mesh']['file'])


def make_run(tmp, deck_name, steps, fmt='npz', mesh_file=None, edit=None):
    """Run folder <tmp>/cpu-synthetic-<deck>-<fmt> with resolved.yaml and results/. The deck names
    the package mesh by absolute path, or `mesh_file` when given; `edit(deck)` may change the deck
    before it is written."""
    d = deck(deck_name)
    package_mesh = str((FEM / d['mesh']['file']).resolve())
    d['mesh']['file'] = package_mesh if mesh_file is None else str(mesh_file)
    if edit is not None:
        edit(d)
    run = Path(tmp) / f'cpu-synthetic-{deck_name}-{fmt}'
    res = run / 'results'
    res.mkdir(parents=True)
    (run / 'resolved.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    if fmt == 'npz':
        for s in steps:
            io.write_npz_step(res, s.step, s.time, s.dt, s.fields)
    else:
        m = io.read_inp(package_mesh)
        io.write_fastdump(res, steps, m.coords, m.conn)
    return run


def rows_by(out):
    """Metric rows keyed by (quantity, variant, position)."""
    return {(r['quantity'], r['variant'], r['position']): r for r in out['metrics']}


def find(out, quantity, variant=None):
    hits = [r for r in out['metrics'] if r['quantity'] == quantity and (variant is None or r['variant'] == variant)]
    assert hits, (quantity, variant)
    return hits


def gp_points(m, signs):
    return fem.geometry(m.coords[m.conn], fem.gauss_points(signs)[0])[0]


def n04_steps(conv=None, stress_scale=1.0, peeq_offset=0.0):
    """Homogeneous uniaxial-stress history of the N04 pilot cube from the scalar return map at
    every solver step (t = 0.05 (k+1) s), with stress in the component order of `conv` (default:
    the vvlib conventions). stress_scale and peeq_offset falsify the stress and PEEQ fields."""
    from vvlib.common import reference
    comps = resolve(conv)['stress_components']
    d, m, p = deck('N04_pilot'), mesh('N04_pilot'), case('N04_pilot')['parameters']
    E, nu, H, Y = p['E_Pa'], p['nu'], p['H_Pa'], p['sigma0_Pa']
    tab = np.array(next(b for b in d['boundary_conditions']['dirichlet'] if b['region'] == 'z1')['value']['table'])
    times = 0.05 * (np.arange(60) + 1)
    strains = np.interp(times, tab[:, 0], tab[:, 1]) / 0.01
    hist = list(reference().j2([0.0] + list(strains), E, H, Y))[1:]
    steps = []
    for k, (t, h) in enumerate(zip(times, hist)):
        sig = h['sigma_Pa']
        lateral = -nu * sig / E - 0.5 * (h['strain'] - sig / E)
        st = np.zeros((1, 8, 3, 3))
        st[..., 2, 2] = sig * stress_scale
        steps.append(io.Step(k, float(t), 0.05, {
            'displacement': m.coords * [lateral, lateral, h['strain']],
            'stress': fem.tensor_to_voigt(st, comps),
            'strain': np.zeros((1, 8, 6)), 'peeq': np.full((1, 8), h['peeq'] + peeq_offset)}))
    return steps


def lame_stress_tensor(x):
    """Plane-strain Lame stress tensors (..., 3, 3) in Pa at physical points x (..., 3), default
    case parameters."""
    from vvlib.common import reference
    r = np.hypot(x[..., 0], x[..., 1])
    c, s = x[..., 0] / r, x[..., 1] / r
    sr, st, sz = reference().lame_stress(r)
    t = np.zeros(r.shape + (3, 3))
    t[..., 0, 0] = sr * c * c + st * s * s
    t[..., 1, 1] = sr * s * s + st * c * c
    t[..., 0, 1] = t[..., 1, 0] = (sr - st) * s * c
    t[..., 2, 2] = sz
    return t


def n01_bending_steps(conv=None, scale=1.0):
    """N01 step whose Gauss point stress is sigma_yy = scale * target * (2 z / h - 1), linear in z
    (target at the loaded face z = h, -target at z = 0), stored in the order of `conv` (default: the
    vvlib conventions). Displacement is the matching pure-bending field
    u = kappa (-nu x zeta, y zeta, -(y^2 + nu (zeta^2 - x^2)) / 2), zeta = z - h/2."""
    c = resolve(conv)
    m, p = mesh('N01'), case('N01')['parameters']
    h, s0, E, nu = p['thickness_m'], p['target_Pa'] * scale, p['E_Pa'], p['nu']
    x_gp = gp_points(m, c['gauss_signs'])
    sig = np.zeros(x_gp.shape[:2] + (3, 3))
    sig[..., 1, 1] = s0 * (2 * x_gp[..., 2] / h - 1)
    kappa = 2 * s0 / (E * h)
    x, y, zeta = m.coords[:, 0], m.coords[:, 1], m.coords[:, 2] - h / 2
    u = kappa * np.stack([-nu * x * zeta, y * zeta, -(y ** 2 + nu * (zeta ** 2 - x ** 2)) / 2], axis=1)
    return [io.Step(0, 1.0, 1.0, {'displacement': u, 'stress': fem.tensor_to_voigt(sig, c['stress_components'])})]


def n03_steps(ks, n_terms=4000, offset_K=0.0):
    """N03 nodal temperatures in K from the T3 series at steps ks (t = 0.25 (k+1) s), plus offset_K."""
    from vvlib.common import reference
    m = mesh('N03')
    xs = m.coords[:, 0]
    steps = []
    for k in ks:
        t = 0.25 * (k + 1)
        values = {x: reference().t3(n_terms, t, x) for x in np.unique(xs)}
        T = 273.15 + np.array([values[x] for x in xs]) + offset_K
        steps.append(io.Step(k, t, 0.25, {'temperature': T}))
    return steps


def v01_step(conv=None, stress_scale=1.0, with_stress=True):
    """V01 step at t = 1 s: Lame displacement at the nodes and Lame stress (times stress_scale) at
    the Gauss points in the order of `conv` (default: the vvlib conventions)."""
    from vvlib import v01
    c = resolve(conv)
    m = mesh('V01')
    p = case('V01')['parameters']
    u = v01.exact_fields(m.coords, p['p_Pa'], p['a_m'], p['b_m'], p['E_Pa'], p['nu'])[0]
    fields = {'displacement': u}
    if with_stress:
        sig = lame_stress_tensor(gp_points(m, c['gauss_signs'])) * stress_scale
        fields['stress'] = fem.tensor_to_voigt(sig, c['stress_components'])
    return [io.Step(0, 1.0, 1.0, fields)]


def _pulse(s, T):
    return np.where((s >= 0) & (s <= T), np.sin(np.pi * s / T) ** 2, 0.0)


def _pulse_integral(s, T):
    s = np.clip(s, 0.0, T)
    return s / 2 - T / (4 * np.pi) * np.sin(2 * np.pi * s / T)


def v03_steps(stagger=0.0, vscale=1.0, delay=0.0, free_sign=1.0, n=1400, dts=None):
    """V03 d'Alembert solution: incident wave, reflection at the free end z = L (sign free_sign),
    and the inverted reflection at the held end z = 0 arriving after 2L/c, at t = 2.5e-7 (k+1) s,
    or at the running sum of the step sizes `dts` (s, length n) when given.
    Velocity is written at the metadata time plus stagger*dt; `delay` (s) delays the whole
    solution and `vscale` scales the velocity."""
    from vvlib.common import reference
    ref = reference()
    m = mesh('V03')
    c, T, L, dt = ref.v03_wave_speed(), ref.V03_PULSE_S, 1.0, 2.5e-7
    z = m.coords[:, 2]

    def waves(t, f):
        t = t - delay
        return f(t - z / c, T) + free_sign * f(t - (2 * L - z) / c, T) - free_sign * f(t - (2 * L + z) / c, T)

    zero = np.zeros_like(z)
    times = dt * (np.arange(n) + 1) if dts is None else np.cumsum(dts)
    steps = []
    for k in range(n):
        t = float(times[k])
        if dts is not None:
            dt = float(dts[k])
        u = waves(t, _pulse_integral)
        v = vscale * waves(t + stagger * dt, _pulse)
        steps.append(io.Step(k, t, dt, {'displacement': np.stack([zero, zero, u], 1),
                                        'velocity': np.stack([zero, zero, v], 1)}))
    return steps


def annulus_mesh(nr, nt, a=.01, b=.02, h=.01):
    """Quarter annulus HEX8 mesh with nr radial, nt angular and one axial element; set 'bore'."""
    def node(i, j, k):
        return i + (nr + 1) * (j + (nt + 1) * k)
    coords, bore = [], []
    for k in range(2):
        for j in range(nt + 1):
            for i in range(nr + 1):
                r, th = a + (b - a) * i / nr, np.pi / 2 * j / nt
                coords.append([r * np.cos(th), r * np.sin(th), h * k])
                if i == 0:
                    bore.append(node(i, j, k))
    conn = [[node(i + p, j + q, k) for k in (0, 1) for p, q in ((0, 0), (1, 0), (1, 1), (0, 1))]
            for j in range(nt) for i in range(nr)]
    n = len(coords)
    return io.Mesh(node_ids=np.arange(1, n + 1), coords=np.array(coords), elem_ids=np.arange(1, len(conn) + 1),
                   conn=np.array(conn), nsets={'bore': np.array(bore)}, elsets={})
