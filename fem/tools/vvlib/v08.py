"""V08: expanding cylinder with coupled spall and shear damage. Observables of one run folder written
by run_v08.py (probes.csv, probe.json, npz steps), and the paired comparison of two runs.

Positions are in the mesh frame: the quarter ring 1.75 mm <= r <= 2.5 mm, 0 <= theta <= 90 deg,
axis along z. Probe velocities are radial, (x . v) / |x| in the x-y plane at the current position.

Single run (extract):
- probe record: each of the five outer radial velocity records ends at the last sample before its
  node is frozen by element deletion (a row of kind 1 holds the values read just before an
  erosion pass, so a frozen node keeps its last free value). Peak radial velocity per record.
- damage onset: first rise of the largest nodal value of each damage field through 0.5 (probe
  rows, at the step end time), linearly interpolated.
- crack energy of each field at every written step, from the nodal field on the reference mesh
  with the 2x2x2 rule: Gc / c_alpha * integral of (alpha(d) / ell + ell |grad d|^2), alpha(d) =
  xi d + (1 - xi) d^2. Spall (zhang_spall_pfczm): Gf, b, xi = 2, c_alpha = pi. Shear (canonical):
  Gc, ell, xi and c_alpha of the deck. This is the regularized surface energy of each field; the
  viscous dissipation of the damage update and the coupling factors are not in it.
- damage decrease: largest nodal drop of each field between consecutive probe rows and between
  consecutive written steps; limit damage_decrease_max.
- erosion: eroded elements, eroded mass (rho times reference volume), eroded internal and booked
  kinetic energy from the solver's erosion ledger, first erosion time, ledger balance.
- fragments at the last written step (fragments()): connection rule and symmetry caveat in the note.
- cost: accepted steps, damage sweeps and the solver wall time, so that a speed difference between
  two runs can be split into a change of the step count and a change of the cost per step.

Pair (compare_runs, the second run is the reference, normally the time-refined or unsubcycled
run): probe velocity NRMSE, onset time change, crack energy change per field and damage decrease,
against the proposed limits; the cost split of the two runs without a limit.

A run is refused (ValueError) when probe.json records that it did not complete, unless
allow_partial is set; a partial run's rows say so in their notes."""
import csv
import json
import math
from pathlib import Path

import numpy as np

from . import fem
from .common import blocked, dirichlet_residual, largest, load_case, load_run, metric, result, table_value

PROBE_FILE = 'probes.csv'
PROBE_INFO = 'probe.json'
ONSET_DAMAGE = 0.5
# Fragment connection rule: two face neighbours are connected when neither is eroded and the mean
# combined nodal damage over their shared face is below FRAGMENT_DAMAGE (the crack-map cut of the
# upstream demo); a fragment is counted when it holds at least FRAGMENT_MIN_ELEMENTS elements.
FRAGMENT_DAMAGE = 0.9
FRAGMENT_MIN_ELEMENTS = 100
FIELDS = ('spall', 'shear')
FIELD_COLUMN = {'spall': 'd_t', 'shear': 'd_s'}
FIELD_OUTPUT = {'spall': 'phi_spall', 'shear': 'phi_shear'}
N_PROBES = 5
# HEX8 faces as local node indices in C3D8 order.
HEX8_FACES = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


def read_probes(path):
    """Columns of probes.csv as float arrays keyed by header name."""
    with open(path, newline='') as f:
        rows = list(csv.reader(f))
    if len(rows) < 2:
        raise ValueError(f'{path}: no probe samples')
    head, data = rows[0], np.array([[float(x) for x in r] for r in rows[1:]], dtype=float)
    return {k: data[:, i] for i, k in enumerate(head)}


def read_info(run_dir):
    p = Path(run_dir) / PROBE_INFO
    return json.loads(p.read_text()) if p.exists() else {}


def deck_inputs(deck):
    """Material, damage and loading inputs of a resolved deck (SI units)."""
    mat = deck['materials'][0]
    pf = mat['PF_model']['params']
    asb, spall = pf['asb'], pf['spall']
    load = next(b for b in deck['boundary_conditions']['loads'] if b['region'] == 'inner')
    tab = np.asarray(load['value']['table'], dtype=float)
    time_cfg = deck['solver']['time']
    sub = time_cfg.get('damage_subcycling') or {}
    ero = deck['physics']['damage'].get('erosion') or {}
    return dict(rho=float(mat['Physical']['rho']), seed=mat.get('yield_scatter_seed'),
                halfwidth=float(mat.get('yield_scatter_halfwidth', 0.0)),
                spall=dict(Gc=float(spall['Gf']), ell=float(spall['b']), xi=2.0, c_alpha=math.pi),
                shear=dict(Gc=float(asb['Gc']), ell=float(asb['ell']), xi=float(asb.get('xi', 0.0)),
                           c_alpha=float(asb['c_alpha'])),
                pressure_table=tab, p1=float(tab[:, 1].max()), p2=table_value(load['value'], 1.0e-6),
                subcycling=bool(sub.get('enabled', False)), max_substeps=sub.get('max_substeps'),
                erosion=bool(ero.get('enabled', False)), total=float(time_cfg['total']),
                interval=float(deck['output'].get('time_interval', math.nan)))


def case_checks(inp, par, mesh):
    """Warnings where the run departs from the case parameters."""
    out = []
    r = np.hypot(mesh.coords[:, 0], mesh.coords[:, 1])
    for name, got, want in (('inner radius', r.min(), par['radii_m'][0]), ('outer radius', r.max(), par['radii_m'][1]),
                            ('first pressure', inp['p1'], par['pressure_Pa'][0]),
                            ('second pressure', inp['p2'], par['pressure_Pa'][1]),
                            ('spall length b', inp['spall']['ell'], par['lengths_m'][0]),
                            ('shear length ell', inp['shear']['ell'], par['lengths_m'][1])):
        if not np.isclose(got, want, rtol=1e-9, atol=0.0):
            out.append(f'{name} {got!r} differs from the case value {want!r}')
    if inp['seed'] is not None and int(inp['seed']) not in [int(s) for s in par['seeds']]:
        out.append(f'yield_scatter_seed {inp["seed"]} is not one of the case seeds')
    if inp['subcycling'] and inp['max_substeps'] != par['subcycle_cap']:
        out.append(f'max_substeps {inp["max_substeps"]} differs from the case subcycle_cap {par["subcycle_cap"]}')
    return out


def crossing(t, v, level):
    """First time at which v rises from below `level` to at or above it, linearly interpolated
    between samples; None when it never does (also when it starts at or above `level`)."""
    t, v = np.asarray(t, float), np.asarray(v, float)
    hits = np.flatnonzero((v[:-1] < level) & (v[1:] >= level))
    if not len(hits):
        return None
    i = int(hits[0])
    return float(t[i] + (level - v[i]) * (t[i + 1] - t[i]) / (v[i + 1] - v[i]))


def probe_records(pr):
    """The five radial velocity records as [(t, v, frozen_at)], time-sorted, each ending at the
    last sample before its node is frozen; frozen_at is the time of the first frozen sample or None.
    Rows of kind 1 (read before an erosion pass) come before the periodic row of the same step."""
    order = np.lexsort((-pr['kind'], pr['time_s']))
    t = pr['time_s'][order]
    out = []
    for k in range(N_PROBES):
        key = f'v_r_p{k}_m_s'
        if key not in pr:
            break
        v, fr = pr[key][order], pr[f'frozen_p{k}'][order]
        hit = np.flatnonzero(fr > 0)
        end = int(hit[0]) if len(hit) else len(t)
        out.append((t[:end], v[:end], float(t[hit[0]]) if len(hit) else None))
    return out


def _hex8_rule():
    xi, w = fem.gauss_points()
    return xi, w, fem.shape(xi, 8)


def crack_energy(coords, conn, d, Gc, ell, c_alpha, xi_alpha, chunk=50000):
    """Gc / c_alpha * integral of (alpha(d) / ell + ell |grad d|^2) over the reference mesh (J), nodal
    d (N,) interpolated with the HEX8 shape functions, 2x2x2 rule, alpha = xi d + (1 - xi) d^2."""
    xi, w, N = _hex8_rule()
    total = 0.0
    for s in range(0, len(conn), chunk):
        c = conn[s:s + chunk]
        _, detJ, dNdx = fem.geometry(coords[c], xi)
        de = d[c]
        dg = de @ N.T
        grad = np.einsum('eqai,ea->eqi', dNdx, de)
        alpha = xi_alpha * dg + (1.0 - xi_alpha) * dg * dg
        dens = alpha / ell + ell * np.einsum('eqi,eqi->eq', grad, grad)
        total += float(np.sum(dens * detJ * w))
    return Gc / c_alpha * total


def element_volumes(coords, conn, chunk=50000):
    """Reference element volumes (m^3), 2x2x2 rule."""
    xi, w, _ = _hex8_rule()
    out = np.empty(len(conn))
    for s in range(0, len(conn), chunk):
        _, detJ, _ = fem.geometry(coords[conn[s:s + chunk]], xi)
        out[s:s + chunk] = detJ @ w
    return out


def face_pairs(conn):
    """Element pairs (P, 2) sharing a face and the four node rows of each shared face (P, 4)."""
    faces = conn[:, HEX8_FACES].reshape(-1, 4)
    key = np.sort(faces, axis=1)
    owner = np.repeat(np.arange(len(conn)), len(HEX8_FACES))
    order = np.lexsort(key.T[::-1])
    k = key[order]
    same = np.flatnonzero(np.all(k[1:] == k[:-1], axis=1))
    return np.stack([owner[order][same], owner[order][same + 1]], axis=1), k[same]


def components(n, pairs):
    """Connected component label of each of n items under the given pairs (smallest member id)."""
    label = np.arange(n)
    if not len(pairs):
        return label
    a, b = pairs[:, 0], pairs[:, 1]
    while True:
        m = np.minimum(label[a], label[b])
        new = label.copy()
        np.minimum.at(new, a, m)
        np.minimum.at(new, b, m)
        new = new[new]
        if np.array_equal(new, label):
            return label
        label = new


def fragments(mesh, d_comb, eroded=None, mass_e=None, min_elements=FRAGMENT_MIN_ELEMENTS,
              threshold=FRAGMENT_DAMAGE):
    """Fragment statistics of the quarter model under the connection rule of FRAGMENT_DAMAGE.
    Returns counts of all components of live elements, of those with at least min_elements
    elements, of those among them touching a symmetry plane (sym_x or sym_y), and the mass
    fraction of the largest."""
    conn = mesh.conn
    n_e = len(conn)
    live = np.ones(n_e, bool) if eroded is None else np.asarray(eroded).reshape(-1) == 0
    pairs, face_nodes = face_pairs(conn)
    ok = live[pairs[:, 0]] & live[pairs[:, 1]] & (d_comb[face_nodes].mean(axis=1) < threshold)
    label = components(n_e, pairs[ok])
    label = label[live]
    ids, inv, counts = np.unique(label, return_inverse=True, return_counts=True)
    m = np.ones(n_e) if mass_e is None else mass_e
    mass = np.bincount(inv, weights=m[live], minlength=len(ids))
    big = counts >= min_elements
    sym = np.zeros(n_e, bool)
    for name in ('sym_x', 'sym_y'):
        rows = mesh.nsets.get(name)
        if rows is not None:
            on = np.zeros(len(mesh.coords), bool)
            on[rows] = True
            sym |= on[conn].sum(axis=1) >= 4
    touch = np.bincount(inv, weights=sym[live].astype(float), minlength=len(ids)) > 0
    return dict(n_components=int(len(ids)), n_fragments=int(big.sum()), n_fragments_on_symmetry=int((big & touch).sum()),
                largest_mass_fraction=float(mass.max() / mass.sum()) if len(mass) and mass.sum() > 0 else None,
                elements_in_small=int(counts[~big].sum()), n_live=int(live.sum()))


def _bad(*arrays):
    return int(sum(np.count_nonzero(~np.isfinite(np.asarray(a, float))) for a in arrays))


def steady_wall(info):
    """(wall time, steps) of the solver steps after the first, which compiles the kernels; None
    with fewer than two steps or without the record."""
    steps, wall, first = info.get('solver_steps'), info.get('solver_wall_s'), info.get('first_step_wall_s')
    if not steps or steps < 2 or wall is None or first is None:
        return None
    return wall - first, steps - 1


def _completion(info, allow_partial):
    if info.get('completed') is False and not allow_partial:
        why = info.get('error') or 'not completed'
        raise ValueError(f'{PROBE_INFO} records that the run did not complete ({why})')
    return '' if info.get('completed', True) else f'partial run ({info.get("error") or "not completed"}); '


def extract(run_dir, case_spec, conventions=None, mesh_file=None, allow_partial=False):
    spec = load_case(case_spec)
    par, acc = spec['parameters'], spec['proposed_acceptance']
    run_dir = Path(run_dir)
    info = read_info(run_dir)
    partial = _completion(info, allow_partial)
    fields = ['displacement', 'phi_spall', 'phi_shear', 'eroded']
    deck, mesh, res, _, warnings = load_run(run_dir, fields, mesh_file)
    inp = deck_inputs(deck)
    warnings += case_checks(inp, par, mesh)
    if info.get('stable_step_frequency', {}).get('fallback_logged'):
        warnings.append('the solver logged that the largest frequency of the mesh could not be estimated; the '
                        'stable step used the single free element limit')
    rows, series = [], {}
    n = len(mesh.coords)
    lim_dec = acc['damage_decrease_max']

    # Probe rows.
    pr_path = run_dir / PROBE_FILE
    pr = read_probes(pr_path) if pr_path.exists() else None
    no_probe = f'{PROBE_FILE} not found in the run folder'
    if pr is not None:
        if not partial and not pr['time_s'][-1] >= inp['total'] * (1 - 1e-9):
            raise ValueError(f'probe trace ends at {pr["time_s"][-1]} s, before the total time {inp["total"]} s')
        series['probe'] = [{k: float(a[i]) for k, a in pr.items()} for i in range(len(pr['time_s']))]
        recs = probe_records(pr)
        for k, (t, v, frozen_at) in enumerate(recs):
            pos = f'outer probe {k}, node row {info["probe_nodes"][k]}' if 'probe_nodes' in info else f'outer probe {k}'
            if len(v) == 0 or _bad(t, v):
                rows.append(blocked('outer_radial_velocity_peak', 'm/s', None, 'none', None,
                                    'empty record' if len(v) == 0 else
                                    f'velocity or time NaN or infinite in {_bad(t, v)} samples', pos))
                continue
            i = int(np.argmax(v))
            end = f'frozen by element deletion at {frozen_at:.6g} s' if frozen_at is not None else 'not frozen'
            rows.append(metric('outer_radial_velocity_peak', 'm/s', float(v[i]), None, 'none', None, None, pos,
                               float(t[i]), note=f'{partial}{len(t)} samples to {t[-1]:.6g} s; {end}; no reference '
                                                 f'(paired runs: tools/compare_v08.py)'))
        periodic = pr['kind'] == 0
        for fld in FIELDS:
            col = FIELD_COLUMN[fld]
            t, dmax = pr['time_s'][periodic], pr[f'{col}_max'][periodic]
            if _bad(t, dmax):
                rows.append(blocked('damage_onset_time', 's', None, 'none', None,
                                    f'largest damage NaN or infinite in {_bad(t, dmax)} samples', variant=fld))
            else:
                t_on = crossing(t, dmax, ONSET_DAMAGE)
                if t_on is None:
                    rows.append(blocked('damage_onset_time', 's', None, 'none', None,
                                        f'{partial}largest {fld} damage never rises through {ONSET_DAMAGE} '
                                        f'(largest {float(dmax.max()):.4g})', 'all nodes', variant=fld))
                else:
                    rows.append(metric('damage_onset_time', 's', t_on, None, 'none', None, None, 'all nodes', t_on,
                                       variant=fld, note=f'{partial}first rise of the largest nodal {fld} damage '
                                                         f'through {ONSET_DAMAGE}; no reference'))
            dec = pr[f'{col}_decrease_max'][1:]
            if not len(dec) or _bad(dec):
                rows.append(blocked('damage_decrease', '1', 0.0, 'abs', lim_dec,
                                    'fewer than two probe rows' if not len(dec) else
                                    f'decrease NaN or infinite in {_bad(dec)} rows', variant=f'{fld}:probe'))
            else:
                x = max(0.0, float(dec.max()))
                rows.append(metric('damage_decrease', '1', x, 0.0, 'abs', x, lim_dec, 'all nodes',
                                   variant=f'{fld}:probe', note=f'{partial}largest nodal drop between consecutive '
                                                               f'probe rows; 0 when damage never drops'))
        last = {k: float(a[-1]) for k, a in pr.items()}
        t_last = last['time_s']
        er = np.flatnonzero(pr['n_eroded'] > 0)
        t_er = float(pr['time_s'][er[0]]) if len(er) else None
        rows.append(metric('first_erosion_time', 's', t_er, None, 'none', None, None, 'all elements', t_er,
                           note=f'{partial}first probe row with an eroded element; '
                                + ('none eroded' if t_er is None else 'paired velocity errors are judged before it')
                                + ('' if inp['erosion'] else '; erosion not enabled in the deck')))
        for q, col, unit in (('eroded_elements', 'n_eroded', '1'), ('eroded_mass', 'eroded_mass_kg', 'kg'),
                             ('eroded_internal_energy', 'E_int_eroded_J', 'J'),
                             ('eroded_kinetic_energy', 'E_kin_eroded_J', 'J'),
                             ('erosion_ledger_balance', 'ledger_balance_rel', '1')):
            val = last[col]
            if not inp['erosion']:
                rows.append(blocked(q, unit, None, 'none', None, 'erosion not enabled in the deck', time_s=t_last))
            elif not np.isfinite(val):
                rows.append(blocked(q, unit, None, 'none', None, f'{col} is NaN or infinite at the last row',
                                    time_s=t_last))
            else:
                rows.append(metric(q, unit, val, None, 'none', None, None, 'all elements', t_last,
                                   note=f'{partial}last probe row; erosion ledger of the solver'
                                        + ('; mass rho0 times reference volume' if col == 'eroded_mass_kg' else '')
                                        + ('; balance relative to the ledger scale' if q.endswith('balance') else '')))
    else:
        for fld in FIELDS:
            rows.append(blocked('damage_onset_time', 's', None, 'none', None, no_probe, variant=fld))
            rows.append(blocked('damage_decrease', '1', 0.0, 'abs', lim_dec, no_probe, variant=f'{fld}:probe'))

    # Written steps: crack energy, decrease, bounds, fragments.
    coords, conn = mesh.coords, mesh.conn
    have = [s for s in res.steps if all(FIELD_OUTPUT[f] in s.fields for f in FIELDS)]
    energy = []
    for s in have:
        e = {'time_s': s.time, 'step': s.step}
        for fld in FIELDS:
            d = s.fields[FIELD_OUTPUT[fld]].reshape(n)
            p = inp[fld]
            e[f'crack_energy_{fld}_J'] = crack_energy(coords, conn, d, p['Gc'], p['ell'], p['c_alpha'], p['xi']) \
                if np.all(np.isfinite(d)) else math.nan
        energy.append(e)
    series['crack_energy'] = energy
    if not have:
        for fld in FIELDS:
            rows.append(blocked('crack_energy', 'J', None, 'none', None, 'no written step holds both damage fields',
                                variant=fld))
    else:
        s_last = have[-1]
        for fld in FIELDS:
            val = energy[-1][f'crack_energy_{fld}_J']
            p = inp[fld]
            if not np.isfinite(val):
                rows.append(blocked('crack_energy', 'J', None, 'none', None, f'{FIELD_OUTPUT[fld]} NaN or infinite',
                                    time_s=s_last.time, variant=fld))
            else:
                rows.append(metric('crack_energy', 'J', val, None, 'none', None, None, 'quarter model', s_last.time,
                                   variant=fld, note=f'{partial}Gc/c_alpha int(alpha/ell + ell |grad d|^2) on the '
                                                     f'reference mesh at the last written step; Gc {p["Gc"]:g}, ell '
                                                     f'{p["ell"]:g}, xi {p["xi"]:g}, c_alpha {p["c_alpha"]:.6g}; '
                                                     f'no viscous part; no reference'))
            stack = [x.fields[FIELD_OUTPUT[fld]].reshape(n) for x in have]
            if len(stack) < 2:
                rows.append(blocked('damage_decrease', '1', 0.0, 'abs', lim_dec, 'fewer than two written steps',
                                    variant=f'{fld}:written_steps'))
            else:
                drops = [float(np.max(a - b)) for a, b in zip(stack[:-1], stack[1:])]
                x = max(0.0, max(drops))
                rows.append(metric('damage_decrease', '1', x, 0.0, 'abs', x, lim_dec, 'all nodes',
                                   variant=f'{fld}:written_steps',
                                   note=f'{partial}largest nodal drop between consecutive written steps '
                                        f'({len(stack)} steps); 0 when damage never drops'))
            hi, lo = largest(a.max() for a in stack), min(float(a.min()) for a in stack)
            ex = max(0.0, hi - 1.0, -lo)
            rows.append(metric('damage_bounds_excess', '1', ex, 0.0, 'abs', ex, None, 'all nodes', variant=fld,
                               note=f'largest excursion outside [0, 1] over the written steps (min {lo:.6g}, max '
                                    f'{hi:.6g}); no limit in the case'))
        d_t = s_last.fields['phi_spall'].reshape(n)
        d_s = s_last.fields['phi_shear'].reshape(n)
        eroded = s_last.fields.get('eroded')
        mass_e = inp['rho'] * element_volumes(coords, conn)
        fr = fragments(mesh, 1.0 - (1.0 - d_t) * (1.0 - d_s), eroded, mass_e)
        rule = (f'connection rule: face neighbours connected when neither is eroded and the mean combined damage '
                f'over the shared face is below {FRAGMENT_DAMAGE}; fragments of at least {FRAGMENT_MIN_ELEMENTS} '
                f'elements; quarter model: a fragment on a symmetry plane is part of a larger fragment of the full '
                f'ring and fragments of the quarter are not a sample of the ring')
        if eroded is None and inp['erosion']:
            warnings.append('field eroded not written; fragments counted as if no element were eroded')
        for q, key, unit in (('fragments', 'n_fragments', '1'), ('fragments_on_symmetry', 'n_fragments_on_symmetry', '1'),
                             ('largest_fragment_mass_fraction', 'largest_mass_fraction', '1')):
            rows.append(metric(q, unit, fr[key], None, 'none', None, None, 'quarter model', s_last.time,
                               note=f'{partial}{rule}; {fr["n_components"]} components, {fr["elements_in_small"]} '
                                    f'live elements in smaller ones; no reference'))

    # Mass, rollers, cost.
    m_ref = float(fem.lumped_mass(coords, conn, inp['rho']).sum()) if len(conn) <= 200000 else \
        float(inp['rho'] * element_volumes(coords, conn).sum())
    m_tot = info.get('lumped_mass_total_kg')
    if m_tot is None or not np.isfinite(float(m_tot)):
        rows.append(blocked('lumped_mass_total', 'kg', m_ref, 'scalar_pct', None, f'{PROBE_INFO} holds no lumped mass'))
    else:
        rows.append(metric('lumped_mass_total', 'kg', float(m_tot), m_ref, 'scalar_pct',
                           100.0 * abs(float(m_tot) - m_ref) / m_ref, None,
                           note='sum of the solver nodal masses at the first probe row against rho0 times the mesh '
                                'volume; no limit'))
    disp = [s for s in res.steps if 'displacement' in s.fields]
    roll = largest(dirichlet_residual(deck, mesh, 'displacement', s.fields['displacement'], s.time) for s in disp) \
        if disp else None
    if roll is None or not np.isfinite(roll):
        rows.append(blocked('dirichlet_residual_displacement', 'm', 0.0, 'abs', None,
                            'field displacement not written' if roll is None else 'NaN or infinite', 'rollers'))
    else:
        rows.append(metric('dirichlet_residual_displacement', 'm', roll, 0.0, 'abs', roll, position='rollers',
                           note='largest |u_x| on sym_x, |u_y| on sym_y, |u_z| on z_min and z_max over the written '
                                'steps'))
    steps, sweeps, wall = info.get('solver_steps'), info.get('damage_sweeps'), info.get('solver_wall_s')
    steady = steady_wall(info)
    freq = info.get('stable_step_frequency', {})
    for q, val, unit, note in (
            ('accepted_steps', steps, '1', 'mechanical steps the solver accepted'),
            ('damage_sweeps', sweeps, '1', 'forward-Euler damage sweeps (sub-sweeps with subcycling)'),
            ('solver_wall_time', wall, 's', f'wall time inside the solver steps, probe work excluded; backend '
                                            f'{info.get("backend")}'),
            ('wall_per_step', None if steady is None else steady[0] / steady[1], 's',
             'solver wall time per step after the first (which compiles the kernels)'),
            ('wall_per_sweep', None if steady is None or not sweeps else steady[0] / (sweeps * steady[1] / steps), 's',
             'solver wall time per damage sweep after the first step')):
        if val is None:
            rows.append(blocked(q, unit, None, 'none', None, f'{PROBE_INFO} does not hold it', variant='cost'))
        else:
            rows.append(metric(q, unit, float(val), None, 'none', None, None, variant='cost',
                               note=f'{partial}{note}; stable step: {freq.get("initial_mesh", "not recorded")}; '
                                    f'no limit'))
    files = {'probe': str(pr_path) if pr is not None else None}
    return result('V08', 'capability', rows, warnings, series=series, files=files)


# Pair comparison -------------------------------------------------------------------------------

PAIR_KEYS = ('n_nodes', 'n_elements', 'h_m', 'height_m', 'yield_scatter_seed', 'yield_field_cell_m', 'total_s',
             'output_interval_s')


def _pair_problems(ia, ib, da, db):
    out = [f'{k}: {ia.get(k)!r} against {ib.get(k)!r}' for k in PAIR_KEYS if ia.get(k) != ib.get(k)]
    if da['materials'] != db['materials']:
        out.append('material cards differ')
    if da['boundary_conditions'] != db['boundary_conditions']:
        out.append('boundary conditions differ')
    if (da['physics']['damage'].get('erosion') or {}) != (db['physics']['damage'].get('erosion') or {}):
        out.append('erosion settings differ')
    return out


def nrmse(ta, va, tb, vb, t_end):
    """100 RMS(v_a - v_b) / max |v_b| over [0, t_end], at the sample times of the record with fewer
    samples in the window, the other interpolated linearly. None with fewer than two samples."""
    wa, wb = ta <= t_end, tb <= t_end
    if wa.sum() < 2 or wb.sum() < 2:
        return None
    ta, va, tb, vb = ta[wa], va[wa], tb[wb], vb[wb]
    if len(ta) <= len(tb):
        grid, x, y = ta, va, np.interp(ta, tb, vb)
    else:
        grid, x, y = tb, np.interp(tb, ta, va), vb
    keep = grid <= min(ta[-1], tb[-1])
    scale = float(np.max(np.abs(vb)))
    if keep.sum() < 2 or not scale > 0:
        return None
    return 100.0 * float(np.sqrt(np.mean((x[keep] - y[keep]) ** 2))) / scale


def compare_runs(run_a, run_b, case_spec, allow_partial=False):
    """Rows of run_a against the reference run_b. Refused (ValueError) when the pair does not share
    mesh, seed, yield field, end time, output interval, materials, loads and erosion settings."""
    from .io import read_yaml
    spec = load_case(case_spec)
    acc = spec['proposed_acceptance']
    run_a, run_b = Path(run_a), Path(run_b)
    ia, ib = read_info(run_a), read_info(run_b)
    pa, pb = _completion(ia, allow_partial), _completion(ib, allow_partial)
    da, db = read_yaml(run_a / 'resolved.yaml'), read_yaml(run_b / 'resolved.yaml')
    bad = _pair_problems(ia, ib, da, db)
    if bad:
        raise ValueError('the two runs are not a matched pair: ' + '; '.join(bad))
    pra, prb = read_probes(run_a / PROBE_FILE), read_probes(run_b / PROBE_FILE)
    partial = pa or pb
    rows = []
    pair = f'{run_a.name} against {run_b.name}'

    def first_erosion(pr):
        k = np.flatnonzero(pr['n_eroded'] > 0)
        return float(pr['time_s'][k[0]]) if len(k) else math.inf

    t_common = min(pra['time_s'][-1], prb['time_s'][-1])
    t_er = min(first_erosion(pra), first_erosion(prb))
    ra, rb = probe_records(pra), probe_records(prb)
    for variant, t_end, lim in (('before_first_erosion', min(t_common, t_er), acc['probe_NRMSE_pct_max']),
                                ('full_record', t_common, None)):
        errs = []
        for k, ((ta, va, _), (tb, vb, _)) in enumerate(zip(ra, rb)):
            e = nrmse(ta, va, tb, vb, t_end)
            errs.append(e)
            if e is None:
                rows.append(blocked('probe_velocity_nrmse', '%', 0.0, 'nrmse_pct', lim,
                                    f'fewer than two samples of probe {k} up to {t_end:.6g} s', f'outer probe {k}',
                                    variant=variant))
            else:
                rows.append(metric('probe_velocity_nrmse', '%', e, 0.0, 'nrmse_pct', e, lim, f'outer probe {k}',
                                   t_end, variant=variant,
                                   note=f'{partial}{pair}; RMS difference over [0, {t_end:.6g} s] divided by the '
                                        f'largest reference |v_r|; records end before a probe node is frozen'))
        good = [e for e in errs if e is not None]
        if good:
            rows.append(metric('probe_velocity_nrmse', '%', max(good), 0.0, 'nrmse_pct', max(good), lim,
                               'largest over the five probes', t_end, variant=variant, note=f'{partial}{pair}'))
    for fld in FIELDS:
        col = f'{FIELD_COLUMN[fld]}_max'
        oa = crossing(pra['time_s'][pra['kind'] == 0], pra[col][pra['kind'] == 0], ONSET_DAMAGE)
        ob = crossing(prb['time_s'][prb['kind'] == 0], prb[col][prb['kind'] == 0], ONSET_DAMAGE)
        if oa is None or ob is None:
            rows.append(blocked('onset_time_change', '%', ob, 'scalar_pct', acc['onset_time_change_pct_max'],
                                f'{fld} damage does not rise through {ONSET_DAMAGE} in '
                                + ('both runs' if oa is None and ob is None else run_a.name if oa is None else run_b.name),
                                variant=fld))
        else:
            e = 100.0 * abs(oa - ob) / abs(ob)
            rows.append(metric('onset_time_change', '%', oa, ob, 'scalar_pct', e, acc['onset_time_change_pct_max'],
                               'all nodes', oa, variant=fld, note=f'{partial}{pair}; onset times in s'))
        dec = max(float(np.nanmax(pr[f'{FIELD_COLUMN[fld]}_decrease_max'][1:], initial=0.0)) for pr in (pra, prb))
        dec = max(0.0, dec)
        rows.append(metric('damage_decrease', '1', dec, 0.0, 'abs', dec, acc['damage_decrease_max'], 'all nodes',
                           variant=f'{fld}:both_runs', note=f'{partial}{pair}; largest nodal drop between probe '
                                                            f'rows in either run'))
    # Crack energies at the latest output slot both runs wrote. A step is written at the first
    # step end at or past each output time, so the two times of a slot differ by less than a step.
    ea, eb = _energy_series(run_a), _energy_series(run_b)
    interval = float(ia.get('output_interval_s') or da['output']['time_interval'])
    slot = lambda e: int(math.floor(e['time_s'] / interval * (1.0 + 1e-9)))  # noqa: E731
    by_b = {slot(y): y for y in eb}
    shared = [(x, by_b[slot(x)]) for x in ea if slot(x) in by_b]
    for fld in FIELDS:
        key = f'crack_energy_{fld}_J'
        lim = acc['each_damage_energy_change_pct_max']
        if not shared:
            rows.append(blocked('damage_energy_change', '%', None, 'scalar_pct', lim, 'no written time in common',
                                variant=fld))
            continue
        x, y = shared[-1]
        if not (np.isfinite(x[key]) and np.isfinite(y[key])) or y[key] == 0:
            rows.append(blocked('damage_energy_change', '%', y[key], 'scalar_pct', lim,
                                'reference energy zero, NaN or infinite', time_s=x['time_s'], variant=fld))
            continue
        e = 100.0 * abs(x[key] - y[key]) / abs(y[key])
        rows.append(metric('damage_energy_change', '%', x[key], y[key], 'scalar_pct', e, lim, 'quarter model',
                           x['time_s'], variant=fld, note=f'{partial}{pair}; crack energy in J at the latest output '
                                                          f'slot of both runs (written at {x["time_s"]:.6g} s and '
                                                          f'{y["time_s"]:.6g} s)'))
    # Cost split: wall ratio = step ratio x per-step wall ratio.
    sa, sb = ia.get('solver_steps'), ib.get('solver_steps')
    ca, cb = steady_wall(ia), steady_wall(ib)
    if ca and cb and ca[0] > 0 and cb[0] > 0:
        wa, wb = ca[0] / ca[1] * sa, cb[0] / cb[1] * sb
        for q, val, note in (('wall_ratio', wa / wb, 'solver wall time a / b at the steady per-step cost'),
                             ('step_ratio', sa / sb, 'accepted steps a / b'),
                             ('wall_per_step_ratio', (wa / sa) / (wb / sb), 'wall per step after the first, a / b'),
                             ('sweep_ratio', ia.get('damage_sweeps', math.nan) / ib.get('damage_sweeps', math.nan),
                              'damage sweeps a / b')):
            rows.append(metric(q, '1', float(val), None, 'none', None, None, variant='cost',
                               note=f'{partial}{pair}; {note}; wall_ratio = step_ratio x wall_per_step_ratio; '
                                    f'backends {ia.get("backend")}, {ib.get("backend")}; no limit'))
    else:
        rows.append(blocked('wall_ratio', '1', None, 'none', None, f'{PROBE_INFO} lacks steps or wall times',
                            variant='cost'))
    return rows


def _energy_series(run_dir):
    """Crack energies of the written steps of a run (see extract)."""
    deck, mesh, res, _, _ = load_run(run_dir, ['phi_spall', 'phi_shear'])
    inp = deck_inputs(deck)
    out = []
    for s in res.steps:
        if not all(FIELD_OUTPUT[f] in s.fields for f in FIELDS):
            continue
        e = {'time_s': s.time}
        for fld in FIELDS:
            d = s.fields[FIELD_OUTPUT[fld]].reshape(-1)
            p = inp[fld]
            e[f'crack_energy_{fld}_J'] = crack_energy(mesh.coords, mesh.conn, d, p['Gc'], p['ell'], p['c_alpha'],
                                                      p['xi']) if np.all(np.isfinite(d)) else math.nan
        out.append(e)
    return out
