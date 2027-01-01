"""V07: plate-impact spall, verification part. Free-face velocity trace from the run's probes.csv
(written by run_v07.py) and the damage field of the written npz steps, against one-dimensional
symmetric-impact estimates built from the deck's inputs.

Time zero is the impact: at t = 0 the flyer moves at V and is already in contact with the target.
Positions are in the mesh frame: impact plane at z = 0, target 0 <= z <= L, free face at z = L.

Definitions (all on the probe trace, velocity times per conventions.py):
- arrival: first rise of the free-face velocity through half the observed plateau, by linear
  interpolation between probe samples. The plateau window is found first from the rise through
  V/2. Reference L / (C0 + S1 V/2), equal to the case nominal_arrival_s.
- elastic precursor arrival: first rise through half the estimated precursor free-face velocity
  2 sigma_HEL / (rho0 c_L), sigma_HEL = (rho0 C0^2 + 4G/3) Y / (2G), c_L^2 = C0^2 + 4G/(3 rho0).
  Reference L / c_L. No limit in the case.
- plateau: time average of the free-face velocity over [t_V/2 + 0.2 D, t_V/2 + 0.8 D], t_V/2 the
  rise through V/2 and D = t_release - L/U_s the estimated plateau duration, t_release = t_f/U_s +
  (t_f + L)/c_L the arrival of the elastic release from the flyer back face. Reference V.
- pullback: plateau minus the smallest velocity in the next 2 t_f / C0 after the plateau window;
  the minimum must be interior to that window. The acoustic estimate 2 f_t / (rho0 C0) uses the
  strength input, so it has no limit; the measured-trace comparison is blocked.
- spall onset: first rise of the largest nodal damage through 0.5 (probe), at the probe sample
  times (damage is updated at the step end time, whatever the velocity time convention). No
  reference.
- spall plane: z of the largest layer-mean damage at the last written step (centre of a run of
  equal maxima), against L - t_f; error in element sizes.
- damage decrease: largest drop of nodal damage between consecutive written steps, and between
  consecutive probe samples.
A quantity whose input data hold NaN or infinite values is a blocked row.

A run is refused (ValueError) when its probe trace ends before the deck's total time, when
probe.json records that it did not complete, or, in time-interval output mode, when the last
written step is before the last output time due at or before the total time."""
import csv
import json
import math
from pathlib import Path

import numpy as np

from . import fem
from .common import (blocked, check_deck_values, dirichlet_residual, largest, load_case, load_run, metric, result,
                     scalar_pct)
from .conventions import resolve

PROBE_FILE = 'probes.csv'
PROBE_INFO = 'probe.json'
SRC_HUG = 'v07.references: 1-D symmetric impact from the resolved deck'
MIN_PLATEAU_SAMPLES = 5
ONSET_DAMAGE = 0.5


def read_probes(path):
    """Columns of probes.csv as float arrays keyed by header name."""
    with open(path, newline='') as f:
        rows = list(csv.reader(f))
    if len(rows) < 2:
        raise ValueError(f'{path}: no probe samples')
    head, data = rows[0], np.array([[float(x) for x in r] for r in rows[1:]], dtype=float)
    return {k: data[:, i] for i, k in enumerate(head)}


def deck_inputs(deck):
    """Material and loading inputs of the resolved deck: rho, C0, S1, E, nu, Y (Pa), f_t (Pa), b (m),
    flyer and interface initial z velocities (m/s)."""
    mat = deck['materials'][0]
    pf = mat['PF_model']['params']
    iv = {b['region']: float(b['value']) for b in deck['boundary_conditions']['initial_velocity']}
    return dict(rho=float(mat['Physical']['rho']), C0=float(mat['EOS']['C0']), S1=float(mat['EOS']['S1']),
                E=float(mat['Elastic']['E']), nu=float(mat['Elastic']['nu']), Y=float(mat['Plastic']['A']),
                ft=float(pf['ft']), b=float(pf['b']), V=iv.get('flyer'), V_interface=iv.get('interface'))


def references(rho, C0, S1, E, nu, Y, ft, V, t_f, L):
    """One-dimensional symmetric-impact estimates (SI units)."""
    G = E / (2 * (1 + nu))
    up = V / 2
    Us = C0 + S1 * up
    cL = math.sqrt(C0 ** 2 + 4 * G / (3 * rho))
    sig_hel = (rho * C0 ** 2 + 4 * G / 3) * Y / (2 * G)
    t_arr = L / Us
    t_rel = t_f / Us + (t_f + L) / cL
    return dict(u_p=up, U_s=Us, c_L=cL, shock_pressure=rho * Us * up, arrival=t_arr, precursor_arrival=L / cL,
                precursor_velocity=2 * sig_hel / (rho * cL), sigma_hel=sig_hel, release_arrival=t_rel,
                plateau_duration=t_rel - t_arr, plateau=V, plane_z=L - t_f, ring=2 * t_f / C0,
                pullback_acoustic=2 * ft / (rho * C0))


def crossing(t, v, level):
    """First time at which v rises from below `level` to at or above it, linearly interpolated
    between samples; None when it never does."""
    t, v = np.asarray(t, float), np.asarray(v, float)
    hits = np.flatnonzero((v[:-1] < level) & (v[1:] >= level))
    if not len(hits):
        return None
    i = int(hits[0])
    return float(t[i] + (level - v[i]) * (t[i + 1] - t[i]) / (v[i + 1] - v[i]))


def time_average(t, v):
    """Trapezoidal time average of samples v(t); needs two or more samples."""
    return float(np.sum(0.5 * (v[1:] + v[:-1]) * np.diff(t)) / (t[-1] - t[0]))


def analyse_trace(t, v, ref):
    """Arrival, precursor, plateau and pullback of one free-face trace (t in s, v in m/s) against
    the dict of references(). Returns a dict; a quantity that cannot be had is None with its
    reason under '<name>_why'."""
    out = {}
    t, v = np.asarray(t, float), np.asarray(v, float)
    t_half = crossing(t, v, ref['plateau'] / 2)
    out['t_half_V'] = t_half
    why = None if t_half is not None else 'free-face velocity never reaches V/2'
    plateau = None
    if why is None:
        D = ref['plateau_duration']
        w0, w1 = t_half + 0.2 * D, t_half + 0.8 * D
        out['plateau_window'] = (w0, w1)
        win = (t >= w0) & (t <= w1)
        if win.sum() < MIN_PLATEAU_SAMPLES:
            why = f'{int(win.sum())} probe samples in the plateau window {w0:.6g} s to {w1:.6g} s'
        else:
            plateau = time_average(t[win], v[win])
            out.update(plateau=plateau, plateau_peak=float(v[win].max()),
                       plateau_spread=float(np.ptp(v[win])), plateau_samples=int(win.sum()))
    out['plateau_why'] = why
    if plateau is None:
        out.update(plateau=None, arrival=None, arrival_why=why, pullback=None, pullback_why=why)
    else:
        out['arrival'] = crossing(t, v, plateau / 2)
        out['arrival_why'] = None if out['arrival'] is not None else 'no rise through half the plateau'
        p0, p1 = out['plateau_window'][1], out['plateau_window'][1] + ref['ring']
        out['pullback_window'] = (p0, p1)
        win = np.flatnonzero((t >= p0) & (t <= p1))
        out['pullback'] = None
        if len(win) < 3:
            out['pullback_why'] = f'{len(win)} probe samples in the pullback window {p0:.6g} s to {p1:.6g} s'
        else:
            k = int(np.argmin(v[win]))
            if k == 0 or k == len(win) - 1:
                out['pullback_why'] = (f'smallest velocity at the edge of the pullback window {p0:.6g} s to '
                                       f'{p1:.6g} s; no interior minimum')
            else:
                out.update(pullback=plateau - float(v[win[k]]), v_min=float(v[win[k]]), t_min=float(t[win[k]]),
                           pullback_why=None)
    tp = crossing(t, v, ref['precursor_velocity'] / 2)
    out['precursor_arrival'] = tp
    out['precursor_why'] = None if tp is not None else 'free-face velocity never reaches half the precursor estimate'
    out['precursor_velocity'] = None
    if tp is not None and out.get('arrival') is not None and out['arrival'] > tp:
        S = out['arrival'] - tp
        win = (t >= tp + 0.25 * S) & (t <= tp + 0.75 * S)
        if win.sum() >= 2:
            out['precursor_velocity'] = time_average(t[win], v[win])
            out['precursor_velocity_why'] = None
        else:
            out['precursor_velocity_why'] = f'{int(win.sum())} probe samples between precursor and shock'
    else:
        out['precursor_velocity_why'] = 'precursor or shock arrival not found, or precursor not ahead of the shock'
    return out


def layer_profile(z, phi, h):
    """Layer heights (m) and layer-mean damage over nodes sharing a height (to 1e-6 h)."""
    key = np.round(np.asarray(z) / h, 6)
    zl, inv = np.unique(key, return_inverse=True)
    mean = np.bincount(inv, weights=phi) / np.bincount(inv)
    return zl * h, mean


def spall_plane(z, phi, h, tol=1e-9):
    """Height (m) of the largest layer-mean damage, the centre of a run of layers within tol of it,
    and that largest value."""
    zl, dm = layer_profile(z, phi, h)
    k = int(np.argmax(dm))
    lo = hi = k
    while lo > 0 and dm[lo - 1] >= dm[k] - tol:
        lo -= 1
    while hi < len(dm) - 1 and dm[hi + 1] >= dm[k] - tol:
        hi += 1
    return 0.5 * (zl[lo] + zl[hi]), float(dm[k])


def nodal_damage(step, n):
    """Damage field of a written step as (n,), or None when not written."""
    a = step.fields.get('phase_field')
    if a is None:
        return None
    if a.size != n:
        raise ValueError(f'step {step.step}: phase_field has shape {a.shape}; the mesh has {n} nodes')
    return a.reshape(n)


def _n_bad(*arrays):
    """Number of samples at which any of the arrays is NaN or infinite."""
    return int(np.sum(~np.all(np.isfinite(np.vstack(arrays)), axis=0)))


def _mesh_size(mesh):
    zl = np.unique(np.round(mesh.coords[:, 2], 15))
    return float(np.min(np.diff(zl)))


def extract(run_dir, case_spec, conventions=None, mesh_file=None):
    spec = load_case(case_spec)
    par, acc = spec['parameters'], spec['proposed_acceptance']
    conv = resolve(conventions)
    shift = conv['velocity_time_shift_dt']
    run_dir = Path(run_dir)
    deck, mesh, res, _, warnings = load_run(run_dir, ['displacement', 'velocity', 'phase_field'], mesh_file)
    fem.check_jacobians(mesh.coords, mesh.conn)
    inp = deck_inputs(deck)
    V, t_f, L = float(par['V_m_s']), float(par['flyer_m']), float(par['target_m'])
    check_deck_values({'V': (inp['V'], V), 'b': (inp['b'], par['b_m'])})
    if inp['V_interface'] is None or not np.isclose(inp['V_interface'], V / 2, rtol=1e-12, atol=0):
        warnings.append(f'interface initial velocity {inp["V_interface"]} is not V/2 = {V / 2}')
    h = _mesh_size(mesh)
    z = mesh.coords[:, 2]
    if abs(z.max() - L) > 1e-9 * L or abs(-z.min() - t_f) > 1e-9 * t_f:
        warnings.append(f'mesh spans {z.min():.9g} m to {z.max():.9g} m; the case has flyer {t_f} m and target {L} m')
    ref = references(inp['rho'], inp['C0'], inp['S1'], inp['E'], inp['nu'], inp['Y'], inp['ft'], V, t_f, L)
    nominal = float(par['nominal_arrival_s'])
    if abs(ref['arrival'] - nominal) > 1e-9 * nominal:
        warnings.append(f'L/(C0 + S1 V/2) = {ref["arrival"]!r} s differs from nominal_arrival_s {nominal!r} s')
    if abs(par['plane_z_m'] - ref['plane_z']) > 1e-9 * L:
        warnings.append(f'case plane_z_m {par["plane_z_m"]} differs from L - t_f = {ref["plane_z"]}')
    total = float(deck['solver']['time']['total'])
    rows = []
    series = {}
    n = len(mesh.coords)

    # Completion of the run: probe.json flag and the written output.
    info_path = run_dir / PROBE_INFO
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    if info.get('completed') is False:
        raise ValueError(f'{PROBE_INFO} records that the run did not complete')
    last = res.steps[-1]
    out_cfg = deck['output']
    if out_cfg.get('mode') == 'time_interval':
        dti = float(out_cfg['time_interval'])
        due = dti * math.floor(total / dti * (1 + 1e-9))
        if not last.time >= due - 1e-9 * dti:
            raise ValueError(f'last written step {last.step} at t = {last.time} s; output is due up to {due} s')
    if res.at_time(total) is None:
        warnings.append(f'last written step {last.step} at t = {last.time} s, not at the total time {total} s')

    # Probe trace.
    probe_path = run_dir / PROBE_FILE
    pr = read_probes(probe_path) if probe_path.exists() else None
    no_probe = f'{PROBE_FILE} not found in the run folder'
    tv = None
    if pr is not None:
        if not pr['time_s'][-1] >= total * (1 - 1e-9):
            raise ValueError(f'probe trace ends at {pr["time_s"][-1]} s, before the total time {total} s')
        if shift is not None:
            tv = pr['time_s'] + shift * np.nan_to_num(pr['dt_s'], nan=0.0)
        series['probe'] = [dict({k: float(a[i]) for k, a in pr.items()},
                                velocity_time_s=None if tv is None else float(tv[i]))
                           for i in range(len(pr['time_s']))]

    src_arr = f'{SRC_HUG}; equals cases/V07.yaml nominal_arrival_s = {nominal!r} s'
    lim_a, lim_p = acc['arrival_error_pct_max'], acc['plateau_error_pct_max']
    unsettled = 'velocity time convention not settled: velocity_time_shift_dt'
    trace_names = (('free_face_arrival', 's', ref['arrival'], lim_a, src_arr),
                   ('elastic_precursor_arrival', 's', ref['precursor_arrival'], None, SRC_HUG),
                   ('free_face_plateau', 'm/s', V, lim_p, 'cases/V07.yaml V_m_s (symmetric impact)'),
                   ('free_face_plateau', 'm/s', V, None, 'cases/V07.yaml V_m_s (symmetric impact)'),
                   ('elastic_precursor_velocity', 'm/s', ref['precursor_velocity'], None, SRC_HUG),
                   ('pullback_velocity', 'm/s', ref['pullback_acoustic'], None, SRC_HUG))
    variants = ('', '', 'window_mean', 'window_peak', '', '')
    pos = 'free face, mean v_z'
    why = no_probe if pr is None else unsettled if tv is None else None
    if why is None:
        nb = _n_bad(tv, pr['v_free_face_m_s'])
        if nb:
            why = f'free-face velocity or its time is NaN or infinite in {nb} probe samples'
    if why is not None:
        for (q, u, r, lim, src), var in zip(trace_names, variants):
            rows.append(blocked(q, u, r, 'scalar_pct', lim, why, pos, variant=var, source=src))
    else:
        tr = analyse_trace(tv, pr['v_free_face_m_s'], ref)
        w = tr.get('plateau_window')
        wtxt = f'window {w[0]:.6g} s to {w[1]:.6g} s' if w else ''
        if tr['arrival'] is None:
            rows.append(blocked('free_face_arrival', 's', ref['arrival'], 'scalar_pct', lim_a, tr['arrival_why'], pos,
                                source=src_arr))
        else:
            rows.append(metric('free_face_arrival', 's', tr['arrival'], ref['arrival'], 'scalar_pct',
                               scalar_pct(tr['arrival'], ref['arrival']), lim_a, pos, tr['arrival'],
                               note=f'rise through half the plateau ({tr["plateau"] / 2:.6g} m/s), linear '
                                    f'interpolation between probe samples; time zero is the impact', source=src_arr))
        if tr['precursor_arrival'] is None:
            rows.append(blocked('elastic_precursor_arrival', 's', ref['precursor_arrival'], 'scalar_pct', None,
                                tr['precursor_why'], pos, source=SRC_HUG))
        else:
            ahead = tr['arrival'] is not None and tr['precursor_arrival'] < tr['arrival']
            rows.append(metric('elastic_precursor_arrival', 's', tr['precursor_arrival'], ref['precursor_arrival'],
                               'scalar_pct', scalar_pct(tr['precursor_arrival'], ref['precursor_arrival']), None, pos,
                               tr['precursor_arrival'],
                               note=f'rise through half the precursor estimate ({ref["precursor_velocity"] / 2:.6g} '
                                    f'm/s); L/c_L with c_L = {ref["c_L"]:.6g} m/s; '
                                    f'{"ahead of" if ahead else "not ahead of"} the shock arrival; no limit in the case',
                               source=SRC_HUG))
        if tr['plateau'] is None:
            for var, lim in (('window_mean', lim_p), ('window_peak', None)):
                rows.append(blocked('free_face_plateau', 'm/s', V, 'scalar_pct', lim, tr['plateau_why'], pos,
                                    variant=var, source='cases/V07.yaml V_m_s (symmetric impact)'))
        else:
            rows.append(metric('free_face_plateau', 'm/s', tr['plateau'], V, 'scalar_pct', scalar_pct(tr['plateau'], V),
                               lim_p, pos, variant='window_mean',
                               note=f'time average over the {wtxt} ({tr["plateau_samples"]} samples, spread '
                                    f'{tr["plateau_spread"]:.4g} m/s)',
                               source='cases/V07.yaml V_m_s (symmetric impact)'))
            rows.append(metric('free_face_plateau', 'm/s', tr['plateau_peak'], V, 'scalar_pct',
                               scalar_pct(tr['plateau_peak'], V), None, pos, variant='window_peak',
                               note=f'largest sample in the {wtxt}; no limit applied',
                               source='cases/V07.yaml V_m_s (symmetric impact)'))
        if tr['precursor_velocity'] is None:
            rows.append(blocked('elastic_precursor_velocity', 'm/s', ref['precursor_velocity'], 'scalar_pct', None,
                                tr['precursor_velocity_why'], pos, source=SRC_HUG))
        else:
            rows.append(metric('elastic_precursor_velocity', 'm/s', tr['precursor_velocity'],
                               ref['precursor_velocity'], 'scalar_pct',
                               scalar_pct(tr['precursor_velocity'], ref['precursor_velocity']), None, pos,
                               note=f'time average over the middle half between precursor and shock arrival; '
                                    f'sigma_HEL = {ref["sigma_hel"]:.6g} Pa; no limit in the case', source=SRC_HUG))
        if tr['pullback'] is None:
            rows.append(blocked('pullback_velocity', 'm/s', ref['pullback_acoustic'], 'scalar_pct', None,
                                tr['pullback_why'], pos, source=SRC_HUG))
        else:
            sig = 0.5 * inp['rho'] * inp['C0'] * tr['pullback']
            rows.append(metric('pullback_velocity', 'm/s', tr['pullback'], ref['pullback_acoustic'], 'scalar_pct',
                               scalar_pct(tr['pullback'], ref['pullback_acoustic']), None, pos, tr['t_min'],
                               note=f'plateau minus the minimum {tr["v_min"]:.6g} m/s at {tr["t_min"]:.6g} s in '
                                    f'{tr["pullback_window"][0]:.6g} s to {tr["pullback_window"][1]:.6g} s; acoustic '
                                    f'spall strength {sig:.6g} Pa; the reference 2 f_t/(rho0 C0) uses the strength '
                                    f'input, so no limit applies', source=SRC_HUG))
    # Damage is updated at the step end time, so onset uses the probe sample times.
    if pr is None:
        rows.append(blocked('spall_onset_time', 's', None, 'none', None, no_probe, 'all nodes'))
    elif _n_bad(pr['time_s'], pr['phi_max']):
        rows.append(blocked('spall_onset_time', 's', None, 'none', None,
                            f'largest damage or its time is NaN or infinite in '
                            f'{_n_bad(pr["time_s"], pr["phi_max"])} probe samples', 'all nodes'))
    else:
        t_on = crossing(pr['time_s'], pr['phi_max'], ONSET_DAMAGE)
        if t_on is None:
            rows.append(blocked('spall_onset_time', 's', None, 'none', None,
                                f'largest damage never reaches {ONSET_DAMAGE}', 'all nodes'))
        else:
            rows.append(metric('spall_onset_time', 's', t_on, None, 'none', None, position='all nodes', time_s=t_on,
                               note=f'first rise of the largest nodal damage through {ONSET_DAMAGE} (probe, at '
                                    f'the step end time); no reference'))
    rows.append(blocked('pullback_velocity', 'm/s', None, 'scalar_pct', acc['measured_pullback_error_pct_max'],
                        'no measured trace (case measured_trace is null); validation is outside the verification part',
                        pos, variant='measured', source='cases/V07.yaml measured_trace'))

    # Damage field of the written steps.
    dmg = [(s, nodal_damage(s, n)) for s in res.steps]
    dmg = [(s, d) for s, d in dmg if d is not None]
    lim_d = acc['damage_decrease_max']
    bad = [s.step for s, d in dmg if not np.all(np.isfinite(d))]
    if bad:
        warnings.append(f'field phase_field holds NaN or infinite values in {len(bad)} steps, first step {bad[0]}')
    if not dmg or bad:
        why = ('field phase_field not written' if not dmg else
               f'phase_field holds NaN or infinite values in {len(bad)} written steps, first step {bad[0]}')
        rows.append(blocked('spall_plane_z', 'm', ref['plane_z'], 'abs_in_h', acc['plane_error_in_h_max'], why,
                            source='flyer thickness: L - t_f'))
        rows.append(blocked('damage_decrease', '1', 0.0, 'abs', lim_d, why, variant='written_steps'))
        rows.append(blocked('flyer_damage_max', '1', 0.0, 'abs', None, why, variant='written_steps'))
        rows.append(blocked('damage_bounds_excess', '1', 0.0, 'abs', None, why))
    else:
        s_last, d_last = dmg[-1]
        zp, dmax = spall_plane(z, d_last, h)
        zl, dm = layer_profile(z, d_last, h)
        series['damage_profile'] = [dict(z_m=float(a), damage_layer_mean=float(b), time_s=s_last.time)
                                    for a, b in zip(zl, dm)]
        if not dmax >= ONSET_DAMAGE:
            rows.append(blocked('spall_plane_z', 'm', ref['plane_z'], 'abs_in_h', acc['plane_error_in_h_max'],
                                f'largest layer-mean damage {dmax:.4g} < {ONSET_DAMAGE} at the last written step',
                                time_s=s_last.time, source='flyer thickness: L - t_f'))
        else:
            err = abs(zp - ref['plane_z']) / h
            rows.append(metric('spall_plane_z', 'm', zp, ref['plane_z'], 'abs_in_h', err, acc['plane_error_in_h_max'],
                               'layer-mean damage', s_last.time,
                               note=f'largest layer-mean damage {dmax:.6g} at the last written step; error in '
                                    f'element sizes h = {h:.6g} m', source='flyer thickness: L - t_f'))
        if len(dmg) < 2:
            rows.append(blocked('damage_decrease', '1', 0.0, 'abs', lim_d, 'fewer than two written steps',
                                variant='written_steps'))
        else:
            drops = [float(np.max(a[1] - b[1])) for a, b in zip(dmg[:-1], dmg[1:])]
            k = int(np.argmax(drops))
            dec = max(0.0, drops[k])
            rows.append(metric('damage_decrease', '1', dec, 0.0, 'abs', dec, lim_d, 'all nodes', dmg[k + 1][0].time,
                               variant='written_steps',
                               note=f'largest nodal drop between consecutive written steps ({len(dmg)} steps); '
                                    f'0 when damage never drops'))
        fly = mesh.nsets['flyer']
        fmax = largest(d[fly].max() for _, d in dmg)
        rows.append(metric('flyer_damage_max', '1', fmax, 0.0, 'abs', fmax, None, 'flyer nodes z < 0',
                           variant='written_steps', note='largest damage in the flyer over the written steps; '
                                                         'no limit in the case'))
        hi = largest(d.max() for _, d in dmg)
        lo = min(float(d.min()) for _, d in dmg)
        excess = max(0.0, hi - 1.0, -lo)
        rows.append(metric('damage_bounds_excess', '1', excess, 0.0, 'abs', excess, None, 'all nodes',
                           note=f'largest excursion outside [0, 1] over the written steps (min {lo:.6g}, max '
                                f'{hi:.6g}); no limit in the case'))
    if pr is not None:
        # Sample 0 has no previous sample, so its decrease is NaN by construction.
        dec_p = pr['phi_decrease_max'][1:]
        if not len(dec_p):
            rows.append(blocked('damage_decrease', '1', 0.0, 'abs', lim_d, 'fewer than two probe samples',
                                variant='probe'))
        elif _n_bad(dec_p):
            rows.append(blocked('damage_decrease', '1', 0.0, 'abs', lim_d,
                                f'damage decrease is NaN or infinite in {_n_bad(dec_p)} probe samples after the '
                                f'first', variant='probe'))
        else:
            dec_p = max(0.0, float(np.max(dec_p)))
            rows.append(metric('damage_decrease', '1', dec_p, 0.0, 'abs', dec_p, lim_d, 'all nodes', variant='probe',
                               note='largest nodal drop between consecutive probe samples; 0 when damage never '
                                    'drops'))
        if _n_bad(pr['phi_max_flyer']):
            rows.append(blocked('flyer_damage_max', '1', 0.0, 'abs', None,
                                f'flyer damage is NaN or infinite in {_n_bad(pr["phi_max_flyer"])} probe samples',
                                'flyer nodes z < 0', variant='probe'))
        else:
            fp = float(np.max(pr['phi_max_flyer']))
            rows.append(metric('flyer_damage_max', '1', fp, 0.0, 'abs', fp, None, 'flyer nodes z < 0',
                               variant='probe',
                               note='largest damage in the flyer over the probe samples; no limit in the case'))
    else:
        rows.append(blocked('damage_decrease', '1', 0.0, 'abs', lim_d, no_probe, variant='probe'))
        rows.append(blocked('flyer_damage_max', '1', 0.0, 'abs', None, no_probe, 'flyer nodes z < 0',
                            variant='probe'))

    # Mass, initial kinetic energy and rollers.
    m_ref = fem.lumped_mass(mesh.coords, mesh.conn, inp['rho'])
    m_tot = info.get('lumped_mass_total_kg')
    if m_tot is None or not np.isfinite(float(m_tot)):
        rows.append(blocked('lumped_mass_total', 'kg', float(m_ref.sum()), 'scalar_pct', None,
                            f'{PROBE_INFO} holds no finite lumped mass total'))
    else:
        rows.append(metric('lumped_mass_total', 'kg', float(m_tot), float(m_ref.sum()), 'scalar_pct',
                           scalar_pct(float(m_tot), float(m_ref.sum())), None,
                           note='sum of the solver nodal masses against rho0 times the mesh volume; no limit'))
    v0 = np.zeros(n)
    v0[mesh.nsets['flyer']] = inp['V']
    if inp['V_interface'] is not None:
        v0[mesh.nsets['interface']] = inp['V_interface']
    ke_ref = 0.5 * float(np.sum(m_ref * v0 ** 2))
    if pr is None or pr['time_s'][0] != 0.0 or _n_bad(pr['kinetic_energy_J'][:1]):
        why = (no_probe if pr is None else 'first probe sample is not at t = 0' if pr['time_s'][0] != 0.0 else
               'kinetic energy of the first probe sample is NaN or infinite')
        rows.append(blocked('initial_kinetic_energy', 'J', ke_ref, 'scalar_pct', None, why, time_s=0.0))
    else:
        ke0 = float(pr['kinetic_energy_J'][0])
        rows.append(metric('initial_kinetic_energy', 'J', ke0, ke_ref, 'scalar_pct', scalar_pct(ke0, ke_ref), None,
                           time_s=0.0, note='solver lumped masses and velocities at t = 0 against row-sum lumped '
                                            'masses with the deck initial velocities; no limit'))
    rows.append(blocked('energy_balance', 'J', 0.0, 'drift_pct', None,
                        'the solver holds no strain, EOS compression or fracture energy; kinetic energy and the '
                        'EOS internal energy are recorded in series_probe.csv'))
    disp = [s for s in res.steps if 'displacement' in s.fields]
    rollers = (largest(dirichlet_residual(deck, mesh, 'displacement', s.fields['displacement'], s.time) for s in disp)
               if disp else None)
    if rollers is None or not np.isfinite(rollers):
        why = 'field displacement not written' if rollers is None else 'roller displacement is NaN or infinite'
        rows.append(blocked('dirichlet_residual_displacement', 'm', 0.0, 'abs', None, why, 'rollers',
                            source='resolved.yaml dirichlet'))
    else:
        rows.append(metric('dirichlet_residual_displacement', 'm', rollers, 0.0, 'abs', rollers, position='rollers',
                           note='largest |u_x| on x_min, x_max and |u_y| on y_min, y_max over the written steps',
                           source='resolved.yaml dirichlet'))
    files = {'probe': str(probe_path) if pr is not None else None}
    return result('V07', 'verification', rows, warnings, series=series, files=files)
