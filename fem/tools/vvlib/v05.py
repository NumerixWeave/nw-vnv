"""V05: Cu-1 Taylor cylinder, numerical pilot. Final shape of a run of tools/run_v05.py (length,
largest diameter, radial profile) from the last written step, its stability over the last
stability window from the probe trace, and the indicators the case asks to record: initial and
final Gauss-point temperature, wall work during the ramp, energy shares, in-element pressure
oscillation (locking indicator), the stable step estimate and contact lift-off.

HEX8 volumetric treatment: the case pilot is the plain fully integrated HEX8 (deck without the
`volumetric` key, or `volumetric: standard`); `tools/run_v05.py --volumetric fbar` runs the F-bar
variant on the same mesh and ramp (DEV-108). Every row carries the label 'plain' or
'fbar-<jbar>'. F-bar makes J constant over the element, so an F-bar run whose in-element pressure
range stays above the DEV-013 screen is flagged with a warning.

Frame: the mesh frame of mesh_v05.py scaled to m by mesh.scale_factor; z along the axis, impact
face at z = 0 in the reference mesh. Shapes are aligned on the impact face: axial positions are
measured from the lowest deformed node (the impact face on the wall).

Definitions:
- final length L_f: z_max - z_min over all nodes at the last written step;
- largest diameter D_max: twice the largest distance of any node from the axis;
- profile: for each axial node layer of the lateral surface (reference r = R0), the mean deformed
  z above z_min and the largest deformed radius; xi = z / L_f and r / R0. The spread of the radius
  over the layer's nodes is kept as an asymmetry indicator;
- final dimension change: 100 |Q(t_end) - Q(t_end - W)| / Q(t_end) for L_f and D_max on the probe
  trace, W the case stability_window_s, Q(t_end - W) interpolated linearly between samples;
- profile error against a measured contour: 100 sqrt(sum (r_sim(xi_i) - r_i)^2 / sum r_i^2) over
  the measured points with 0 <= xi_i <= 1, xi_i = z_i / L_f(measured), radii divided by R0 and the
  simulated profile interpolated linearly in xi.

Measured contour (data hold): the comparison rows are blocked until a contour file is given,
either as the case parameter reference_profile (a path relative to the package root) or as the
`contour` argument (evaluate.py --contour PATH). The file is CSV with the columns z_mm (distance
from the impact face) and r_mm (radius); lines starting with '#' are comments, and the comments
'# final_length_mm: <value>' and '# max_diameter_mm: <value>' give the measured length and
diameter when they are not the largest z and twice the largest r of the points. Digitize the
experimental symbols only; model curves do not belong in the file.

A run is refused (ValueError) when probe.json records that it did not complete, when the probe
trace ends before the deck's total time, or when no step is written at the total time."""
import csv
import json
import math
from pathlib import Path

import numpy as np

from . import fem, io
from .common import PACKAGE_ROOT, check_deck_values, load_case, mesh_path, metric, result
from .v04 import PRESSURE_OSCILLATION_P95_MAX, pressure_oscillation

# Deck section holding the HEX8 volumetric treatment (volumetric: standard | fbar, and
# fbar_jbar: centroid | volume_average). tools/run_v05.py checks at load time that the solver
# configuration carries what it wrote here.
VOLUMETRIC_SECTION = ('mesh',)
VOLUMETRIC_MODES = ('standard', 'fbar')
FBAR_JBAR = ('centroid', 'volume_average')
FBAR_DEV = 'DEV-108'

PROBE_FILE = 'probes.csv'
PROBE_INFO = 'probe.json'
FIELDS = ('displacement', 'velocity', 'stress', 'peeq', 'temperature')
SRC_CASE = 'cases/V05.yaml proposed_acceptance'
SRC_HOLD = 'measured Cu-1 contour (Banerjee Fig. 15), not frozen'
HOLD = ('measured contour not frozen (data hold): set cases/V05.yaml parameters.reference_profile '
        'or pass evaluate.py --contour PATH')


def read_probes(path):
    """Columns of probes.csv as float arrays keyed by header name."""
    with open(path, newline='') as f:
        rows = list(csv.reader(f))
    if len(rows) < 2:
        raise ValueError(f'{path}: no probe samples')
    head, data = rows[0], np.array([[float(x) for x in r] for r in rows[1:]], dtype=float)
    return {k: data[:, i] for i, k in enumerate(head)}


def read_contour(path):
    """Measured contour: dict z_m, r_m (arrays, sorted by z), final_length_m and max_diameter_m.
    See the module docstring for the file format."""
    path = Path(path)
    meta, lines = {}, []
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith('#'):
            key, sep, value = s[1:].partition(':')
            if sep and key.strip() in ('final_length_mm', 'max_diameter_mm'):
                meta[key.strip()] = float(value)
            continue
        lines.append(s)
    rows = list(csv.reader(lines))
    if len(rows) < 3:
        raise ValueError(f'{path}: a header and at least two points are needed')
    head = [h.strip() for h in rows[0]]
    if 'z_mm' not in head or 'r_mm' not in head:
        raise ValueError(f'{path}: the header needs the columns z_mm and r_mm, got {head}')
    iz, ir = head.index('z_mm'), head.index('r_mm')
    pts = np.array([[float(r[iz]), float(r[ir])] for r in rows[1:]], dtype=float)
    if not np.all(np.isfinite(pts)) or np.any(pts[:, 1] < 0):
        raise ValueError(f'{path}: points must be finite with r_mm >= 0')
    pts = pts[np.argsort(pts[:, 0])] * 1e-3
    return dict(z_m=pts[:, 0], r_m=pts[:, 1],
                final_length_m=meta.get('final_length_mm', pts[:, 0].max() * 1e3) * 1e-3,
                max_diameter_m=meta.get('max_diameter_mm', 2 * pts[:, 1].max() * 1e3) * 1e-3)


def lateral_layers(X, radius, tol=1e-6):
    """Lateral-surface nodes (reference r = radius) grouped by reference z: list of row arrays,
    ascending z."""
    r = np.hypot(X[:, 0], X[:, 1])
    lat = np.flatnonzero(r > radius * (1 - tol))
    keys = np.round(X[lat, 2] / (tol * radius)).astype(np.int64)
    return [lat[keys == k] for k in np.unique(keys)]


def final_shape(X, u, layers, radius):
    """Final length, largest diameter, impact-face rim radius and the profile (list of dicts) of
    the deformed body x = X + u (m)."""
    x = X + u
    z0 = float(x[:, 2].min())
    length = float(x[:, 2].max() - z0)
    r = np.hypot(x[:, 0], x[:, 1])
    profile = []
    for k, rows in enumerate(layers):
        z = float(x[rows, 2].mean() - z0)
        profile.append(dict(layer=k, z_ref_m=float(X[rows[0], 2]), z_m=z, xi=z / length, r_m=float(r[rows].max()),
                            r_over_R0=float(r[rows].max() / radius), r_spread_m=float(np.ptp(r[rows]))))
    return dict(length=length, max_diameter=2.0 * float(r.max()), face_rim_radius=profile[0]['r_m'] if profile
                else math.nan, z_min=z0, profile=profile)


def profile_error_pct(profile, contour, radius):
    """L2 profile error in percent against a measured contour (module docstring). Returns the error
    and the number of measured points used."""
    xi_s = np.array([p['xi'] for p in profile])
    rho_s = np.array([p['r_over_R0'] for p in profile])
    order = np.argsort(xi_s)
    xi_m = contour['z_m'] / contour['final_length_m']
    keep = (xi_m >= 0) & (xi_m <= 1)
    if keep.sum() < 2:
        return None, int(keep.sum())
    rho_m = contour['r_m'][keep] / radius
    rho_i = np.interp(xi_m[keep], xi_s[order], rho_s[order])
    return float(100.0 * math.sqrt(np.sum((rho_i - rho_m) ** 2) / np.sum(rho_m ** 2))), int(keep.sum())


def window_change_pct(t, q, window):
    """100 |q(t_end) - q(t_end - window)| / q(t_end) on a sampled trace, or None when the trace is
    shorter than the window."""
    t, q = np.asarray(t, float), np.asarray(q, float)
    t0 = t[-1] - window
    if t0 < t[0]:
        return None
    return float(100.0 * abs(q[-1] - np.interp(t0, t, q)) / abs(q[-1]))


def deck_values(deck):
    """Initial speed (m/s, positive toward the wall), ramp start speed, ramp end time (s) and initial
    temperature (K) of the deck."""
    iv = [b for b in deck['boundary_conditions']['initial_velocity'] if b['region'] == 'all']
    wall = [b for b in deck['boundary_conditions']['dirichlet']
            if b['field'] == 'velocity' and b['region'] == 'impact_face']
    if len(iv) != 1 or len(wall) != 1:
        raise ValueError('the deck needs one initial velocity on all and one velocity condition on impact_face')
    return dict(speed=-float(iv[0]['value']), ramp_speed=-float(wall[0]['value']['start']),
                ramp_s=float(wall[0]['value']['t_end']), after_ramp=wall[0].get('after_ramp'),
                T0=float(deck['physics']['thermal']['initial_temperature']))


def volumetric_of(deck):
    """HEX8 volumetric treatment of a deck as (mode, jbar). A deck without the key is 'standard',
    the plain fully integrated HEX8; jbar is None unless the mode is 'fbar' (and then None when the
    deck leaves the choice to the solver)."""
    sec = deck
    for k in VOLUMETRIC_SECTION:
        sec = (sec or {}).get(k) or {}
    mode = str(sec.get('volumetric', 'standard')).lower()
    if mode not in VOLUMETRIC_MODES:
        raise ValueError(f'volumetric {mode!r} is not one of {VOLUMETRIC_MODES}')
    jbar = sec.get('fbar_jbar') if mode == 'fbar' else None
    if jbar is not None and jbar not in FBAR_JBAR:
        raise ValueError(f'fbar_jbar {jbar!r} is not one of {FBAR_JBAR}')
    return mode, jbar


def variant_label(mode, jbar=None):
    """'plain' for the fully integrated HEX8, 'fbar-<jbar>' for F-bar ('fbar' without a jbar)."""
    if mode == 'standard':
        return 'plain'
    return 'fbar' if jbar is None else f'fbar-{jbar}'


def _gauss(step, name, ne):
    a = step.fields.get(name)
    if a is None:
        return None
    if a.shape == (ne, 8, 1):
        a = a.reshape(ne, 8)
    want = (ne, 8, 6) if name == 'stress' else (ne, 8)
    if a.shape != want:
        raise ValueError(f'step {step.step}: field {name} has shape {a.shape}, the mesh needs {want}')
    return a


def extract(run_dir, case_spec, mesh_file=None, contour=None):
    spec = load_case(case_spec)
    par, acc = spec['parameters'], spec['proposed_acceptance']
    run_dir = Path(run_dir)
    deck = io.read_yaml(run_dir / 'resolved.yaml')
    if str(deck['mesh'].get('element_type', 'hex8')).lower() != 'hex8':
        raise ValueError('V05 runs use hex8 only')
    scale = float(deck['mesh'].get('scale_factor', 1.0))
    path, warnings = mesh_path(run_dir, deck, mesh_file)
    mesh = io.read_inp(path)
    X = mesh.coords * scale
    fem.check_jacobians(X, mesh.conn)
    n, ne = len(X), len(mesh.conn)
    radius = float(np.hypot(X[:, 0], X[:, 1]).max())
    length0 = float(np.ptp(X[:, 2]))
    check_deck_values({'length_m': (length0, par['length_m']), 'diameter_m': (2 * radius, par['diameter_m'])})
    dv = deck_values(deck)
    check_deck_values({'speed_m_s': (dv['speed'], par['speed_m_s']), 'ramp_start_m_s': (dv['ramp_speed'],
                       par['speed_m_s']), 'initial_T_K': (dv['T0'], par['initial_T_K'])})
    if not any(np.isclose(dv['ramp_s'], r, rtol=1e-12, atol=0) for r in par['ramp_s']):
        warnings.append(f'wall ramp {dv["ramp_s"]} s is not one of the case values {par["ramp_s"]}')
    if dv['after_ramp'] != 'contact':
        warnings.append(f'the wall condition ends with after_ramp {dv["after_ramp"]!r}, not contact')
    if scale != 1e-3:
        warnings.append(f'mesh.scale_factor {scale} (the case mesh is in mm, scale 0.001)')
    total = float(deck['solver']['time']['total'])
    if total < float(par['first_stop_s']) * (1 - 1e-12):
        warnings.append(f'total time {total} s is before the case first stop {par["first_stop_s"]} s')

    mode, jbar = volumetric_of(deck)
    label = variant_label(mode, jbar)

    info_path = run_dir / PROBE_INFO
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    if info.get('completed') is False:
        raise ValueError(f'{PROBE_INFO} records that the run did not complete')
    # Runs made before the volumetric option was recorded carry no such key; they are plain.
    if 'volumetric' in info and (info['volumetric'], info.get('fbar_jbar')) != (mode, jbar):
        raise ValueError(f'{PROBE_INFO} records volumetric {info["volumetric"]!r} with fbar_jbar '
                         f'{info.get("fbar_jbar")!r}, resolved.yaml has {mode!r} with {jbar!r}')
    pr = read_probes(run_dir / PROBE_FILE)
    if not pr['time_s'][-1] >= total * (1 - 1e-9):
        raise ValueError(f'probe trace ends at {pr["time_s"][-1]} s, before the total time {total} s')
    res = io.read_results(run_dir, FIELDS)
    last = res.at_time(total)
    if last is None:
        raise ValueError(f'no step written at the total time {total} s; last written step at '
                         f'{res.steps[-1].time} s')
    u = last.fields['displacement']
    if u.shape != (n, 3):
        raise ValueError(f'displacement has shape {u.shape}, the mesh has {n} nodes')
    for name in ('displacement', 'velocity', 'stress', 'peeq', 'temperature'):
        a = last.fields.get(name)
        if a is not None and not np.all(np.isfinite(a)):
            warnings.append(f'field {name} holds NaN or infinite values at the last step')

    shape = final_shape(X, u, lateral_layers(X, radius), radius)
    rows = []
    t_end = float(last.time)

    # Final shape against the measured contour (hook; blocked while the data hold lasts).
    src = par.get('reference_profile') if contour is None else contour
    meas = None
    if src is not None:
        p = Path(src)
        meas = read_contour(p if p.is_absolute() else PACKAGE_ROOT / p)
        warnings.append(f'measured contour read from {p}')
    lim_l, lim_d, lim_p = acc['length_error_pct_max'], acc['diameter_error_pct_max'], acc['profile_L2_error_pct_max']
    if meas is None:
        rows.append(metric('final_length', 'm', shape['length'], None, 'pct', None, lim_l, time_s=t_end,
                           note='blocked: ' + HOLD, source=SRC_HOLD))
        rows.append(metric('max_diameter', 'm', shape['max_diameter'], None, 'pct', None, lim_d, time_s=t_end,
                           note='blocked: ' + HOLD, source=SRC_HOLD))
        rows.append(metric('profile_L2', 'pct', None, None, 'l2_pct', None, lim_p, time_s=t_end,
                           note='blocked: ' + HOLD, source=SRC_HOLD))
    else:
        el = 100 * abs(shape['length'] - meas['final_length_m']) / meas['final_length_m']
        ed = 100 * abs(shape['max_diameter'] - meas['max_diameter_m']) / meas['max_diameter_m']
        ep, used = profile_error_pct(shape['profile'], meas, radius)
        rows.append(metric('final_length', 'm', shape['length'], meas['final_length_m'], 'pct', el, lim_l,
                           time_s=t_end, source=str(src)))
        rows.append(metric('max_diameter', 'm', shape['max_diameter'], meas['max_diameter_m'], 'pct', ed, lim_d,
                           time_s=t_end, source=str(src)))
        rows.append(metric('profile_L2', 'pct', ep, 0.0, 'l2_pct', ep, lim_p, time_s=t_end,
                           note=f'{used} measured points with 0 <= z/Lf <= 1', source=str(src)))
    rows.append(metric('length_ratio', '1', shape['length'] / length0, None, 'none', None, time_s=t_end,
                       note='L_f / L_0'))
    rows.append(metric('diameter_ratio', '1', shape['max_diameter'] / (2 * radius), None, 'none', None,
                       time_s=t_end, note='D_max / D_0'))
    rows.append(metric('face_rim_radius', 'm', shape['face_rim_radius'], None, 'none', None, time_s=t_end,
                       note='largest radius of the first lateral node layer'))
    rows.append(metric('profile_asymmetry', 'm', max(p['r_spread_m'] for p in shape['profile']), None, 'none', None,
                       time_s=t_end, note='largest spread of the radius over the nodes of one lateral layer'))

    # Stability of the permanent dimensions over the last window.
    window = float(par['stability_window_s'])
    lim_s = acc['final_dimension_change_pct_max']
    for q, col in (('final_length_change', 'length_m'), ('max_diameter_change', 'max_radius_m')):
        ch = window_change_pct(pr['time_s'], pr[col], window)
        if ch is None:
            rows.append(metric(q, 'pct', None, 0.0, 'pct', None, lim_s, time_s=t_end,
                               note=f'blocked: probe trace shorter than the window {window} s', source=SRC_CASE))
        else:
            rows.append(metric(q, 'pct', ch, 0.0, 'pct', ch, lim_s, time_s=t_end,
                               note=f'over the last {window} s of the probe trace', source=SRC_CASE))

    # Temperature: the material state starts at the case temperature.
    T0 = float(par['initial_T_K'])
    t_min0, t_max0 = float(pr['T_min_K'][0]), float(pr['T_max_K'][0])
    if math.isfinite(t_min0) and math.isfinite(t_max0):
        err = max(abs(t_min0 - T0), abs(t_max0 - T0))
        rows.append(metric('initial_gp_temperature', 'K', [t_min0, t_max0], T0, 'abs', err, time_s=0.0,
                           note='min and max of the Gauss-point temperature before the first step',
                           source='cases/V05.yaml initial_T_K'))
    else:
        rows.append(metric('initial_gp_temperature', 'K', None, T0, 'abs', None, time_s=0.0,
                           note='blocked: the run did not record the Gauss-point temperature'))
    temp = _gauss(last, 'temperature', ne)
    peeq = _gauss(last, 'peeq', ne)
    rows.append(metric('max_gp_temperature', 'K', None if temp is None else float(temp.max()), None, 'none',
                       None, time_s=t_end))
    rows.append(metric('max_peeq', '1', None if peeq is None else float(peeq.max()), None, 'none', None,
                       time_s=t_end))

    # Work and energy shares of the initial kinetic energy (independent of the symmetry factor).
    ke0 = float(pr['kinetic_energy_J'][0])
    ramp = dv['ramp_s']
    i_ramp = int(np.searchsorted(pr['time_s'], ramp * (1 - 1e-12)))
    i_ramp = min(i_ramp, len(pr['time_s']) - 1)
    w_ramp = float(pr['wall_work_J'][i_ramp])
    ke, wp = float(pr['kinetic_energy_J'][-1]), float(pr['plastic_work_J'][-1])
    rows.append(metric('wall_work_ramp_share', '1', w_ramp / ke0, None, 'none', None, time_s=float(pr['time_s'][i_ramp]),
                       note=f'wall work over the {ramp:g} s ramp / initial kinetic energy (negative: removed)'))
    rows.append(metric('kinetic_energy_share', '1', ke / ke0, None, 'none', None, time_s=t_end))
    rows.append(metric('plastic_work_share', '1', wp / ke0, None, 'none', None, time_s=t_end,
                       note='from the adiabatic temperature rise, rho c_p dT / beta'))
    rows.append(metric('energy_remainder_share', '1', (ke0 + w_ramp - ke - wp) / ke0, None, 'none', None,
                       time_s=t_end, note='elastic energy, contact-hold losses and other numerical dissipation'))

    # Locking indicator: plain HEX8 (the case pilot) or F-bar.
    stress = _gauss(last, 'stress', ne)
    osc = None
    treatment = 'plain fully integrated HEX8' if mode == 'standard' else \
        f'F-bar ({jbar or "solver default"} J-bar)'
    if stress is not None and peeq is not None:
        osc = pressure_oscillation(stress, peeq)
        rows.append(metric('pressure_oscillation_p95', '1', osc['p95'], None, 'none', None, time_s=t_end,
                           note=(osc.get('reason') or f'in-element pressure range / element-mean von Mises stress, '
                                                      f'{osc["n_plastic"]} plastic elements; max {osc["max"]:.4g}')
                           + f'; {treatment}'))
        if mode == 'fbar' and osc['p95'] is not None and osc['p95'] > PRESSURE_OSCILLATION_P95_MAX:
            warnings.append(f'F-bar run with in-element pressure oscillation p95 {osc["p95"]:.4g} above the '
                            f'DEV-013 screen {PRESSURE_OSCILLATION_P95_MAX}: check that the solver applied F-bar')

    # Stable step and contact.
    dt = pr['dt_s'][np.isfinite(pr['dt_s'])]
    est = info.get('stable_step_estimate')
    # Steps that land on an output or ramp time are shorter; the largest of the last three samples
    # stands for the running step at the end.
    rows.append(metric('dt_first_last', 's', [float(dt[0]), float(dt[-3:].max())] if len(dt) else None, None,
                       'none', None, time_s=t_end, note=f'stable step estimate: {est}; start Courant limit '
                                                        f'{info.get("stable_courant_start")}, used '
                                                        f'{info.get("courant_used")}'))
    off = pr['face_nodes_off_wall']
    rows.append(metric('face_nodes_off_wall', '1', [float(off[-1]), float(off.max())], None, 'none', None,
                       time_s=t_end, note='impact-face nodes off the wall at the end and at most (model as run)'))
    if est == 'fallback':
        warnings.append('the largest frequency of the mesh could not be estimated; the step used the '
                        'single free element limit')

    for r in rows:
        r['variant'] = label
    history = [dict({k: float(a[i]) for k, a in pr.items()}) for i in range(len(pr['time_s']))]
    out = result('V05', ', '.join(x for x in (info.get('model'), label) if x), rows, warnings,
                 series={'history': history, 'profile': shape['profile']})
    out['shape'] = shape
    out['volumetric'] = dict(mode=mode, fbar_jbar=jbar, label=label)
    out['pressure_oscillation'] = osc
    # Cited in manifest.json in addition to the ids that apply to every V05 run.
    out['deviation_ids'] = [FBAR_DEV] if mode == 'fbar' else []
    return out
