"""V06a: mode I double cantilever beam with a cohesive interface, verification part.

Reads a run folder written by tools/run_v06a.py: resolved.yaml, the mesh it names, results/
(npz displacement), probes.csv (one row per load step, quantities of the modelled half width)
and run_info.json. Every force, energy and area is reported for the full width: the modelled
values times b / (modelled width), b the case width (2 for the half-width mesh).

Beam theory for two arms of width b, thickness h, modulus E and crack length a (case reference):
I = b h^3 / 12, compliance C = 2 a^3 / (3 E I), energy release rate G = P^2 a^2 / (b E I),
toughness-limited load P_c = sqrt(G_Ic b E I) / a. Beam theory is asymptotic: root rotation and
shear make the arms more compliant. The corrected beam replaces a by a + chi h with
chi = sqrt(E11 / (11 G13) (3 - 2 (Gamma / (1 + Gamma))^2)), Gamma = 1.18 sqrt(E11 E22) / G13
(Williams, Compos. Sci. Technol. 35 (1989) 367-376; used in ASTM D5528), here for an isotropic
material, G13 = E / (2 (1 + nu)). For wide arms the plate modulus E / (1 - nu^2) stiffens the
arms; the model lies between the two limits. Only the case reference carries the limit.

Crack length a: x of the last fully separated cohesive point (damage >= run_info damage_full,
1 - 1e-9), a0 while there is none. Active process zone: from a to the largest x with damage > 0,
counted in elements of size dx; the smallest value over the width rows is used, a row without
damage counting as zero.

A run whose probes do not reach the deck's total time is refused (ValueError) unless
allow_partial is set. A quantity whose data hold NaN or infinite values is a blocked row.
"""
import csv
import json
import math
from pathlib import Path

import numpy as np

from . import io
from .common import (blocked, check_deck_values, check_fields, largest, load_case, mesh_path, metric, result,
                     scalar_pct)

SRC = 'cases/V06a.yaml reference'
SRC_CORR = 'Williams 1989 root-rotation correction, chi from E and nu'
DAMAGE_MODEL_TOL = 1e-6
_AXIS = {'x': 0, 'y': 1, 'z': 2}
_BOOL = {'True': 1.0, 'False': 0.0, 'true': 1.0, 'false': 0.0}


def read_mesh(path):
    """Read an .inp file with C3D8 and S4 elements. Returns (io.Mesh of the C3D8 elements, S4
    connectivity (Q, 4) in zero-based node rows, element sets of S4 labels as row indices into
    the S4 array). Node rows follow ascending node labels."""
    nodes, hexes, quads, nsets, elsets = {}, {}, {}, {}, {}
    mode, name, generate, pending, etype = None, None, False, [], None
    for raw in Path(path).read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith('**'):
            continue
        if line.startswith('*'):
            parts = [p.strip() for p in line.split(',')]
            key = parts[0].lower()
            opts = {}
            for p in parts[1:]:
                k, _, v = p.partition('=')
                opts[k.strip().lower()] = v.strip() if v else True
            generate, mode = 'generate' in opts, None
            if pending:
                raise ValueError(f'incomplete element record in {path}')
            if key == '*node':
                mode = 'node'
            elif key == '*element':
                etype = str(opts.get('type', '')).upper()
                if etype not in ('C3D8', 'S4'):
                    raise ValueError(f'unsupported element type {etype!r} in {path}')
                mode = 'element'
            elif key in ('*nset', '*elset'):
                mode, name = key[1:], opts[key[1:]]
                (nsets if mode == 'nset' else elsets).setdefault(name, [])
            continue
        vals = [v.strip() for v in line.split(',') if v.strip()]
        if mode == 'node':
            nodes[int(vals[0])] = [float(v) for v in vals[1:4]]
        elif mode == 'element':
            pending += [int(v) for v in vals]
            n = 9 if etype == 'C3D8' else 5
            if len(pending) >= n:
                (hexes if etype == 'C3D8' else quads)[pending[0]] = pending[1:n]
                pending = []
        elif mode in ('nset', 'elset'):
            ints = [int(v) for v in vals]
            target = nsets[name] if mode == 'nset' else elsets[name]
            target.extend(range(ints[0], ints[1] + 1, (ints + [1])[2]) if generate else ints)
    if pending:
        raise ValueError(f'incomplete element record in {path}')
    node_ids = np.array(sorted(nodes), dtype=np.int64)
    row = {n: i for i, n in enumerate(node_ids)}
    hex_ids, quad_ids = sorted(hexes), sorted(quads)
    hrow = {e: i for i, e in enumerate(hex_ids)}
    qrow = {e: i for i, e in enumerate(quad_ids)}
    mesh = io.Mesh(node_ids=node_ids, coords=np.array([nodes[n] for n in node_ids], dtype=float),
                   elem_ids=np.array(hex_ids, dtype=np.int64),
                   conn=np.array([[row[n] for n in hexes[e]] for e in hex_ids], dtype=np.int64).reshape(-1, 8),
                   nsets={k: np.array([row[n] for n in v], dtype=np.int64) for k, v in nsets.items()},
                   elsets={k: np.array([hrow[e] for e in v if e in hrow], dtype=np.int64) for k, v in elsets.items()})
    qconn = np.array([[row[n] for n in quads[e]] for e in quad_ids], dtype=np.int64).reshape(-1, 4)
    qsets = {k: np.array([qrow[e] for e in v if e in qrow], dtype=np.int64) for k, v in elsets.items()}
    return mesh, qconn, qsets


def read_probes(path):
    """probes.csv as a dict of float arrays, rows sorted by step (True/False read as 1/0)."""
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f'{path} holds no rows')
    out = {k: np.array([_BOOL.get(r[k], None) if r[k] in _BOOL else float(r[k]) for r in rows])
           for k in rows[0]}
    order = np.argsort(out['step'], kind='stable')
    return {k: v[order] for k, v in out.items()}


def root_rotation_chi(E, nu):
    """chi of the corrected beam (a + chi h) for an isotropic material."""
    G = E / (2 * (1 + nu))
    gam = 1.18 * E / G
    return math.sqrt(E / (11 * G) * (3 - 2 * (gam / (1 + gam)) ** 2))


def beam(E, b, h):
    """Second moment of area of one arm (m^4) and E I (N m^2)."""
    I = b * h ** 3 / 12
    return I, E * I


def prescribed(value, t):
    """Prescribed value at time t: a number, a linear ramp or a tabular value."""
    if not isinstance(value, dict):
        return float(value)
    kind = value.get('type')
    if kind == 'ramp':
        t0, t1 = float(value.get('t_start', 0.0)), float(value.get('t_end', 0.0))
        s = (1.0 if t >= t1 else 0.0) if t1 <= t0 else min(max((t - t0) / (t1 - t0), 0.0), 1.0)
        return float(value.get('start', 0.0)) + s * (float(value.get('end', 0.0)) - float(value.get('start', 0.0)))
    if kind == 'tabular':
        tab = np.asarray(value['table'], dtype=float)
        return float(np.interp(t, tab[:, 0], tab[:, 1]))
    raise ValueError(f'unsupported prescribed value {value!r}')


def dirichlet_residual(deck, mesh, u, t):
    """Largest |u - prescribed| over the displacement conditions at time t."""
    parts = [0.0]
    for bc in deck['boundary_conditions']['dirichlet']:
        if bc['field'] != 'displacement':
            continue
        rows = mesh.nsets[bc['region']]
        target = prescribed(bc['value'], t)
        for c in bc.get('components') or ['x', 'y', 'z']:
            parts.append(np.abs(u[rows, _AXIS[c]] - target).max())
    return float(np.max(parts))


def _cards(deck):
    el = next(m for m in deck['materials'] if m.get('Elastic'))
    coh = next(m for m in deck['materials'] if m.get('Cohesive'))
    return el['Elastic'], coh['Cohesive']


def _finite(*arrays):
    """True when every value of every array is finite."""
    return all(bool(np.all(np.isfinite(np.asarray(a, dtype=float)))) for a in arrays)


def _nonfinite(v):
    return isinstance(v, (float, np.floating)) and not math.isfinite(v)


def block_nonfinite(rows):
    """Rows whose observed value, reference or error is NaN or infinite, returned as blocked rows."""
    out = []
    for r in rows:
        if r['observed'] is not None and any(_nonfinite(r[k]) for k in ('observed', 'reference', 'error')):
            ref = None if _nonfinite(r['reference']) else r['reference']
            why = f"non-finite value in the run data (observed {r['observed']}, reference {r['reference']})"
            if r['note']:
                why += '; ' + r['note']
            r = blocked(r['quantity'], r['units'], ref, r['error_metric'], r['threshold'], why, r['position'],
                        r['time_s'], r['variant'], r['source'])
        out.append(r)
    return out


def _check_deck(spec, deck):
    """Refuse a deck whose material values differ from the case; warnings for the law and K_n."""
    par = spec['parameters']
    el, coh = _cards(deck)
    check_deck_values({'E': (el.get('E'), par['E_Pa']), 'nu': (el.get('nu'), par['nu']),
                       'G_Ic': (coh.get('G_Ic'), par['GIc_J_m2']), 'G_IIc': (coh.get('G_IIc'), par['GIIc_J_m2']),
                       'sigma_n': (coh.get('sigma_n'), par['sigma_n_Pa']),
                       'sigma_s': (coh.get('sigma_s'), par['sigma_s_Pa'])})
    warnings = []
    if coh.get('law', 'bk') != 'bilinear':
        warnings.append(f"cohesive law {coh.get('law', 'bk')!r}; the mode I reference assumes 'bilinear'")
    K = float(coh['K_n'])
    if not np.isclose(K, float(par['K_N_m3']), rtol=1e-12):
        warnings.append(f"interface stiffness K_n = {K:g} Pa/m differs from the case value {par['K_N_m3']:g} "
                        f"(study variant)")
    return K, warnings


def _geometry(mesh, qconn, qsets, dims, block):
    """Mesh geometry checked against the case dimensions; returns (dx, modelled width, a0).
    `block` is the deck's mesh.cohesive_block, the element set of the bottom cohesive faces."""
    x, y, z = mesh.coords.T
    bottom = qsets.get(block) if block else None
    if bottom is None or len(bottom) == 0:
        raise ValueError(f'mesh has no cohesive element set {block!r} (deck mesh.cohesive_block)')
    a0 = float(x[qconn[bottom]].min())
    got = {'span_or_length': float(np.ptp(x)), 'arm_thickness': float(z.max()), 'initial_crack': a0}
    diff = [f'{k}: mesh {v!r}, case {dims[k]!r}' for k, v in got.items()
            if not np.isclose(v, float(dims[k]), rtol=1e-9, atol=0.0)]
    if diff or not np.isclose(z.min(), -float(dims['arm_thickness']), rtol=1e-9, atol=0.0):
        raise ValueError('mesh geometry differs from the case: ' + '; '.join(diff or ['lower arm thickness']))
    width = float(np.ptp(y))
    if not (np.isclose(width, float(dims['width']) / 2, rtol=1e-9) or np.isclose(width, float(dims['width']), rtol=1e-9)):
        raise ValueError(f'modelled width {width} m is neither the case width nor half of it')
    dx = float(np.diff(np.unique(np.round(x, 12))).min())
    return dx, width, a0


def load(run_dir, case_spec, mesh_file=None, allow_partial=False):
    """Deck, mesh, cohesive faces, results, probes, run_info, case parameters and warnings."""
    run_dir = Path(run_dir)
    spec = load_case(case_spec)
    deck = io.read_yaml(run_dir / 'resolved.yaml')
    if float(deck['mesh'].get('scale_factor', 1.0)) != 1.0:
        raise ValueError('mesh.scale_factor other than 1.0 is not supported by the extractors')
    path, warnings = mesh_path(run_dir, deck, mesh_file)
    mesh, qconn, qsets = read_mesh(path)
    res = io.read_results(run_dir, ['displacement'])
    if res.missing_steps:
        warnings.append(f'{len(res.missing_steps)} steps listed in manifest.json have no step folder')
    warnings += check_fields(mesh, res)
    pr = read_probes(run_dir / 'probes.csv')
    info_path = run_dir / 'run_info.json'
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    total = float(deck['solver']['time']['total'])
    t_last = float(pr['time_s'][-1])
    if not t_last >= total * (1 - 1e-9):
        msg = f'probes end at t = {t_last} s, before the total time {total} s ({info.get("status", "no status")})'
        if not allow_partial:
            raise ValueError(msg)
        warnings.append(msg)
    return dict(spec=spec, deck=deck, mesh=mesh, qconn=qconn, qsets=qsets, res=res, probes=pr, info=info,
                mesh_file=path), warnings


def peak(pr, factor):
    """((index into the step >= 0 rows, full-width force, opening, time) of the largest upper-line
    force, ''), or (None, reason) when there is no usable peak: no load step, a non-finite force,
    opening or time, a largest force that is not positive, or the largest force at the last row."""
    sel = pr['step'] >= 0
    P = factor * pr['P_upper_N'][sel]
    d, t = pr['opening_m'][sel], pr['time_s'][sel]
    if len(P) == 0:
        return None, 'no load step in probes.csv'
    if not _finite(P, d, t):
        return None, 'non-finite force, opening or time in probes.csv'
    i = int(np.argmax(P))
    if not P[i] > 0:
        return None, 'the largest force is not positive'
    if i == len(P) - 1:
        return None, 'the force is largest at the last recorded step (no peak)'
    return (i, float(P[i]), float(d[i]), float(t[i])), ''


def extract(run_dir, case_spec, conventions=None, mesh_file=None, allow_partial=False):
    data, warnings = load(run_dir, case_spec, mesh_file, allow_partial)
    spec, deck, mesh, pr = data['spec'], data['deck'], data['mesh'], data['probes']
    par, acc = spec['parameters'], spec['proposed_acceptance']
    dims = par['proposed_dimensions_m']
    E, nu, GIc = float(par['E_Pa']), float(par['nu']), float(par['GIc_J_m2'])
    K, deck_warnings = _check_deck(spec, deck)
    warnings += deck_warnings
    dx, width, a0 = _geometry(mesh, data['qconn'], data['qsets'], dims, deck['mesh'].get('cohesive_block'))
    b, h = float(dims['width']), float(dims['arm_thickness'])
    fac = b / width
    I, EI = beam(E, b, h)
    chi = root_rotation_chi(E, nu)
    ah = chi * h
    Ep = E / (1 - nu ** 2)
    sel = pr['step'] >= 0
    if not sel.any():
        raise ValueError('probes.csv holds no load step')
    step, t = pr['step'][sel].astype(int), pr['time_s'][sel]
    delta, P = pr['opening_m'][sel], fac * pr['P_upper_N'][sel]
    P_low = fac * pr['P_lower_N'][sel]
    dmax, a = pr['damage_max'][sel], pr['a_m'][sel]
    conv = pr['converged'][sel]
    rows = []
    pos = 'load line, full width'
    tag = f'dx={dx:.4g} m, {len(step)} steps, K_n={K:.3g} Pa/m'

    # Initial compliance from the steps before the first damage.
    C_ref = 2 * a0 ** 3 / (3 * EI)
    C_corr = 2 * (a0 + ah) ** 3 / (3 * EI)
    C_plate = 2 * (a0 + ah) ** 3 / (3 * Ep * I)
    lim_c = acc['compliance_error_pct_max']
    lin = (dmax <= 0.0) & (P > 0)
    if not _finite(delta, P, dmax):
        rows.append(blocked('initial_compliance', 'm/N', C_ref, 'scalar_pct', lim_c,
                            'non-finite opening, force or damage in probes.csv', pos, source=SRC))
    elif not lin.any():
        why = 'no load step with positive force before the first cohesive damage'
        rows.append(blocked('initial_compliance', 'm/N', C_ref, 'scalar_pct', lim_c, why, pos, source=SRC))
    else:
        C0 = float(np.sum(delta[lin] * P[lin]) / np.sum(P[lin] ** 2))
        n = int(lin.sum())
        base = f'{n} steps before the first damage, opening / force by least squares through the origin; {tag}'
        rows.append(metric('initial_compliance', 'm/N', C0, C_ref, 'scalar_pct', scalar_pct(C0, C_ref), lim_c, pos,
                           note=base + f'; beam theory omits root rotation and shear (corrected beam {C_corr:.6g} '
                                       f'm/N, chi = {chi:.4f})', source=SRC))
        rows.append(metric('initial_compliance', 'm/N', C0, C_corr, 'scalar_pct', scalar_pct(C0, C_corr), None, pos,
                           variant='corrected_beam', note=base + f'; a0 + chi h, chi = {chi:.4f}', source=SRC_CORR))
        rows.append(metric('initial_compliance', 'm/N', C0, C_plate, 'scalar_pct', scalar_pct(C0, C_plate), None, pos,
                           variant='corrected_beam_plate_modulus',
                           note=base + '; a0 + chi h and E / (1 - nu^2), the wide-arm limit', source=SRC_CORR))

    # Peak force against the toughness-limited beam load at a0.
    Pc, Pc_corr = math.sqrt(GIc * b * EI) / a0, math.sqrt(GIc * b * EI) / (a0 + ah)
    pk, pk_why = peak(pr, fac)
    if pk is None:
        rows.append(blocked('peak_force', 'N', Pc, 'scalar_pct', None, pk_why, pos, source=SRC))
        rows.append(blocked('peak_force', 'N', Pc_corr, 'scalar_pct', None, pk_why, pos, variant='corrected_beam',
                            source=SRC_CORR))
    else:
        i_pk, P_pk, d_pk, t_pk = pk
        note = f'largest sampled force, opening {d_pk:.6g} m; P_c = sqrt(G_Ic b E I) / a; no limit in the case; {tag}'
        rows.append(metric('peak_force', 'N', P_pk, Pc, 'scalar_pct', scalar_pct(P_pk, Pc), None, pos, t_pk,
                           note=note, source=SRC))
        rows.append(metric('peak_force', 'N', P_pk, Pc_corr, 'scalar_pct', scalar_pct(P_pk, Pc_corr), None, pos, t_pk,
                           variant='corrected_beam', note=note + f'; a0 + chi h, chi = {chi:.4f}', source=SRC_CORR))
    rows.append(blocked('peak_force_change', '%', 0.0, 'scalar_pct', acc['resolved_peak_change_pct_max'],
                        'needs two runs; see tools/compare_v06a.py', pos))

    # Energy at the last step.
    last = {k: float(v[-1]) for k, v in pr.items()}
    lim_w = acc['work_error_pct_max']
    A_full, A_eq = fac * last['A_full_m2'], fac * last['A_eq_m2']
    D_glob = fac * (last['W_ext_J'] - last['E_bulk_J'] - last['E_coh_J'])
    D_full, D_loc = fac * last['D_full_J'], fac * last['D_local_J']
    t_end = last['time_s']
    pos_i = 'cohesive interface, full width'
    ref_full = GIc * A_full
    if A_full <= 0:
        why = 'no fully separated cohesive point at the last step'
        rows.append(blocked('dissipated_energy', 'J', 0.0, 'scalar_pct', lim_w, why, pos_i, t_end,
                            'local_fully_separated', SRC))
        rows.append(blocked('dissipated_energy', 'J', 0.0, 'scalar_pct', None, why, pos_i, t_end,
                            'global_fully_separated', SRC))
    else:
        area_note = (f'fully separated area {A_full:.6g} m^2 '
                     f'(damage >= {data["info"].get("damage_full", "unknown threshold")})')
        if math.isnan(D_full):
            rows.append(blocked('dissipated_energy', 'J', ref_full, 'scalar_pct', lim_w,
                                'per-point work is NaN; it needs the nodal (newton_cotes) cohesive rule', pos_i,
                                t_end, 'local_fully_separated', SRC))
        else:
            rows.append(metric('dissipated_energy', 'J', D_full, ref_full, 'scalar_pct', scalar_pct(D_full, ref_full),
                               lim_w, pos_i, t_end, 'local_fully_separated',
                               note='traction integrated against relative separation over the fully separated points; '
                                    + area_note, source=SRC))
        rows.append(metric('dissipated_energy', 'J', D_glob, ref_full, 'scalar_pct', scalar_pct(D_glob, ref_full),
                           None, pos_i, t_end, 'global_fully_separated',
                           note='external work minus elastic energy of arms and interface; also holds the partial '
                                'dissipation of the process zone, so it exceeds G_Ic times the fully separated area; '
                                'no limit (the limited global check is global_equivalent_area); ' + area_note,
                           source=SRC))
    err_model = float(np.max(pr['damage_model_err'][sel]))
    if A_eq <= 0:
        rows.append(blocked('dissipated_energy', 'J', 0.0, 'scalar_pct', lim_w, 'no cohesive point past onset',
                            pos_i, t_end, 'global_equivalent_area', SRC))
    elif not err_model <= DAMAGE_MODEL_TOL:
        rows.append(blocked('dissipated_energy', 'J', GIc * A_eq, 'scalar_pct', lim_w,
                            f'damage and max_delta do not follow the linear-softening relation (largest difference '
                            f'{err_model:.3g}); the equivalent area is not defined', pos_i, t_end,
                            'global_equivalent_area', SRC))
    else:
        rows.append(metric('dissipated_energy', 'J', D_glob, GIc * A_eq, 'scalar_pct', scalar_pct(D_glob, GIc * A_eq),
                           lim_w, pos_i, t_end, 'global_equivalent_area',
                           note=f'external work minus elastic energy against G_Ic times the area weighted by '
                                f'(dmax - d0) / (df - d0), {A_eq:.6g} m^2', source=SRC))
    if not math.isnan(D_loc):
        rows.append(metric('dissipated_energy', 'J', D_glob, D_loc, 'scalar_pct',
                           scalar_pct(D_glob, D_loc) if D_loc != 0 else None, None, pos_i, t_end,
                           'global_against_local', note='global balance against the sum of local dissipation '
                                                        'over all cohesive points; no limit in the case'))
    W_ext, closure = fac * last['W_ext_J'], fac * (last['E_bulk_J'] + last['W_coh_J'])
    rows.append(metric('external_work_closure', 'J', W_ext, closure, 'scalar_pct',
                       scalar_pct(W_ext, closure) if closure != 0 else None, None, pos, t_end,
                       note='external work against arm energy plus work done on the interface; differs by the '
                            'work of the free-DOF residual; no limit in the case'))

    # Energy release rate from beam theory during propagation.
    if pk is None:
        prop = np.zeros_like(P, dtype=bool)
        post_ok = True
    else:
        prop = (np.arange(len(P)) > pk[0]) & (a > a0 + 1.5 * dx) & (conv > 0)
        after = slice(pk[0] + 1, None)
        post_ok = _finite(a[after], conv[after], pr['pz_elements_row_min'][sel][after])
    if not post_ok:
        rows.append(blocked('energy_release_rate', 'J/m^2', GIc, 'scalar_pct', None,
                            'non-finite crack length, convergence flag or process zone after the peak', pos,
                            source=SRC))
    elif not prop.any():
        why = 'no converged step after the peak with the front past a0 + 1.5 dx'
        rows.append(blocked('energy_release_rate', 'J/m^2', GIc, 'scalar_pct', None, why, pos, source=SRC))
    else:
        G = P[prop] ** 2 * a[prop] ** 2 / (b * EI)
        Gc = P[prop] ** 2 * (a[prop] + ah) ** 2 / (b * EI)
        for g, v, src, extra in ((G, '', SRC, ''), (Gc, 'corrected_beam', SRC_CORR, f'; a + chi h, chi = {chi:.4f}')):
            m = float(g.mean())
            rows.append(metric('energy_release_rate', 'J/m^2', m, GIc, 'scalar_pct', scalar_pct(m, GIc), None, pos,
                               variant=v, note=f'mean of P^2 a^2 / (b E I) over {int(prop.sum())} propagation steps, '
                                               f'range {g.min():.4g} to {g.max():.4g}; a is the last fully damaged '
                                               f'point and lags the effective tip; no limit in the case' + extra,
                               source=src))

    # Active process zone.
    lim_pz = acc['min_process_zone_elements']
    nz_row = pr['pz_elements_row_min'][sel]
    if pk is None:
        rows.append(blocked('process_zone_elements', '1', lim_pz, 'shortfall', 0.0, pk_why, 'cohesive front',
                            variant='at_peak'))
    elif not (dmax[pk[0]] > 0):
        rows.append(blocked('process_zone_elements', '1', lim_pz, 'shortfall', 0.0, 'no damage at the peak',
                            'cohesive front', variant='at_peak'))
    elif not math.isfinite(float(nz_row[pk[0]])):
        rows.append(blocked('process_zone_elements', '1', lim_pz, 'shortfall', 0.0,
                            'non-finite process zone at the peak', 'cohesive front', variant='at_peak'))
    else:
        n_pk = float(nz_row[pk[0]])
        rows.append(metric('process_zone_elements', '1', n_pk, lim_pz, 'shortfall', max(0.0, lim_pz - n_pk), 0.0,
                           'cohesive front', pk[3], 'at_peak',
                           note=f'(largest x with damage > 0 minus a) / dx, smallest over the width rows; '
                                f'error is the shortfall below the minimum; dx = {dx:.4g} m'))
    if not post_ok:
        rows.append(blocked('process_zone_elements', '1', lim_pz, 'shortfall', 0.0,
                            'non-finite crack length, convergence flag or process zone after the peak',
                            'cohesive front', variant='propagation_min'))
    elif prop.any():
        n_min = float(nz_row[prop].min())
        rows.append(metric('process_zone_elements', '1', n_min, lim_pz, 'shortfall', max(0.0, lim_pz - n_min), 0.0,
                           'cohesive front', variant='propagation_min',
                           note='smallest value over the propagation steps used for the energy release rate'))

    # Equilibrium checks.
    Pmax = float(np.abs(P).max())
    if not (math.isfinite(Pmax) and Pmax > 0):
        why = 'upper-line force non-finite, or zero at every step'
        rows.append(blocked('force_balance', '%', 0.0, 'peak_normalized_pct', None, why, pos))
        rows.append(blocked('free_residual', '1', 0.0, 'peak_normalized', None, why))
    else:
        bal = float(100 * np.abs(P + P_low).max() / Pmax)
        rows.append(metric('force_balance', '%', bal, 0.0, 'peak_normalized_pct', bal, None, pos,
                           note='largest |P_upper + P_lower| over the steps divided by the largest |P_upper|; '
                                'no limit in the case'))
        rres = float(fac * np.max(pr['residual_free_N'][sel]) / Pmax)
        rows.append(metric('free_residual', '1', rres, 0.0, 'peak_normalized', rres, None,
                           note='largest 2-norm of the internal force over the free DOFs divided by the peak force'))
    n_bad = int((~(conv > 0)).sum())  # a NaN flag counts as unconverged
    cuts = int(np.nansum(pr['cuts'][sel]))
    rows.append(metric('unconverged_steps', '1', float(n_bad), 0.0, 'count', float(n_bad), None,
                       note=f'steps reported unconverged by the solver (kept as stagnated); {cuts} cut-backs in total'))
    if n_bad:
        warnings.append(f'{n_bad} load steps reported unconverged by the solver')

    # Onset and crack growth (no limits in the case).
    hot = np.where(dmax > 0)[0]
    if len(hot):
        k = int(hot[0])
        rows.append(metric('damage_onset_force', 'N', float(P[k]), None, 'none', None, position=pos,
                           time_s=float(t[k]), note=f'first step with cohesive damage, opening {delta[k]:.6g} m'))
    a_lefm = math.sqrt(3 * EI * delta[-1] / (2 * math.sqrt(GIc * b * EI)))
    rows.append(metric('crack_length_end', 'm', float(a[-1]), a_lefm, 'scalar_pct', scalar_pct(float(a[-1]), a_lefm),
                       None, 'cohesive front', float(t[-1]),
                       note=f'beam theory at the final opening; corrected beam gives {a_lefm - ah:.6g} m; '
                            f'smallest over the width rows {pr["a_row_min_m"][sel][-1]:.6g} m'))

    # Dirichlet conditions and probe opening against the written displacement.
    res = data['res']
    up, lo = mesh.nsets['upper_line'], mesh.nsets['lower_line']
    if res.steps:
        bc = largest(dirichlet_residual(deck, mesh, s.fields['displacement'], s.time) for s in res.steps)
        rows.append(metric('dirichlet_residual_displacement', 'm', bc, 0.0, 'abs', bc, time_s=res.steps[-1].time,
                           note='largest |u - prescribed| over the written steps', source='resolved.yaml dirichlet'))
    else:
        rows.append(blocked('dirichlet_residual_displacement', 'm', 0.0, 'abs', None, 'no written step',
                            source='resolved.yaml dirichlet'))
    by_step = {int(s): k for k, s in enumerate(step)}
    diffs = [abs(float(s.fields['displacement'][up, 2].mean() - s.fields['displacement'][lo, 2].mean())
                 - float(delta[by_step[s.step]])) for s in res.steps if s.step in by_step]
    if diffs:
        mis = largest(diffs)
        rows.append(metric('probe_opening_mismatch', 'm', mis, 0.0, 'abs', mis,
                           note=f'probe opening against the written displacement at {len(diffs)} written steps'))
    else:
        rows.append(blocked('probe_opening_mismatch', 'm', 0.0, 'abs', None, 'no written step matches a probe row'))
        warnings.append('no written step matches a probe row')

    series = [dict(step=int(step[k]), time_s=float(t[k]), opening_m=float(delta[k]), P_full_N=float(P[k]),
                   P_lower_full_N=float(P_low[k]), a_m=float(a[k]), a_row_min_m=float(pr['a_row_min_m'][sel][k]),
                   pz_elements_row_min=float(nz_row[k]), damage_max=float(dmax[k]),
                   D_global_J=float(fac * (pr['W_ext_J'][sel][k] - pr['E_bulk_J'][sel][k] - pr['E_coh_J'][sel][k])),
                   D_full_J=float(fac * pr['D_full_J'][sel][k]), A_full_m2=float(fac * pr['A_full_m2'][sel][k]),
                   G_beam_J_m2=float(P[k] ** 2 * a[k] ** 2 / (b * EI)) if prop[k] else None,
                   converged=bool(conv[k] > 0)) for k in range(len(step))]
    return result('V06a', 'verification', block_nonfinite(rows), warnings, series={'probes': series})


def compare_peaks(run_a, run_b, case_spec, allow_partial=False):
    """Peak-force change of run_a against run_b (the finer or more resolved run), full width.
    Returns metric rows: the change in percent with the case limit, and the peak openings. Both
    decks must carry the case material values (ValueError otherwise). The change is blocked when
    a run has no usable peak (see peak) or an unconverged step at or before its peak; warnings of
    reading either run are added to the note."""
    spec = load_case(case_spec)
    dims = spec['parameters']['proposed_dimensions_m']
    lim = spec['proposed_acceptance']['resolved_peak_change_pct_max']
    peaks, labels, why, notes = [], [], [], []
    for run in (run_a, run_b):
        name = Path(run).name
        data, warns = load(run, spec, allow_partial=allow_partial)
        _, deck_warns = _check_deck(spec, data['deck'])
        _, width, _ = _geometry(data['mesh'], data['qconn'], data['qsets'], dims,
                                data['deck']['mesh'].get('cohesive_block'))
        fac = float(dims['width']) / width
        info = data['info']
        labels.append(f"{name} (dx={info.get('dx_m')}, n_steps={info.get('n_steps')}, K={info.get('K_Pa_m')})")
        pk, reason = peak(data['probes'], fac)
        pr = data['probes']
        if pk is None:
            why.append(f'{name}: {reason}')
        elif not np.all(pr['converged'][pr['step'] >= 0][:pk[0] + 1] > 0):
            why.append(f'{name}: unconverged step at or before the peak')
        notes += [f'{name}: {w}' for w in warns + deck_warns]
        peaks.append(pk)
    variant = f'{labels[0]} against {labels[1]}'
    extra = ('; warnings: ' + '; '.join(notes)) if notes else ''
    if why:
        return [blocked('peak_force_change', '%', 0.0, 'scalar_pct', lim, '; '.join(why) + extra, variant=variant)]
    (_, Pa, da, ta), (_, Pb, db, tb) = peaks
    change = scalar_pct(Pa, Pb)
    rows = [metric('peak_force_change', '%', change, 0.0, 'scalar_pct', change, lim, 'load line, full width',
                   variant=variant, note=f'peak {Pa:.6g} N against {Pb:.6g} N' + extra, source='cases/V06a.yaml'),
            metric('peak_opening', 'm', da, db, 'scalar_pct', scalar_pct(da, db) if db != 0 else None, None,
                   'load line', variant=variant, note='opening at the sampled peak; no limit in the case')]
    return block_nonfinite(rows)
