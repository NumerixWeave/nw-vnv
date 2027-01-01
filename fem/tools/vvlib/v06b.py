"""V06b: mode II end-notched flexure with a cohesive interface, verification part. The
extraction also serves V06c (mixed-mode bending, vvlib/v06c.py), with the lever columns.

Reads a run folder written by tools/run_v06b.py or tools/run_v06c.py: resolved.yaml, the mesh it
names, results/ (npz displacement), probes.csv (one row per load step, quantities of the
modelled half width) and run_info.json. Every force, energy and area is reported for the full
width: the modelled values times b / (modelled width).

References.
- Compliance: the independent linear elastic solve of vvlib/flexure.py on the run's own arm mesh
  (bonded part tied, notch faces in unilateral frictionless contact, no cohesive law), at the
  initial crack length. V06b: midspan deflection over midspan load. V06c: rigid-lever load-point
  deflection over lever load, both from the hinge and saddle motion. The case limit applies to
  the initial compliance of the run against it. Beam theory (and the corrected beam) is an
  asymptotic check without a limit.
- Energy release rate during propagation: G = P^2 (dC/da) / (2 b) with C(a) from a sweep of the
  independent solve over crack lengths, fitted by a cubic in a (vvlib.flexure.fit_compliance),
  and a from inverting that fit at the measured compliance (the effective crack length)
  or the cohesive front; reference G_IIc (V06b) or the Benzeggagh-Kenane toughness at the
  measured energy mix of the front (V06c). No limit in the case.
- Dissipation (case limit): the traction work over the fully separated interface points. V06b:
  against G_IIc times the fully separated area. V06c: against the rate-independent law integrated
  along the written opening paths of the same points (vvlib/cohesive_path.py), because the mix of
  a point changes while it opens and the law's dissipation then depends on the path. The sum over
  the points of area times G_c(m_p), m_p = D_II / (D_I + D_II) the point's own measured energy
  mix, and the other toughness assignments are reported without a limit. compare_viscosity extrapolates the
  ratio of the two to zero cohesive viscosity from two runs that differ only in eta_visc.
- Mode mix: the measured energy mix of the fully separated points at the last step, against 1
  (V06b) or the target mode fraction of the run (V06c); the independent VCCT mode fraction at
  the initial crack length is reported beside it.

Crack length a: x of the last fully separated intact point (damage >= run_info damage_full),
a0 while there is none. Peak load: the largest load before a reaches L, where both specimens are
loaded; past it G / P^2 falls with a and the load rises again. Active process zone: from a to
the largest x with damage > 0, counted in elements of size dx; the smallest value over the
width rows is used.

A run whose probes do not reach the deck's total time is refused (ValueError) unless
allow_partial is set. A quantity whose data hold NaN or infinite values is a blocked row. The
independent solve needs scipy.
"""
import json
import math
from pathlib import Path

import numpy as np

from . import cohesive_path, flexure, io
from .common import blocked, check_deck_values, check_fields, largest, load_case, mesh_path, metric, result, scalar_pct
from .v06a import block_nonfinite, dirichlet_residual, read_mesh, read_probes

SRC_FE = 'independent linear elastic solve on the run mesh (vvlib/flexure.py)'
SRC_BEAM = 'beam theory (vvlib/flexure.py)'
SWEEP_STEP = 2.5e-3  # m between the crack lengths of the compliance sweep
SPEC = {
    'V06b': dict(load='P_N', disp='deflection_m', pos='midspan load line, full width', drive='load_line'),
    'V06c': dict(load='P_N', disp='w_lever_rigid_m', pos='lever load point (rigid lever), full width',
                 drive='lever_load'),
}


def _cards(deck):
    el = next(m for m in deck['materials'] if m.get('Elastic') and 0 in m.get('regions', [0]))
    coh = next(m for m in deck['materials'] if m.get('Cohesive'))
    return el['Elastic'], coh['Cohesive']


def _finite(*arrays):
    return all(bool(np.all(np.isfinite(np.asarray(a, dtype=float)))) for a in arrays)


def check_deck(spec, deck):
    """Refuse a deck whose material values differ from the case; warnings for the law and K."""
    par = spec['parameters']
    el, coh = _cards(deck)
    check_deck_values({'E': (el.get('E'), par['E_Pa']), 'nu': (el.get('nu'), par['nu']),
                       'G_Ic': (coh.get('G_Ic'), par['GIc_J_m2']), 'G_IIc': (coh.get('G_IIc'), par['GIIc_J_m2']),
                       'sigma_n': (coh.get('sigma_n'), par['sigma_n_Pa']),
                       'sigma_s': (coh.get('sigma_s'), par['sigma_s_Pa'])})
    warnings = []
    if coh.get('law', 'bk') != 'bk' or not np.isclose(float(coh.get('bk_eta', 1.0)), float(par['bk_eta'])):
        warnings.append(f"cohesive law {coh.get('law', 'bk')!r} with bk_eta {coh.get('bk_eta', 1.0)}; the case "
                        f"names the Benzeggagh-Kenane law with exponent {par['bk_eta']}")
    K = float(coh['K_n'])
    if not np.isclose(K, float(par['K_N_m3']), rtol=1e-12):
        warnings.append(f"interface stiffness K_n = {K:g} Pa/m differs from the case value {par['K_N_m3']:g} "
                        f"(study variant)")
    if not np.isclose(float(coh['K_s']), K, rtol=1e-12):
        warnings.append('K_s differs from K_n: the law then blends the toughness at the opening ratio, not at '
                        'the energy mix')
    return K, warnings


def geometry(mesh, qconn, qsets, dims, block):
    """Mesh geometry of the arms checked against the case; returns (dx, modelled width, a0)."""
    arms = np.unique(mesh.conn[mesh.elsets['region_0']] if 'region_0' in mesh.elsets else mesh.conn)
    x, y, z = mesh.coords[arms].T
    bottom = qsets.get(block) if block else None
    if bottom is None or len(bottom) == 0:
        raise ValueError(f'mesh has no cohesive element set {block!r} (deck mesh.cohesive_block)')
    a0 = float(mesh.coords[qconn[bottom], 0].min())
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
    """Deck, mesh, cohesive faces, results, probes, run_info, case and warnings of a run folder."""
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


def peak(pr, factor, column='P_N', a_limit=None):
    """((index into the step >= 0 rows, full-width load, time) of the largest load, ''), or
    (None, reason): no load step, a non-finite load, time or crack length, a largest load that is
    not positive, or the largest load at the last row searched.

    With a_limit (m) the search stops at the first row whose crack front a_m reaches a_limit.
    Both specimens are loaded at x = L; once the front passes it, G / P^2 falls with the crack
    length and the load rises again, so a later maximum is not the initiation peak."""
    sel = pr['step'] >= 0
    P, t = factor * pr[column][sel], pr['time_s'][sel]
    if len(P) == 0:
        return None, 'no load step in probes.csv'
    if not _finite(P, t):
        return None, 'non-finite load or time in probes.csv'
    n, why_last = len(P), 'the load is largest at the last recorded step (no peak)'
    if a_limit is not None:
        a = pr['a_m'][sel]
        if not _finite(a):
            return None, 'non-finite crack length in probes.csv'
        past = np.flatnonzero(a >= a_limit)
        if len(past) and past[0] == 0:
            return None, f'the crack front is at or past x = {a_limit:.4g} m from the first load step'
        if len(past):
            n = int(past[0])
            why_last = (f'the load is largest at the last step before the crack front reaches x = {a_limit:.4g} m '
                        f'(no peak before the load introduction)')
    i = int(np.argmax(P[:n]))
    if not P[i] > 0:
        return None, 'the largest load is not positive'
    if i == n - 1:
        return None, why_last
    return (i, float(P[i]), float(t[i])), ''


def reference(case_id, model, a0, L, c=None, sweep_step=SWEEP_STEP):
    """Independent solve: compliance (m/N, modelled width) and VCCT mode fraction at a0, and the
    compliance sweep with its cubic fit (flexure.fit_compliance). The sweep runs from a0 - 4
    steps to below 0.95 L."""
    step = max(model.dx, round(sweep_step / model.dx) * model.dx)
    grid = np.arange(a0 - 4 * step, 0.95 * L + 1e-12, step)
    grid = grid[(grid > 2 * model.dx) & (grid <= 0.95 * L + 1e-12)]

    def one(a):
        if case_id == 'V06b':
            r = flexure.enf(model, a)
            GI, GII = r['G_I_per_P2'], r['G_II_per_P2']
        else:
            r = flexure.mmb(model, a, c, L)
            GI, GII = r['G_I'], r['G_II']
        return r['C'], GII / (GI + GII) if GI + GII > 0 else float('nan'), r['contact_pairs']

    C0, mix0, contact0 = one(a0)
    Cs = np.array([one(a)[0] for a in grid])
    fit = flexure.fit_compliance(grid, Cs)
    return dict(C_a0=C0, mix_a0=mix0, contact_a0=contact0, a_grid=grid, C_grid=Cs, fit=fit)


def extract(run_dir, case_spec, conventions=None, mesh_file=None, allow_partial=False, case_id='V06b', model=None):
    """Metric rows of a V06b (or V06c, case_id='V06c') run; `model` may pass a prepared
    flexure.Model of the run mesh (the tests do)."""
    data, warnings = load(run_dir, case_spec, mesh_file, allow_partial)
    spec, deck, mesh, pr, info = data['spec'], data['deck'], data['mesh'], data['probes'], data['info']
    cs = SPEC[case_id]
    par, acc = spec['parameters'], spec['proposed_acceptance']
    dims = par['proposed_dimensions_m']
    E, nu = float(par['E_Pa']), float(par['nu'])
    GIc, GIIc, eta = float(par['GIc_J_m2']), float(par['GIIc_J_m2']), float(par['bk_eta'])
    K, deck_warnings = check_deck(spec, deck)
    warnings += deck_warnings
    dx, width, a0 = geometry(mesh, data['qconn'], data['qsets'], dims, deck['mesh'].get('cohesive_block'))
    b, h, L = float(dims['width']), float(dims['arm_thickness']), float(dims['span_or_length']) / 2
    fac = b / width
    c = None
    if case_id == 'V06c':
        if 'c_m' not in info:
            raise ValueError('run_info.json does not give the lever arm c_m')
        c = float(info['c_m'])
        target = float(info.get('mode_fraction_target', float('nan')))
    else:
        target = 1.0
    sel = pr['step'] >= 0
    if not sel.any():
        raise ValueError('probes.csv holds no load step')
    step, t = pr['step'][sel].astype(int), pr['time_s'][sel]
    P = fac * pr[cs['load']][sel]
    w = pr[cs['disp']][sel]
    dmax, a = pr['damage_max'][sel], pr['a_m'][sel]
    conv = pr['converged'][sel]
    pos, pos_i = cs['pos'], 'cohesive interface, full width'
    tag = f'dx={dx:.4g} m, {len(step)} steps, K_n={K:.3g} Pa/m' + (f', c={c:.5g} m' if c is not None else '')
    rows = []

    if model is None:
        model = flexure.Model.from_mesh(mesh, data['qconn'], data['qsets'], E, nu)
    ref = reference(case_id, model, a0, L, c)
    C_ref = ref['C_a0'] / fac
    fit = dict(ref['fit'], p=ref['fit']['p'] / fac)  # full-width compliance
    chi = flexure.chi(E, nu)
    if case_id == 'V06b':
        C_beam = flexure.enf_compliance_beam(a0, L, E, b, h)
        C_corr = flexure.enf_compliance_beam(a0, L, E, b, h, 0.42 * chi * h)
    else:
        C_beam = flexure.mmb_beam(1.0, a0, c, L, E, b, h)['C']
        C_corr = None

    # Initial compliance from the steps before the first damage.
    lim_c = acc['compliance_error_pct_max']
    lin = (dmax <= 0.0) & (P > 0)
    if not _finite(w, P, dmax):
        rows.append(blocked('initial_compliance', 'm/N', C_ref, 'scalar_pct', lim_c,
                            'non-finite deflection, load or damage in probes.csv', pos, source=SRC_FE))
    elif not lin.any():
        rows.append(blocked('initial_compliance', 'm/N', C_ref, 'scalar_pct', lim_c,
                            'no load step with positive load before the first cohesive damage', pos, source=SRC_FE))
    else:
        C0 = float(np.sum(w[lin] * P[lin]) / np.sum(P[lin] ** 2))
        base = f'{int(lin.sum())} steps before the first damage, least squares through the origin; {tag}'
        rows.append(metric('initial_compliance', 'm/N', C0, C_ref, 'scalar_pct', scalar_pct(C0, C_ref), lim_c, pos,
                           note=base + f'; reference with {ref["contact_a0"]} notch pairs in contact', source=SRC_FE))
        rows.append(metric('initial_compliance', 'm/N', C0, C_beam, 'scalar_pct', scalar_pct(C0, C_beam), None, pos,
                           variant='beam_theory', note=base + '; asymptotic check', source=SRC_BEAM))
        if C_corr is not None:
            rows.append(metric('initial_compliance', 'm/N', C0, C_corr, 'scalar_pct', scalar_pct(C0, C_corr), None,
                               pos, variant='corrected_beam', note=base + f'; a + 0.42 chi h, chi = {chi:.4f}',
                               source=SRC_BEAM))

    # Peak load against the toughness-limited load of the independent compliance slope at a0.
    Gc_target = flexure.bk(target, GIc, GIIc, eta) if math.isfinite(target) else float('nan')
    dCda0 = float(flexure.compliance_slope(fit, a0))
    P_lefm = math.sqrt(2 * b * Gc_target / dCda0) if dCda0 > 0 and math.isfinite(Gc_target) else float('nan')
    pk, pk_why = peak(pr, fac, cs['load'], a_limit=L)
    if pk is None:
        rows.append(blocked('peak_force', 'N', P_lefm, 'scalar_pct', None, pk_why, pos, source=SRC_FE))
    else:
        i_pk, P_pk, t_pk = pk
        rows.append(metric('peak_force', 'N', P_pk, P_lefm, 'scalar_pct', scalar_pct(P_pk, P_lefm), None, pos, t_pk,
                           note=f'largest sampled load before the crack front reaches x = L; drop to the last '
                                f'step {100 * (1 - float(P[-1]) / P_pk):.3g} %; reference sqrt(2 b G_c / (dC/da)) '
                                f'at a0 with G_c = '
                                f'{Gc_target:.6g} J/m^2 (LEFM, no process zone); no limit in the case; {tag}',
                           source=SRC_FE))
    rows.append(blocked('peak_force_change', '%', 0.0, 'scalar_pct', acc['resolved_peak_change_pct_max'],
                        f'needs two runs; see tools/compare_{case_id.lower()}.py', pos))

    # Energy at the last step.
    last = {k: float(v[-1]) for k, v in pr.items()}
    lim_w = acc['work_error_pct_max']
    limited = 'local_path_integral' if case_id == 'V06c' else 'local_fully_separated'  # row that carries the limit
    A_full = fac * last['A_full_m2']
    D_full, D_glob = fac * last['D_full_J'], fac * (last['W_ext_J'] - last['E_bulk_J'] - last['E_coh_J'])
    mix_f = last['mix_full']
    t_end = last['time_s']
    if A_full <= 0:
        why = 'no fully separated cohesive point at the last step'
        rows.append(blocked('dissipated_energy', 'J', 0.0, 'scalar_pct', lim_w, why, pos_i, t_end,
                            limited, 'cases/' + case_id + '.yaml reference'))
    elif math.isnan(D_full):
        rows.append(blocked('dissipated_energy', 'J', 0.0, 'scalar_pct', lim_w,
                            'per-point work is NaN; it needs the nodal (newton_cotes) cohesive rule', pos_i, t_end,
                            limited))
    else:
        area_note = (f'fully separated area {A_full:.6g} m^2 (damage >= {info.get("damage_full", "unknown")}); '
                     f'energy mix of these points {mix_f:.4g} (range {last["mix_min_full"]:.4g} to '
                     f'{last["mix_max_full"]:.4g})')
        G_point = fac * last['Gc_full_J']
        if case_id == 'V06b':
            refs = [('local_fully_separated', GIIc * A_full, lim_w, 'against G_IIc times the area'),
                    ('local_bk_point_mix', G_point, None, 'against the BK toughness at each point\'s mix')]
        else:
            rows.append(path_row(run_dir, data, fac * last['D_full_J'], fac, lim_w, pos_i, t_end, area_note))
            refs = [('local_fully_separated', G_point, None, 'against the BK toughness at each point\'s own mix'),
                    ('local_bk_front_mix', flexure.bk(mix_f, GIc, GIIc, eta) * A_full, None,
                     'against the BK toughness at the mix of all fully separated points'),
                    ('local_bk_target_mix', Gc_target * A_full, None, 'against the BK toughness at the target mix')]
        for variant, rv, lim, how in refs:
            rows.append(metric('dissipated_energy', 'J', D_full, rv, 'scalar_pct', scalar_pct(D_full, rv), lim, pos_i,
                               t_end, variant, note='traction integrated against relative separation over the fully '
                                                    f'separated points, {how}; ' + area_note,
                               source=f'cases/{case_id}.yaml reference'))
        rows.append(metric('dissipated_energy', 'J', D_glob, refs[0][1], 'scalar_pct', scalar_pct(D_glob, refs[0][1]),
                           None, pos_i, t_end, 'global_fully_separated',
                           note='external work minus elastic energy of solids and cohesive faces; also holds the '
                                'partial dissipation of the process zone; no limit; ' + area_note))
    D_loc = fac * last['D_local_J']
    if math.isfinite(D_loc) and D_loc > 0 and A_full > 0:
        rows.append(metric('dissipated_energy', 'J', D_glob, D_loc, 'scalar_pct', scalar_pct(D_glob, D_loc), None,
                           pos_i, t_end, 'global_against_local',
                           note='global balance against the local dissipation of all intact points; no limit'))
    D_pre = fac * last['D_precrack_J']
    rows.append(metric('contact_dissipation', 'J', D_pre, 0.0, 'abs', abs(D_pre), None, 'notch faces, full width',
                       t_end, note='traction work minus held energy of the pre-cracked faces (frictionless contact, '
                                   'so zero up to the trapezoidal error); no limit'))
    W_ext, closure = fac * last['W_ext_J'], fac * (last['E_bulk_J'] + last['W_coh_J'])
    rows.append(metric('external_work_closure', 'J', W_ext, closure, 'scalar_pct',
                       scalar_pct(W_ext, closure) if closure != 0 else None, None, pos, t_end,
                       note='external work against solid energy plus work on the cohesive faces; no limit'))

    # Mode mix.
    mix_note = (f'D_II / (D_I + D_II) of the fully separated points at the last step; independent VCCT mode '
                f'fraction at a0 {ref["mix_a0"]:.4g}; no limit')
    if not math.isfinite(mix_f):
        rows.append(blocked('front_mode_fraction', '1', target, 'abs', None,
                            'no fully separated point with dissipated work at the last step; ' + mix_note,
                            'fully separated points', t_end))
    else:
        rows.append(metric('front_mode_fraction', '1', mix_f, target, 'abs',
                           abs(mix_f - target) if math.isfinite(target) else None, None, 'fully separated points',
                           t_end, note=mix_note))

    # Energy release rate from the compliance calibration during propagation.
    if pk is None:
        prop = np.zeros_like(P, dtype=bool)
    else:
        prop = (np.arange(len(P)) > pk[0]) & (a > a0 + 1.5 * dx) & (a < 0.95 * L) & (conv > 0) & (P > 0)
    G_ref = GIIc if case_id == 'V06b' else (flexure.bk(mix_f, GIc, GIIc, eta) if math.isfinite(mix_f) else Gc_target)
    if not prop.any():
        rows.append(blocked('energy_release_rate', 'J/m^2', G_ref, 'scalar_pct', None,
                            'no converged step after the peak with the front between a0 + 1.5 dx and 0.95 L', pos,
                            source=SRC_FE))
    else:
        a_eff = flexure.crack_from_compliance(fit, w[prop] / P[prop])
        for variant, aa, what in (('compliance_crack', a_eff, 'a from the measured compliance through the fit'),
                                  ('front_crack', a[prop], 'a the last fully separated point')):
            G = P[prop] ** 2 * flexure.compliance_slope(fit, aa) / (2 * b)
            G = G[np.isfinite(G)]
            if not len(G):
                rows.append(blocked('energy_release_rate', 'J/m^2', G_ref, 'scalar_pct', None,
                                    'the measured compliance lies outside the fitted crack-length range', pos,
                                    variant=variant, source=SRC_FE))
                continue
            mG = float(np.mean(G))
            rows.append(metric('energy_release_rate', 'J/m^2', mG, G_ref, 'scalar_pct', scalar_pct(mG, G_ref), None,
                               pos, variant=variant,
                               note=f'mean of P^2 (dC/da) / (2 b) over {len(G)} propagation steps, range '
                                    f'{G.min():.4g} to {G.max():.4g}; {what}; cubic C(a) fitted to '
                                    f'{len(ref["a_grid"])} crack lengths from {fit["a_min"]:.4g} to '
                                    f'{fit["a_max"]:.4g} m, largest residual {100 * fit["residual"]:.3g} %; no limit',
                               source=SRC_FE))

    # Active process zone.
    lim_pz = acc['min_process_zone_elements']
    nz_row = pr['pz_elements_row_min'][sel]
    if pk is None:
        rows.append(blocked('process_zone_elements', '1', lim_pz, 'shortfall', 0.0, pk_why, 'cohesive front',
                            variant='at_peak'))
    elif not (dmax[pk[0]] > 0) or not math.isfinite(float(nz_row[pk[0]])):
        rows.append(blocked('process_zone_elements', '1', lim_pz, 'shortfall', 0.0,
                            'no damage or a non-finite process zone at the peak', 'cohesive front', variant='at_peak'))
    else:
        n_pk = float(nz_row[pk[0]])
        rows.append(metric('process_zone_elements', '1', n_pk, lim_pz, 'shortfall', max(0.0, lim_pz - n_pk), 0.0,
                           'cohesive front', pk[2], 'at_peak',
                           note=f'(largest x with damage > 0 minus a) / dx, smallest over the width rows; dx = {dx:.4g} m'))
    if prop.any():
        if not _finite(nz_row[prop]):
            rows.append(blocked('process_zone_elements', '1', lim_pz, 'shortfall', 0.0,
                                'non-finite process zone during propagation', 'cohesive front',
                                variant='propagation_min'))
        else:
            n_min = float(nz_row[prop].min())
            rows.append(metric('process_zone_elements', '1', n_min, lim_pz, 'shortfall', max(0.0, lim_pz - n_min),
                               0.0, 'cohesive front', variant='propagation_min',
                               note='smallest value over the propagation steps used for the energy release rate'))

    # Equilibrium, lever and contact checks.
    Pmax = float(np.abs(P).max())
    R = fac * (pr['R_left_N'][sel] + pr['R_right_N'][sel])
    if not (math.isfinite(Pmax) and Pmax > 0):
        why = 'load non-finite, or zero at every step'
        rows.append(blocked('force_balance', '%', 0.0, 'peak_normalized_pct', None, why, pos))
        rows.append(blocked('free_residual', '1', 0.0, 'peak_normalized', None, why))
    else:
        bal = float(100 * np.abs(R - P).max() / Pmax)
        rows.append(metric('force_balance', '%', bal, 0.0, 'peak_normalized_pct', bal, None, pos,
                           note='largest |support reactions - load| over the steps divided by the largest load; '
                                'no limit'))
        rres = float(fac * np.max(pr['residual_free_N'][sel]) / Pmax)
        rows.append(metric('free_residual', '1', rres, 0.0, 'peak_normalized', rres, None,
                           note='largest 2-norm of the internal force over the free DOFs divided by the peak load'))
        if case_id == 'V06c':
            Fs, Fh = fac * pr['F_saddle_N'][sel], fac * pr['F_hinge_N'][sel]
            ok = Fs > 0.05 * float(np.abs(Fs).max())
            ratio = c / (c + L)
            if ok.any():
                dev = np.abs(Fh[ok] / Fs[ok] - ratio)
                err = float(100 * dev.max() / ratio)
                # The probe takes F_hinge = F_saddle - P, so the lever balance about the hinge,
                # F_saddle x_s = P (L + c), places the saddle resultant at x_s.
                shift = (c + L) * (1 - Fh[ok] / Fs[ok]) - L
                k = int(np.argmax(dev))
                rows.append(metric('lever_force_ratio', '%', err, 0.0, 'scalar_pct', err, None, 'hinge and saddle',
                                   note=f'largest |F_hinge / F_saddle - c / (c + L)| / (c / (c + L)) in percent, '
                                        f'c / (c + L) = {ratio:.5g}, over {int(ok.sum())} steps with a saddle force '
                                        f'above 5 % of its largest; at that step the lever balance puts the saddle '
                                        f'resultant at x = L {shift[k]:+.3g} m ({shift[k] / dx:+.2f} dx; the saddle '
                                        f'faces span L - dx to L + dx); no limit'))
    gap = pr['gap_min_m'][sel]
    rows.append(metric('notch_overlap', 'm', float(-min(0.0, float(np.nanmin(gap)))), 0.0, 'abs',
                       float(-min(0.0, float(np.nanmin(gap)))), None, 'notch faces',
                       note=f'largest penalty overlap of the notch faces over the steps; largest contact force '
                            f'{fac * float(np.nanmax(pr["contact_force_N"][sel])):.4g} N (full width); no limit'))
    n_bad = int((~(conv > 0)).sum())
    cuts = int(np.nansum(pr['cuts'][sel]))
    rows.append(metric('unconverged_steps', '1', float(n_bad), 0.0, 'count', float(n_bad), None,
                       note=f'steps reported unconverged by the solver (kept as stagnated); {cuts} cut-backs in total'))
    if n_bad:
        warnings.append(f'{n_bad} load steps reported unconverged by the solver')
    hot = np.where(dmax > 0)[0]
    if len(hot):
        k = int(hot[0])
        rows.append(metric('damage_onset_force', 'N', float(P[k]), None, 'none', None, position=pos,
                           time_s=float(t[k]), note=f'first step with cohesive damage, deflection {w[k]:.6g} m'))
    rows.append(metric('crack_length_end', 'm', float(a[-1]), None, 'none', None, position='cohesive front',
                       time_s=float(t[-1]), note=f'smallest over the width rows {pr["a_row_min_m"][sel][-1]:.6g} m'))

    # Dirichlet conditions and probe deflection against the written displacement.
    res = data['res']
    if res.steps:
        bc = largest(dirichlet_residual(deck, mesh, s.fields['displacement'], s.time) for s in res.steps)
        rows.append(metric('dirichlet_residual_displacement', 'm', bc, 0.0, 'abs', bc, time_s=res.steps[-1].time,
                           note='largest |u - prescribed| over the written steps', source='resolved.yaml dirichlet'))
    else:
        rows.append(blocked('dirichlet_residual_displacement', 'm', 0.0, 'abs', None, 'no written step',
                            source='resolved.yaml dirichlet'))
    drive = mesh.nsets[cs['drive']]
    col = 'deflection_m' if case_id == 'V06b' else 'lever_disp_m'
    by_step = {int(s): k for k, s in enumerate(step)}
    diffs = [abs(-float(s.fields['displacement'][drive, 2].mean()) - float(pr[col][sel][by_step[s.step]]))
             for s in res.steps if s.step in by_step]
    if diffs:
        mis = largest(diffs)
        rows.append(metric('probe_deflection_mismatch', 'm', mis, 0.0, 'abs', mis,
                           note=f'probe {col} against the written displacement at {len(diffs)} written steps'))
    else:
        rows.append(blocked('probe_deflection_mismatch', 'm', 0.0, 'abs', None, 'no written step matches a probe row'))
        warnings.append('no written step matches a probe row')

    series = [dict(step=int(step[k]), time_s=float(t[k]), deflection_m=float(w[k]), P_full_N=float(P[k]),
                   a_m=float(a[k]), pz_elements_row_min=float(nz_row[k]), damage_max=float(dmax[k]),
                   D_full_J=float(fac * pr['D_full_J'][sel][k]), A_full_m2=float(fac * pr['A_full_m2'][sel][k]),
                   mix_full=float(pr['mix_full'][sel][k]), converged=bool(conv[k] > 0)) for k in range(len(step))]
    sweep = [dict(a_m=float(x), C_full_m_N=float(y / fac), C_fit_m_N=float(flexure.compliance_at(fit, x)))
             for x, y in zip(ref['a_grid'], ref['C_grid'])]
    return result(case_id, 'verification', block_nonfinite(rows), warnings,
                  series={'probes': series, 'compliance_sweep': sweep})


def path_row(run_dir, data, observed, fac, limit, pos, t_end, area_note):
    """Dissipation of the fully separated points against the rate-independent law integrated along
    their written opening paths (vvlib/cohesive_path.py). Blocked unless every load step was
    written and cohesive_final.npz is there."""
    def stop(why):
        return blocked('dissipated_energy', 'J', None, 'scalar_pct', limit, why, pos, t_end, 'local_path_integral')

    file = Path(run_dir) / 'cohesive_final.npz'
    if not file.exists():
        return stop('cohesive_final.npz not in the run folder')
    steps = data['res'].steps
    loaded = int(np.sum(data['probes']['step'] >= 0))
    if len(steps) != loaded:
        return stop(f'{len(steps)} displacement steps written for {loaded} load steps; the path needs all of them')
    _, card = _cards(data['deck'])
    try:
        with np.load(file) as z:
            points = {k: z[k] for k in ('x', 'y', 'area', 'damage')}
        got = cohesive_path.run_dissipation(data['mesh'], [s.fields['displacement'] for s in steps], points,
                                            cohesive_path.law_of(card), float(data['info'].get('damage_full', 1 - 1e-9)))
    except ValueError as e:
        return stop(str(e))
    ref = fac * got['energy']
    return metric('dissipated_energy', 'J', observed, ref, 'scalar_pct', scalar_pct(observed, ref), limit, pos, t_end,
                  'local_path_integral',
                  note='traction integrated against relative separation over the fully separated points, against the '
                       'rate-independent law on the written opening paths of the same points; the difference holds the '
                       f'viscosity and the solver error; the law leaves {got["short"]} of them just below full damage; '
                       + area_note, source='vvlib/cohesive_path.py')


def compare_peaks(run_a, run_b, case_spec, case_id='V06b', allow_partial=False):
    """Peak-load change of run_a against run_b (the finer or more resolved run), full width, with
    the case limit. Blocked when a run has no usable peak or an unconverged step at or before its
    peak. V06c runs must share the target mode fraction."""
    spec = load_case(case_spec)
    dims = spec['parameters']['proposed_dimensions_m']
    lim = spec['proposed_acceptance']['resolved_peak_change_pct_max']
    col = SPEC[case_id]['load']
    peaks, labels, why, notes, targets = [], [], [], [], []
    for run in (run_a, run_b):
        name = Path(run).name
        data, warns = load(run, spec, allow_partial=allow_partial)
        _, deck_warns = check_deck(spec, data['deck'])
        _, width, _ = geometry(data['mesh'], data['qconn'], data['qsets'], dims, data['deck']['mesh'].get('cohesive_block'))
        fac = float(dims['width']) / width
        info = data['info']
        targets.append(info.get('mode_fraction_target'))
        labels.append(f"{name} (dx={info.get('dx_m')}, n_steps={info.get('n_steps')}, K={info.get('K_Pa_m')}"
                      + (f", m={info.get('mode_fraction_target')}" if case_id == 'V06c' else '') + ')')
        pk, reason = peak(data['probes'], fac, col, a_limit=float(dims['span_or_length']) / 2)
        pr = data['probes']
        if pk is None:
            why.append(f'{name}: {reason}')
        elif not np.all(pr['converged'][pr['step'] >= 0][:pk[0] + 1] > 0):
            why.append(f'{name}: unconverged step at or before the peak')
        notes += [f'{name}: {w}' for w in warns + deck_warns]
        peaks.append(pk)
    if case_id == 'V06c' and targets[0] != targets[1]:
        raise ValueError(f'the runs are set for different mode fractions ({targets[0]} and {targets[1]})')
    variant = f'{labels[0]} against {labels[1]}'
    extra = ('; warnings: ' + '; '.join(notes)) if notes else ''
    if why:
        return [blocked('peak_force_change', '%', 0.0, 'scalar_pct', lim, '; '.join(why) + extra, variant=variant)]
    (_, Pa, ta), (_, Pb, tb) = peaks
    change = scalar_pct(Pa, Pb)
    rows = [metric('peak_force_change', '%', change, 0.0, 'scalar_pct', change, lim, SPEC[case_id]['pos'],
                   variant=variant, note=f'peak {Pa:.6g} N against {Pb:.6g} N' + extra, source=f'cases/{case_id}.yaml'),
            metric('peak_time', 's', ta, tb, 'scalar_pct', scalar_pct(ta, tb) if tb != 0 else None, None,
                   variant=variant, note='load time of the sampled peak (comparable only for the same load path); '
                                         'no limit in the case')]
    return block_nonfinite(rows)


# run_info.json entries two runs of the viscosity comparison must share (absent counts as equal).
SAME_RUN = ('dx_m', 'n_steps', 'K_Pa_m', 'nz', 'ny', 'mode_fraction_target', 'c_m', 'load_path', 'end_deflection_m',
            'end_lever_deflection_m', 'knee_deflection_m', 'knee_time_s')


def compare_viscosity(run_a, run_b, case_spec, case_id='V06b', allow_partial=False):
    """Dissipation over the fully separated points (last step) of two runs that differ only in
    Cohesive.eta_visc, extrapolated linearly in eta_visc to zero.

    The Duvaut-Lions viscosity makes the damage lag the rate-independent law, so a softening point
    carries more traction and dissipates more than its toughness; in stable growth the excess is
    first order in eta_visc times the damage rate. Each run gives r = D_full over the toughness
    work of the same points: G_IIc times their area (V06b), the BK toughness at each point's own
    mix (V06c). Rows: r of each run against 1 (no limit); r0 = r_b - eta_b (r_a - r_b) /
    (eta_a - eta_b) against 1, with the case limit for V06b and without one for V06c, whose law
    dissipates a path-dependent energy; and the viscous share r_b - r0 of run_b (no limit). Energy released by an unstable jump of the crack is dissipated by the viscosity
    whatever its size, so the extrapolation does not remove it: both runs then carry about the
    same excess. ValueError when the runs share eta_visc or differ in another SAME_RUN entry."""
    spec = load_case(case_spec)
    lim = spec['proposed_acceptance']['work_error_pct_max'] if case_id == 'V06b' else None
    GIIc = float(spec['parameters']['GIIc_J_m2'])
    got, names, infos, notes = [], [], [], []
    for run in (run_a, run_b):
        data, warns = load(run, spec, allow_partial=allow_partial)
        _, coh = _cards(data['deck'])
        last = {k: float(v[-1]) for k, v in data['probes'].items()}
        ref = GIIc * last['A_full_m2'] if case_id == 'V06b' else last['Gc_full_J']
        r = last['D_full_J'] / ref if ref > 0 and math.isfinite(ref) else float('nan')
        got.append((float(coh.get('eta_visc', 0.0)), r, float(last['time_s'])))
        names.append(Path(run).name)
        infos.append(data['info'])
        notes += [f'{Path(run).name}: {w}' for w in warns]
    diff = [k for k in SAME_RUN if infos[0].get(k) != infos[1].get(k)]
    if diff:
        raise ValueError('the runs differ in ' + ', '.join(f'{k} ({infos[0].get(k)} and {infos[1].get(k)})'
                                                          for k in diff))
    (ea, ra, _), (eb, rb, tb) = got
    if ea == eb:
        raise ValueError(f'both runs have eta_visc {ea}')
    variant = f'{names[0]} (eta_visc {ea:g}) and {names[1]} (eta_visc {eb:g})'
    extra = ('; warnings: ' + '; '.join(notes)) if notes else ''
    pos, src = 'cohesive interface, full width', f'cases/{case_id}.yaml reference'
    what = 'D_full over the toughness work of the fully separated points at the last step'
    rows = [metric('dissipation_ratio', '1', r, 1.0, 'scalar_pct', scalar_pct(r, 1.0), None, pos, t,
                   f'eta_visc={e:g}', note=f'{what}; {n}; no limit', source=src)
            for (e, r, t), n in zip(got, names)]
    if not (math.isfinite(ra) and math.isfinite(rb)):
        rows.append(blocked('dissipated_energy', '1', 1.0, 'scalar_pct', lim,
                            'no fully separated point with a finite toughness work in a run' + extra, pos,
                            variant='zero_viscosity'))
        return block_nonfinite(rows)
    r0 = rb - eb * (ra - rb) / (ea - eb)
    rows.append(metric('dissipated_energy', '1', r0, 1.0, 'scalar_pct', scalar_pct(r0, 1.0), lim, pos, tb,
                       'zero_viscosity', note=f'{what}, extrapolated linearly in eta_visc to zero from {variant}; '
                                              f'valid for stable growth only' + extra, source=src))
    rows.append(metric('viscous_dissipation_share', '%', 100 * (rb - r0), 0.0, 'abs', abs(100 * (rb - r0)), None,
                       pos, tb, f'eta_visc={eb:g}', note=f'r - r0 of {names[1]} in percent of the toughness work; '
                                                         f'no limit'))
    return block_nonfinite(rows)
