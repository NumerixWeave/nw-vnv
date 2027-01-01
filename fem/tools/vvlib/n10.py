"""N10: large deflection of a 45-degree curved cantilever (NAFEMS 3DNLG-5, R0024), solid model.

Problem (mm, N, N/mm^2): centreline radius R = 100, opening angle 45 degrees, square section
1 x 1, E = 1e7, nu = 0. The root section is clamped; a dead end load Pz, normal to the plane of
the arc, grows to 3000. Geometry and frame are those of tools/mesh_n10.py: root centroid at the
origin, root tangent +y, centre of curvature (R, 0, 0), undeformed tip centroid
(R (1 - cos 45), R sin 45, 0).

Reference at Pz = 3000 (case reference, the Abaqus benchmark page for 3DNLG-5): tip displacement
(-25.06, -47.70, 68.46) mm, from Abaqus B32 beam elements. This is a vendor transcription and a
code-to-code target, and a solid compared with a beam is also a model comparison. The page frame
is not restated in the case; it is inferred: the tip stays within one arc length of the clamped
root only if the reference x and y displacements point back towards the root along the chord
(R (1 - cos 45), R sin 45). With the other in-plane assignment the tip would sit 84.3 mm from the
root, more than the 78.5 mm arc length; with this one it sits 72.3 mm away.

Independent check (no FE): for a small load the out-of-plane tip deflection of a curved
cantilever follows from Castigliano's theorem with bending moment M = P R sin psi and torque
T = P R (1 - cos psi) at angle psi from the tip:

    w = P R^3 [I1 / (E I) + I2 / (G J)] + P R alpha / (kappa G A),
    I1 = alpha / 2 - sin(2 alpha) / 4,   I2 = 3 alpha / 2 - 2 sin(alpha) + sin(2 alpha) / 4,

with I = h^4 / 12, the Saint-Venant torsion constant J = beta h^4 of a square (beta = 0.14058),
G = E / (2 (1 + nu)) and the shear coefficient kappa = 10 (1 + nu) / (12 + 11 nu). The in-plane
tip displacement is zero to first order. A solid differs from this by the warping the clamp
holds near the root and by shear and curvature corrections, each well below 1 % here; the
extractor reports the difference without a case limit.

Reads a run folder written by tools/run_n10.py: resolved.yaml, run_info.json and probes.csv (one
row per load step at the converged state). Tip centroid = sum of w_a x_a over the tip face with
the consistent face weights, which is the area centroid of the face. Reactions are the internal
forces at the clamped nodes; moments are taken about the origin with current positions.
"""
import csv
import json
import math
from pathlib import Path

import numpy as np

from . import io, v02
from .common import blocked, load_case, metric, result, scalar_pct

SRC = 'cases/N10.yaml reference (Abaqus 3DNLG-5, B32 beams; vendor transcription)'
SRC_CAST = 'Castigliano, curved cantilever under an out-of-plane end load (vvlib/n10.py)'
RADIUS_MM, ANGLE_RAD, SIDE_MM = 100.0, 0.25 * math.pi, 1.0
E_MODULUS, POISSON = 1.0e7, 0.0
P_MAX = 3000.0
# Tip displacement at Pz = 3000 (mm), case reference, transcribed from the Abaqus benchmark page.
REFERENCE_TIP_MM = (-25.06, -47.70, 68.46)
PROBE_COLUMNS = ('step', 'time_s', 'load_factor', 'pz_N', 'tip_x_mm', 'tip_y_mm', 'tip_z_mm', 'tip_ux_mm',
                 'tip_uy_mm', 'tip_uz_mm', 'tip_node_uz_mm', 'reaction_x_N', 'reaction_y_N', 'reaction_z_N',
                 'reaction_mx_Nmm', 'reaction_my_Nmm', 'reaction_mz_Nmm', 'load_mx_Nmm', 'load_my_Nmm',
                 'load_mz_Nmm', 'force_balance_rel', 'moment_balance_rel', 'residual_free_N', 'converged',
                 'iterations', 'newton_residual', 'substeps', 'cuts')
_BOOL = {'True': 1.0, 'False': 0.0, 'true': 1.0, 'false': 0.0}


def tip_reference_position(R=RADIUS_MM, angle=ANGLE_RAD):
    """Undeformed tip centroid (mm) in the mesh frame."""
    return np.array([R * (1.0 - math.cos(angle)), R * math.sin(angle), 0.0])


def torsion_beta(aspect=1.0, terms=50):
    """Saint-Venant torsion factor beta, J = beta b t^3, of a rectangle b x t with b / t = aspect >= 1:
    beta = (1 - (192 / pi^5) (t / b) sum_{n odd} tanh(n pi b / (2 t)) / n^5) / 3."""
    s = sum(math.tanh(n * math.pi * aspect / 2.0) / n ** 5 for n in range(1, 2 * terms, 2))
    return (1.0 - 192.0 / math.pi ** 5 / aspect * s) / 3.0


def castigliano_tip_deflection(P, R=RADIUS_MM, angle=ANGLE_RAD, h=SIDE_MM, E=E_MODULUS, nu=POISSON, shear=True):
    """Linear out-of-plane tip deflection (mm) of the curved cantilever under end load P (N): bending,
    torsion and, with `shear`, Timoshenko shear (module docstring)."""
    a = float(angle)
    G = E / (2.0 * (1.0 + nu))
    EI, GJ = E * h ** 4 / 12.0, G * torsion_beta() * h ** 4
    i1 = a / 2.0 - math.sin(2.0 * a) / 4.0
    i2 = 1.5 * a - 2.0 * math.sin(a) + math.sin(2.0 * a) / 4.0
    w = P * R ** 3 * (i1 / EI + i2 / GJ)
    if shear:
        w += P * R * a / ((10.0 * (1.0 + nu) / (12.0 + 11.0 * nu)) * G * h * h)
    return w


def load_factor(t, total):
    """Fraction of the end load at load time t: linear from 0 at t = 0 to 1 at t = total, held after."""
    return float(min(max(float(t) / float(total), 0.0), 1.0))


def resultants(x, f, origin=(0.0, 0.0, 0.0)):
    """(force (3,), moment (3,) about `origin`) of nodal forces f (N, 3) at positions x (N, 3)."""
    x, f = np.asarray(x, dtype=float), np.asarray(f, dtype=float)
    return f.sum(axis=0), np.cross(x - np.asarray(origin, dtype=float), f).sum(axis=0)


def tip_centroid(x, weights):
    """Weighted centroid sum w_a x_a / sum w_a of positions x (N, 3); weights (N,) zero off the face."""
    w = np.asarray(weights, dtype=float)
    return (w[:, None] * np.asarray(x, dtype=float)).sum(axis=0) / w.sum()


def _read_csv(path):
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    return {k: np.array([_BOOL[r[k]] if r[k] in _BOOL else float(r[k]) if r[k] != '' else np.nan for r in rows],
                        dtype=float) for k in rows[0]}


def load(run_dir, case_spec, allow_partial=False):
    """Probes, run_info, resolved deck and case of a run folder."""
    run_dir = Path(run_dir)
    spec = load_case(case_spec)
    deck = io.read_yaml(run_dir / 'resolved.yaml')
    info = json.loads((run_dir / 'run_info.json').read_text())
    pr = _read_csv(run_dir / 'probes.csv')
    if not pr or not np.any(pr['step'] >= 0):
        raise ValueError('probes.csv holds no load step')
    total = float(deck['solver']['time']['total'])
    if float(pr['time_s'][-1]) < total * (1 - 1e-9) and not allow_partial:
        raise ValueError(f"run ends at t = {pr['time_s'][-1]:g} before the total time {total:g}; partial run")
    return dict(spec=spec, deck=deck, info=info, probes=pr)


def material(deck):
    """(E, nu) of the single Elastic card, or (E, nu) at small strain of a neo-Hookean card."""
    if len(deck['materials']) != 1:
        raise ValueError('the deck must hold exactly one material card')
    card = deck['materials'][0]
    if card.get('Elastic'):
        return float(card['Elastic']['E']), float(card['Elastic']['nu'])
    he = card.get('HyperElastic') or {}
    if he.get('model', 'neo_hookean') == 'neo_hookean' and he:
        mu, k = float(he['mu']), float(he['kappa'])
        return 9 * k * mu / (3 * k + mu), (3 * k - 2 * mu) / (2 * (3 * k + mu))
    raise ValueError('the material card is neither Elastic nor a neo-Hookean HyperElastic card')


def extract(run_dir, case_spec, conventions=None, mesh_file=None, allow_partial=False):
    data = load(run_dir, case_spec, allow_partial)
    spec, deck, info, pr = data['spec'], data['deck'], data['info'], data['probes']
    acc = spec['proposed_acceptance']
    lim = float(acc['tip_curve_error_pct_max'])
    warnings = []
    E, nu = material(deck)
    if not (math.isclose(E, E_MODULUS, rel_tol=1e-9) and abs(nu - POISSON) < 1e-12):
        warnings.append(f'material E = {E:g}, nu = {nu:g} differs from the benchmark (1e7, 0)')
    p_max = float(info['p_max_N'])
    tag = (f"arc {info.get('n_arc')}, section {info.get('n_sec')}, {info.get('element')}, "
           f"{info.get('material')}, {info.get('n_steps')} steps, Pz max {p_max:g}")
    sel = np.flatnonzero(pr['step'] >= 0)
    last = int(sel[-1])
    rows = []
    t_last = float(pr['time_s'][last])
    conv = '' if pr['converged'][last] > 0 else '; last step not converged'
    pos = 'tip face centroid'
    u = np.array([pr['tip_ux_mm'][last], pr['tip_uy_mm'][last], pr['tip_uz_mm'][last]])
    reached = math.isclose(float(pr['pz_N'][last]), P_MAX, rel_tol=1e-9)
    ref = np.array(REFERENCE_TIP_MM)
    note = ('code-to-code target (Abaqus B32 beam) and a solid-against-beam model comparison; judge after the '
            'mesh, step and material trends (tools/compare_n10.py); ' + tag + conv)
    if not info.get('linear_check'):
        for k, name in enumerate(('x', 'y', 'z')):
            q = f'tip_displacement_{name}'
            if not reached:
                rows.append(blocked(q, 'mm', float(ref[k]), 'scalar_pct', lim,
                                    f"last load step reaches Pz = {pr['pz_N'][last]:g}, not {P_MAX:g}", pos, t_last,
                                    'Pz=3000', SRC))
            elif np.isfinite(u[k]):
                rows.append(metric(q, 'mm', float(u[k]), float(ref[k]), 'scalar_pct', scalar_pct(u[k], ref[k]), lim,
                                   pos, t_last, 'Pz=3000', note, SRC))
            else:
                rows.append(blocked(q, 'mm', float(ref[k]), 'scalar_pct', lim, 'non-finite displacement', pos,
                                    t_last, 'Pz=3000', SRC))
        if reached and np.all(np.isfinite(u)):
            err = 100.0 * float(np.linalg.norm(u - ref) / np.linalg.norm(ref))
            rows.append(metric('tip_displacement_vector', 'mm', float(np.linalg.norm(u)), float(np.linalg.norm(ref)),
                               'vector_rel_l2_pct', err, lim, pos, t_last, 'Pz=3000',
                               '|u - u_ref| / |u_ref|; ' + note, SRC))
        if 'tip_node_uz_mm' in pr and np.isfinite(pr['tip_node_uz_mm'][last]):
            uz_n = float(pr['tip_node_uz_mm'][last])
            rows.append(metric('tip_centroid_node_minus_face_centroid_z', 'mm', uz_n - float(u[2]), 0.0, 'abs',
                               abs(uz_n - float(u[2])), None, 'tip_centroid node', t_last,
                               f'Pz={pr["pz_N"][last]:g}', 'size of the section distortion at the tip; no limit; ' +
                               tag))

    # Castigliano check on the first load step (meaningful when that load is small).
    first = int(sel[0])
    P1 = float(pr['pz_N'][first])
    w_ref = castigliano_tip_deflection(P1)
    w1 = float(pr['tip_uz_mm'][first])
    small = w_ref / RADIUS_MM
    rows.append(metric('linear_tip_deflection', 'mm', w1, w_ref, 'scalar_pct', scalar_pct(w1, w_ref), None, pos,
                       float(pr['time_s'][first]), f'Pz={P1:g} (first step)',
                       f'w / R = {small:.2g}; geometric nonlinearity enters at order (w / R)^2, so the row is a '
                       'linear check only when that is small (run_n10.py --linear-check); no case limit; ' + tag,
                       SRC_CAST))
    inplane = float(np.hypot(pr['tip_ux_mm'][first], pr['tip_uy_mm'][first]))
    rows.append(metric('linear_tip_inplane_over_deflection', '1', inplane / abs(w1) if w1 else None, 0.0, 'abs',
                       inplane / abs(w1) if w1 else None, None, pos, float(pr['time_s'][first]),
                       f'Pz={P1:g} (first step)', 'in-plane tip displacement over the deflection; zero to first '
                       'order; no case limit; ' + tag))

    fb = float(np.nanmax(pr['force_balance_rel'][sel]))
    mb = float(np.nanmax(pr['moment_balance_rel'][sel]))
    rows.append(metric('reaction_force_balance', '1', fb, 0.0, 'abs', fb, None, 'root against end load',
                       note='largest |R + P| / |P| over the steps; ' + tag))
    rows.append(metric('reaction_moment_balance', '1', mb, 0.0, 'abs', mb, None, 'root against end load',
                       note='largest |M_R + M_P| / (|P| R alpha) over the steps, moments about the root centroid; '
                            + tag))
    unconv = int(np.sum(pr['converged'][sel] <= 0))
    rows.append(metric('unconverged_steps', '1', unconv, 0, 'count', unconv, None,
                       note=f'of {len(sel)} load steps; ' + tag))

    fd = v02.read_fd(Path(run_dir) / 'fd_check.csv')
    if fd:
        for p in sorted(set(int(v) for v in fd['probe'])):
            m = fd['probe'] == p
            errs = fd['rel_error'][m]
            t = float(fd['time_s'][m][0])
            var = f"probe {p}: step {int(fd['step'][m][0])}, load factor {fd['theta_rad'][m][0]:.6g}"
            if not np.isfinite(errs).any():
                rows.append(blocked('tangent_min_relative_Kv_error', '1', 0.0, 'min_rel_l2', None,
                                    'no finite error in the sweep', variant=var, time_s=t))
                continue
            j = int(np.nanargmin(errs))
            rows.append(metric('tangent_min_relative_Kv_error', '1', float(errs[j]), 0.0, 'min_rel_l2',
                               float(errs[j]), None, 'free degrees of freedom', t, var,
                               f"centred difference against K v, best at eps {fd['eps_relative'][m][j]:g}; the TL "
                               'SVK tangent with geometric stiffness is the exact Jacobian under a dead load, so '
                               'round-off size is expected; no case limit; ' + tag))

    cols = ('step', 'time_s', 'load_factor', 'pz_N', 'tip_x_mm', 'tip_y_mm', 'tip_z_mm', 'tip_ux_mm', 'tip_uy_mm',
            'tip_uz_mm', 'reaction_x_N', 'reaction_y_N', 'reaction_z_N', 'reaction_mx_Nmm', 'reaction_my_Nmm',
            'reaction_mz_Nmm', 'converged')
    series = [{c: (bool(pr[c][k] > 0) if c == 'converged' else int(pr[c][k]) if c == 'step' else float(pr[c][k]))
               for c in cols} for k in sel]
    return result('N10', str(info.get('material', 'svk')), rows, warnings, series={'tip_history': series})


def trend_table(runs):
    """One row per run: discretisation, material and the tip displacement and its errors at the
    last step. `runs` is a list of (name, extract() output, run_info)."""
    out = []
    for name, ext, info in runs:
        by = {r['quantity']: r for r in ext['metrics']}
        row = dict(run=name, element=info.get('element'), n_arc=info.get('n_arc'), n_sec=info.get('n_sec'),
                   material=info.get('material'), n_steps=info.get('n_steps'), p_max_N=info.get('p_max_N'))
        for k in 'xyz':
            r = by.get(f'tip_displacement_{k}')
            row[f'u{k}_mm'] = None if r is None else r['observed']
            row[f'u{k}_err_pct'] = None if r is None else r['error']
        r = by.get('tip_displacement_vector')
        row['vector_err_pct'] = None if r is None else r['error']
        r = by.get('linear_tip_deflection')
        row['linear_err_pct'] = None if r is None else r['error']
        out.append(row)
    out.sort(key=lambda r: (str(r['element']), str(r['material']), r['n_sec'] or 0, r['n_steps'] or 0,
                            r['n_arc'] or 0))
    return out
