"""N08: plane-strain rigid punch (R0026 NL5A), half model one brick layer deep, pushed down by a
prescribed displacement of the punch footprint.

A run folder holds resolved.yaml, mesh.inp, probes.csv (one row per accepted load step, written
by tools/run_n08.py), run_status.json and results/ (npz step folders). The block fills
0 <= x <= W, 0 <= y <= H, 0 <= z <= t with x = 0 the symmetry plane and the punch on the top
surface over 0 <= x <= a. Reactions in probes.csv are sums of the internal force over a node set
of the half model of depth t. The punch force reported here is the full-width force per unit
depth, P = -R_punch_y / (t * symmetry fraction) in N/m (positive in compression), and its
normalised form P / (2 a sigma0). The punch displacement d is the downward mean displacement of
the punch nodes.

The comparison with the authority curve uses only the integral force at the displacement stations
of the case, never pointwise values, so the stress singularity at the punch edge does not enter
it. The authority curve is read from a CSV file with columns punch_displacement_m and
reaction_normalized (lines starting with # are skipped); without it the station rows keep the
observed value and are blocked.

Independent checks:
- force balance: |R_punch_y + R_bottom_y| / |R_punch_y| at every accepted step;
- plastic zone growth: the plastic volume never decreases under the monotone punch displacement;
- plane-strain kinematics: u_z is zero and u_x, u_y agree on the two faces of the layer;
- elastic variant: punch stiffness against a NumPy/SciPy assembly of the same mesh with the
  solver's integration rule, linearity of the force over the steps, and
  sigma_zz = nu (sigma_xx + sigma_yy) at every Gauss point;
- perfect-plasticity variant: the mean punch pressure over k = sigma0 / sqrt(3) against the
  limit-analysis bounds of the same block (vvlib/limit_load.py; reported, no limit). The Prandtl
  value 2 + pi belongs to a half-space and is not the reference: a block of height 4 a on rollers
  collapses at about two thirds of it.
"""
import csv
import json
import math
from pathlib import Path

import numpy as np

from . import fem, io
from .common import blocked, check_deck_values, load_case, mesh_path, metric, result
from .conventions import missing, resolve

CASE_ID = 'N08'
SRC_CASE = 'cases/N08.yaml'
CONVERGED = ('converged', 'converged_at_floor')
PROBE_COLUMNS = ('probe', 'step', 'time_s', 'dt_s', 'u_punch_m', 'u_punch_target_m', 'reaction_punch_y_N',
                 'reaction_bottom_y_N', 'reaction_punch_x_N', 'reaction_sym_x_N', 'free_residual_max_N',
                 'plastic_volume_m3', 'plastic_points', 'max_peeq', 'newton_status', 'newton_iterations')
TEXT_COLUMNS = ('newton_status',)
MATERIAL_VARIANT = {'PowerLawSimp': 'bilinear', 'VoceHardening': 'perfect', 'Elastic': 'elastic'}

# Proposed limits of the independent checks; not part of the case file.
ELASTIC_STIFFNESS_REL_MAX = 1e-6
PLANE_STRAIN_REL_MAX = 1e-8
SRC_PROPOSED = 'tools/vvlib/n08.py (proposed)'

# (W / a, H / a) -> lower and upper bound of the limit pressure over k, from tools/bounds_n08.py.
LIMIT_BOUNDS = {(4.0, 4.0): (3.454, 3.573)}


# Probe file and reference curve ---------------------------------------------------------------

def append_probe(path, row):
    """Append one row to probes.csv, writing the header first when the file is new."""
    path = Path(path)
    new = not path.exists()
    with open(path, 'a', newline='') as f:
        w = csv.writer(f)
        if new:
            w.writerow(PROBE_COLUMNS)
        w.writerow(['' if row.get(k) is None else (repr(float(row[k])) if isinstance(row[k], float) else row[k])
                    for k in PROBE_COLUMNS])


def read_probes(path):
    """probes.csv as a dict of float arrays (NaN for empty cells) and lists for text columns."""
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    out = {}
    for k in PROBE_COLUMNS:
        cells = [r.get(k, '') for r in rows]
        out[k] = cells if k in TEXT_COLUMNS else np.array([float(c) if c not in ('', None) else math.nan
                                                           for c in cells])
    return out


def read_reference_curve(path):
    """Authority curve (d in m, normalised reaction) from a CSV file with columns
    punch_displacement_m and reaction_normalized; # lines are skipped. ValueError unless there
    are at least two rows with finite values and strictly increasing displacement."""
    with open(path, newline='') as f:
        rows = list(csv.DictReader(line for line in f if line.strip() and not line.lstrip().startswith('#')))
    try:
        d = np.array([float(r['punch_displacement_m']) for r in rows])
        p = np.array([float(r['reaction_normalized']) for r in rows])
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f'{path}: needs numeric columns punch_displacement_m and reaction_normalized ({e})')
    if len(d) < 2 or not (np.all(np.isfinite(d)) and np.all(np.isfinite(p))) or not np.all(np.diff(d) > 0):
        raise ValueError(f'{path}: needs two or more finite rows with strictly increasing displacement')
    return d, p


# Run geometry and the curve -------------------------------------------------------------------

def geometry(mesh):
    """W, H, a and depth t in m from the mesh: extents, and the largest x of the punch set."""
    x, y, z = mesh.coords.T
    return float(np.ptp(x)), float(np.ptp(y)), float(x[mesh.nsets['punch']].max()), float(np.ptp(z))


def curve(pr, depth, fraction, a, sigma0):
    """Punch displacement d (m, downward), full force per depth P (N/m) and P / (2 a sigma0)."""
    d = -pr['u_punch_m']
    P = -pr['reaction_punch_y_N'] / (depth * fraction)
    return d, P, P / (2.0 * a * sigma0)


def at(d, values, s):
    """Value at displacement s by linear interpolation with the origin (0, 0) prepended; None
    when s lies beyond the last accepted displacement."""
    if not len(d) or s > d[-1] * (1 + 1e-12) or not np.all(np.isfinite(values)):
        return None
    return float(np.interp(s, np.concatenate([[0.0], d]), np.concatenate([[0.0], values])))


def on_step(d, s, rtol=1e-9):
    """'' when station s is an accepted displacement, else a note that the value is interpolated."""
    return '' if np.any(np.abs(d - s) <= rtol * abs(s)) else '; interpolated between accepted steps'


def variant_of(deck):
    """Material variant of the deck: bilinear, perfect or elastic."""
    t = deck['materials'][0]['type']
    if t not in MATERIAL_VARIANT:
        raise ValueError(f'material type {t!r} is not one of the N08 variants')
    return MATERIAL_VARIANT[t]


def check_case_values(deck, par, mesh):
    """Raise ValueError when the deck or mesh differ from the case parameters."""
    mat = deck['materials'][0]
    E, Et = float(par['E_Pa']), float(par['tangent_modulus_Pa'])
    pairs = {'E': (mat['Elastic'].get('E'), E), 'nu': (mat['Elastic'].get('nu'), par['nu'])}
    v = variant_of(deck)
    if v != 'elastic':
        pairs['sigma0'] = (mat['Plastic'].get('sigma0'), par['sigma0_Pa'])
    if v == 'bilinear':
        pairs['K'] = (mat['Plastic'].get('K'), E * Et / (E - Et))
        pairs['n'] = (mat['Plastic'].get('n'), 1.0)
    W, H, a, _ = geometry(mesh)
    pairs.update(W=(W, par['half_width_m']), H=(H, par['height_m']), a=(a, par['punch_half_width_m']))
    check_deck_values(pairs)


# Independent elastic solve --------------------------------------------------------------------

_AXIS = {'x': 0, 'y': 1, 'z': 2}


def _prescribed(value, t):
    from .v04 import prescribed
    return prescribed(value, t)


def elastic_internal_force(mesh, deck, E, nu, t):
    """Internal force (N, 3) in N of the linear elastic solution of the deck's Dirichlet
    conditions at time t, assembled with NumPy and solved with SciPy on the mesh with the solver's
    integration rule (2x2x2 for HEX8 and HEX20). Raises ImportError without SciPy."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl

    n = mesh.conn.shape[1]
    xi, w = fem.solver_rule(n)
    _, detJ, dNdx = fem.geometry(mesh.coords[mesh.conn], xi)
    lam, mu = fem.lame_parameters(E, nu)
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[range(3), range(3)] += 2 * mu
    D[3:, 3:] = mu * np.eye(3)
    B = np.zeros(dNdx.shape[:2] + (6, 3 * n))
    for k in range(n):
        g = dNdx[:, :, k]
        for i in range(3):
            B[:, :, i, 3 * k + i] = g[..., i]
        for row, (i, j) in zip((3, 4, 5), ((0, 1), (1, 2), (0, 2))):
            B[:, :, row, 3 * k + i] = g[..., j]
            B[:, :, row, 3 * k + j] = g[..., i]
    Ke = np.einsum('eq,eqia,ij,eqjb->eab', detJ * w, B, D, B)
    dof = (3 * mesh.conn[:, :, None] + np.arange(3)).reshape(len(mesh.conn), -1)
    N = 3 * len(mesh.coords)
    K = sp.csr_matrix((Ke.ravel(), (np.repeat(dof, 3 * n, axis=1).ravel(), np.tile(dof, (1, 3 * n)).ravel())),
                      shape=(N, N))
    fixed = np.zeros(N, dtype=bool)
    u = np.zeros(N)
    for bc in deck['boundary_conditions']['dirichlet']:
        if bc['field'] != 'displacement':
            continue
        for c in bc.get('components', ['x', 'y', 'z']):
            idx = 3 * mesh.nsets[bc['region']] + _AXIS[c]
            fixed[idx] = True
            u[idx] = _prescribed(bc['value'], t)
    free = ~fixed
    u[free] = spl.spsolve(K[free][:, free].tocsc(), -K[free][:, fixed] @ u[fixed])
    return (K @ u).reshape(-1, 3)


# Fields of the final step ---------------------------------------------------------------------

def layer_mismatch(mesh, u):
    """Largest |u_x|, |u_y| difference between nodes at the same (x, y) on the faces z = 0 and
    z = t, and the largest |u_z| over all nodes, both in m."""
    z = mesh.coords[:, 2]
    t = float(np.ptp(z))
    tol = 1e-9 * max(float(np.ptp(mesh.coords[:, 0])), t)
    key = np.round(mesh.coords[:, :2] / tol).astype(np.int64)
    lo, hi = np.flatnonzero(np.abs(z) <= tol), np.flatnonzero(np.abs(z - t) <= tol)
    index = {tuple(k): r for r, k in zip(hi, key[hi])}
    pairs = [(r, index[tuple(key[r])]) for r in lo if tuple(key[r]) in index]
    if not pairs:
        return math.nan, float(np.abs(u[:, 2]).max())
    a, b = np.array(pairs).T
    return float(np.abs(u[a, :2] - u[b, :2]).max()), float(np.abs(u[:, 2]).max())


def plane_strain_stress_error(stress, nu, components):
    """max |sigma_zz - nu (sigma_xx + sigma_yy)| over all Gauss points divided by the largest
    stress component magnitude, for an elastic run. `stress` (..., 6) in solver storage order."""
    s = np.asarray(stress, dtype=float).reshape(-1, 6)
    c = {name: s[:, i] for i, name in enumerate(components)}
    scale = float(np.abs(s).max())
    return float(np.abs(c['zz'] - nu * (c['xx'] + c['yy'])).max()) / scale if scale > 0 else math.nan


# Extraction -----------------------------------------------------------------------------------

def _status(run_dir):
    p = Path(run_dir) / 'run_status.json'
    return json.loads(p.read_text()) if p.exists() else {}


def load(run_dir, mesh_file=None):
    """Resolved deck, mesh, probes, mesh path and warnings of a run folder."""
    run_dir = Path(run_dir)
    deck = io.read_yaml(run_dir / 'resolved.yaml')
    if float(deck['mesh'].get('scale_factor', 1.0)) != 1.0:
        raise ValueError('mesh.scale_factor other than 1.0 is not supported')
    path, warnings = mesh_path(run_dir, deck, mesh_file)
    mesh = io.read_inp(path, io.brick_type(path))
    if not (run_dir / 'probes.csv').exists():
        raise FileNotFoundError(f'{run_dir / "probes.csv"} not found; the run was not made with tools/run_n08.py')
    return deck, mesh, read_probes(run_dir / 'probes.csv'), path, warnings


def extract(run_dir, case_spec, conventions=None, mesh_file=None, reference_curve=None):
    spec = load_case(case_spec)
    par, acc = spec['parameters'], spec['proposed_acceptance']
    conv = resolve(conventions)
    run_dir = Path(run_dir)
    deck, mesh, pr, _, warnings = load(run_dir, mesh_file)
    check_case_values(deck, par, mesh)
    fem.check_jacobians(mesh.coords, mesh.conn)
    kind = variant_of(deck)
    status = _status(run_dir)
    W, H, a, depth = geometry(mesh)
    fraction, sigma0 = float(par['symmetry_fraction']), float(par['sigma0_Pa'])
    total = float(deck['solver']['time']['total'])
    n_steps = int(deck['solver']['time']['n_steps'])
    elem = str(deck['mesh'].get('element_type', 'hex8'))
    hg = deck['mesh'].get('hourglass_control', 'none') != 'none'
    rough = any(bc['region'] == 'punch' and bc.get('components') == ['x']
                for bc in deck['boundary_conditions']['dirichlet'])
    variant = f'{kind}-{elem}{"_hg" if hg else ""}-{"rough" if rough else "smooth"}-n{n_steps}'
    rows = []
    if not len(pr['time_s']):
        raise ValueError('probes.csv holds no accepted load step')
    d, P, Pn = curve(pr, depth, fraction, a, sigma0)
    complete = bool(status.get('completed')) and abs(pr['time_s'][-1] - total) <= 1e-9 * total
    if not complete:
        warnings.append(f'run incomplete: last accepted step at t = {pr["time_s"][-1]:.6g} of {total:.6g}')

    res_u = float(np.nanmax(np.abs(pr['u_punch_m'] - pr['u_punch_target_m'])))
    rows.append(metric('punch_displacement_residual', 'm', res_u, 0.0, 'abs', res_u, time_s=float(pr['time_s'][-1]),
                       note='largest |mean u_y of the punch nodes - prescribed| over accepted steps',
                       source='resolved.yaml dirichlet'))
    bad = [s for s in pr['newton_status'] if s not in CONVERGED]
    rows.append(metric('unconverged_load_steps', '1', float(len(bad)), 0.0, 'abs', float(len(bad)), 0.0,
                       note='accepted steps whose Newton status is not converged' +
                            (f' ({", ".join(sorted(set(bad)))})' if bad else ''), source='probes.csv'))

    # Authority curve at the displacement stations.
    lim = acc['reaction_curve_peak_normalized_pct_max']
    ref = None
    path = reference_curve if reference_curve is not None else par.get('reference_curve')
    why_ref = 'reference curve not supplied (awaiting R0026 NL5A data)'
    if path:
        try:
            ref = read_reference_curve(path)
        except (OSError, ValueError) as e:
            why_ref = f'reference curve unreadable: {e}'
        else:
            from .report import sha256_file
            warnings.append(f'reference curve {path} sha256 {sha256_file(path)}')
    if ref is not None and kind != 'bilinear':
        why_ref, ref = f'the {kind} variant is not the reference model', None
    peak = float(np.max(np.abs(ref[1]))) if ref is not None else None
    for s in par['displacement_stations_m']:
        s = float(s)
        pos = f'd = {s:g} m'
        obs = at(d, Pn, s)
        if obs is None:
            rows.append(blocked('reaction_normalized', '1', None, 'peak_normalized_pct', lim,
                                f'station beyond the last accepted displacement {d[-1]:.6g} m', pos, source=SRC_CASE))
            continue
        if ref is None:
            rows.append(metric('reaction_normalized', '1', obs, None, 'peak_normalized_pct', None, lim, pos,
                               note='blocked: ' + why_ref + on_step(d, s), source=SRC_CASE))
            continue
        if s > ref[0][-1] or s < ref[0][0]:
            rows.append(metric('reaction_normalized', '1', obs, None, 'peak_normalized_pct', None, lim, pos,
                               note='blocked: station outside the reference curve', source=str(path)))
            continue
        r = float(np.interp(s, *ref))
        rows.append(metric('reaction_normalized', '1', obs, r, 'peak_normalized_pct', 100 * abs(obs - r) / peak, lim,
                           pos, note=f'P / (2 a sigma0); error over the peak reference {peak:.6g}' + on_step(d, s),
                           source=str(path)))

    # Equilibrium.
    Ry, Rb = pr['reaction_punch_y_N'], pr['reaction_bottom_y_N']
    with np.errstate(divide='ignore', invalid='ignore'):
        imb = np.abs(Ry + Rb) / np.abs(Ry)
    bal = float(np.max(imb)) if np.all(np.isfinite(imb)) else math.nan
    if math.isnan(bal):
        rows.append(blocked('force_balance', '1', 0.0, 'relative', acc['force_balance_relative_max'],
                            'punch reaction zero or missing at a step', source=SRC_CASE))
    else:
        rows.append(metric('force_balance', '1', bal, 0.0, 'relative', bal, acc['force_balance_relative_max'],
                           note='largest |R_punch_y + R_bottom_y| / |R_punch_y| over accepted steps',
                           source=SRC_CASE))
    resid = float(np.max(pr['free_residual_max_N'] / np.abs(Ry)))
    rows.append(metric('free_residual', '1', resid, 0.0, 'relative', resid,
                       note='largest free-dof residual over |R_punch_y|, over accepted steps', source='probes.csv'))
    if rough:
        bx = np.abs(pr['reaction_punch_x_N'] + pr['reaction_sym_x_N']) / np.abs(Ry)
        rows.append(metric('force_balance_x', '1', float(np.max(bx)), 0.0, 'relative', float(np.max(bx)),
                           note='|R_punch_x + R_sym_x| / |R_punch_y|; no other x support', source='probes.csv'))

    # Plastic zone.
    pv = pr['plastic_volume_m3']
    if kind == 'elastic':
        rows.append(blocked('plastic_zone_monotonic', '1', 0.0, 'relative', 0.0, 'elastic variant'))
    elif not np.all(np.isfinite(pv)):
        rows.append(blocked('plastic_zone_monotonic', '1', 0.0, 'relative', 0.0,
                            'plastic volume missing from probes.csv', source='probes.csv'))
    else:
        drop = float(max(0.0, -np.diff(pv).min())) / pv[-1] if len(pv) > 1 and pv[-1] > 0 else 0.0
        rows.append(metric('plastic_zone_monotonic', '1', drop, 0.0, 'relative', drop, 0.0,
                           note='largest decrease of the plastic volume between accepted steps over the final '
                                f'plastic volume; final plastic fraction {pv[-1] / (W * H * depth):.4g} of the block',
                           source=SRC_PROPOSED))

    # Fields of the final step.
    try:
        res = io.read_results(run_dir, ['displacement', 'stress'])
        last = res.at_time(float(pr['time_s'][-1]))
    except (FileNotFoundError, ValueError) as e:
        last, why = None, str(e)
    else:
        why = f'no step written at t = {pr["time_s"][-1]:.6g}'
    if last is None or 'displacement' not in last.fields:
        rows.append(blocked('plane_strain_kinematics', 'm', 0.0, 'relative', PLANE_STRAIN_REL_MAX, why))
    else:
        u = last.fields['displacement'].reshape(len(mesh.coords), 3)
        mm, uz = layer_mismatch(mesh, u)
        rel = max(mm, uz) / float(np.abs(u).max())
        rows.append(metric('plane_strain_kinematics', '1', rel, 0.0, 'relative', rel, PLANE_STRAIN_REL_MAX,
                           time_s=last.time, note=f'max(|u_xy(z=0) - u_xy(z=t)|, |u_z|) over max |u|; '
                                                  f'face mismatch {mm:.3g} m, |u_z| {uz:.3g} m',
                           source=SRC_PROPOSED))

    if kind == 'elastic':
        E, nu = float(par['E_Pa']), float(par['nu'])
        k = P / d
        lin = float(np.ptp(k) / abs(k[-1]))
        rows.append(metric('elastic_linearity', '1', lin, 0.0, 'relative', lin, ELASTIC_STIFFNESS_REL_MAX,
                           note='spread of P / d over accepted steps over the last P / d', source=SRC_PROPOSED))
        if hg:
            rows.append(blocked('elastic_stiffness', 'N/m^2', None, 'relative', ELASTIC_STIFFNESS_REL_MAX,
                                'the stabilised one-point HEX8 is not modelled by the independent assembly'))
        else:
            try:
                f = elastic_internal_force(mesh, deck, E, nu, float(pr['time_s'][-1]))
            except ImportError:
                rows.append(blocked('elastic_stiffness', 'N/m^2', None, 'relative', ELASTIC_STIFFNESS_REL_MAX,
                                    'SciPy not available for the independent assembly'))
            else:
                kref = -float(f[mesh.nsets['punch'], 1].sum()) / (depth * fraction) / d[-1]
                err = abs(k[-1] - kref) / abs(kref)
                rows.append(metric('elastic_stiffness', 'N/m^2', float(k[-1]), kref, 'relative', err,
                                   ELASTIC_STIFFNESS_REL_MAX, time_s=float(pr['time_s'][-1]),
                                   note='P / d against a NumPy/SciPy assembly of the same mesh and rule',
                                   source=SRC_PROPOSED))
        if last is None or 'stress' not in last.fields:
            rows.append(blocked('plane_strain_stress', '1', 0.0, 'relative', PLANE_STRAIN_REL_MAX,
                                'stress not written at the last accepted step'))
        elif missing(conv, 'stress_components'):
            rows.append(blocked('plane_strain_stress', '1', 0.0, 'relative', PLANE_STRAIN_REL_MAX,
                                'convention not settled: stress_components'))
        else:
            e = plane_strain_stress_error(last.fields['stress'], nu, conv['stress_components'])
            rows.append(metric('plane_strain_stress', '1', e, 0.0, 'relative', e, PLANE_STRAIN_REL_MAX,
                               time_s=last.time, note='max |s_zz - nu (s_xx + s_yy)| over max |s|',
                               source=SRC_PROPOSED))

    if kind == 'perfect':
        ratio = float(P[-1] / (2 * a) / (sigma0 / math.sqrt(3.0)))
        block = (W / a, H / a)
        bounds = next((v for k, v in LIMIT_BOUNDS.items() if np.allclose(k, block, rtol=1e-6)), None)
        if bounds is None:
            rows.append(blocked('limit_pressure_ratio', '1', None, 'scalar_pct', None,
                                f'no limit-analysis bounds for W/a = {block[0]:g}, H/a = {block[1]:g}; observed '
                                f'{ratio:.6g}; run tools/bounds_n08.py'))
        else:
            outside = max(bounds[0] - ratio, ratio - bounds[1], 0.0)
            rows.append(metric('limit_pressure_ratio', '1', ratio, list(bounds), 'scalar_pct',
                               100 * outside / bounds[1], time_s=float(pr['time_s'][-1]),
                               note='mean punch pressure over k = sigma0 / sqrt(3) at the last step against the lower '
                                    'and upper bound of the limit load of this block; error is the distance outside '
                                    'them; no limit', source='vvlib/limit_load.py'))

    series = {'reaction_curve': [dict(probe=int(pr['probe'][i]), time_s=float(pr['time_s'][i]),
                                      punch_displacement_m=float(d[i]), force_per_depth_N_per_m=float(P[i]),
                                      reaction_normalized=float(Pn[i]),
                                      plastic_volume_m3=float(pv[i]), newton_status=pr['newton_status'][i])
                                 for i in range(len(d))]}
    if ref is not None:
        series['reference_curve'] = [dict(punch_displacement_m=float(x), reaction_normalized=float(y))
                                     for x, y in zip(*ref)]
    warnings.append(f'geometry and material values are placeholders to be confirmed against R0026 NL5A '
                    f'(W = {W:g} m, H = {H:g} m, a = {a:g} m, depth {depth:g} m)')
    return result(CASE_ID, variant, rows, warnings, series)
