"""N02 (NAFEMS LE11): thermal stress in a solid of revolution under a prescribed temperature field.

Variants (run_info.json 'variant', written by tools/run_n02.py):
- le11: the solid of tools/mesh_n02.py under the case field T = T_sf + sqrt(x^2 + y^2) + z (x, y, z
  in m, T in K), normal displacement zero on x = 0, y = 0, z = 0 and axial displacement zero on the
  end face HIH'I'. Scored quantity: the axial stress at A.
- free_uniform: the same solid with the symmetry planes only and a uniform rise of UNIFORM_RISE_K.
  Exact solution u = alpha dT x, zero stress (the case's free uniform-heating patch).
- free_linear: the patch cube on 3-2-1 supports under the linear field LINEAR_FIELD. Exact
  solution stress free; the displacement is quadratic, which HEX20 represents and HEX8 does not,
  so only the HEX20 run is held to the patch limit.
- clamped: the patch cube with every node fixed under the case field. Exact discrete solution at
  every integration point: sigma = -E alpha (T_gp - T_sf) / (1 - 2 nu) I, T_gp the nodal field
  interpolated with the element shape functions. This shows that the mechanics reads the nodal
  temperature written by the driver, node by node.

Axial stress. The solid's axis of revolution is z, the frame of the Abaqus LE11 model, which names
the scored component sigma_zz; the ESRD guide puts the axis on y and calls the same component
sigma_y. The extractor takes the component along the axis recorded in run_info.json (only z is
built) and labels it sigma_axial. The stress at A is recovered as in N01: extrapolation from the
integration points to the element nodes, then the mean over the elements sharing the node; the
nearest integration point is reported beside it, and the stress rebuilt from the displacement and
the temperature, sigma = C (eps(u) - alpha (T_gp - T_sf) I).

The geometry of the solid comes from the geometry dict in run_info.json, whose 'status' decides the
judgement of the axial stress at A against -105 MPa (5 %): 'vendor_transcription' (the default, the
ESRD 2018 transcription of the LE11 drawing) gives a provisional pilot judgement, as for the vendor
targets of N01, with a warning that the P18 original must confirm the geometry, point A and the
temperature formula; 'p18' a judgement without that warning; 'placeholder' no limit. The
temperature formula and point A are vendor transcriptions of LE11 (case prerequisites)."""
import json
from pathlib import Path

import numpy as np

from . import fem
from .common import (blocked, check_deck_values, dirichlet_residual, element_type, final_step, load_case, load_run,
                     metric, name_element, result, scalar_pct)
from .conventions import GAUSS_KEY, gauss_xi, missing, resolve

CASE_FORMULA = 'sqrt(x_m**2+y_m**2)+z_m'
UNIFORM_RISE_K = 2.0
# Linear rise of the free_linear patch: dT = c0 + g . x, K with x in m.
LINEAR_FIELD = (1.0, (0.5, 0.25, 0.75))
# Relative limit of the patch tests; set by the kit, not by the case.
PATCH_LIMIT = 1e-6
VARIANTS = ('le11', 'free_uniform', 'free_linear', 'clamped')
BODY = {'le11': 'solid', 'free_uniform': 'solid', 'free_linear': 'cube', 'clamped': 'cube'}
AXIS_INDEX = {'x': 0, 'y': 1, 'z': 2}
SRC_TARGET = 'cases/N02.yaml target_Pa'
SRC_FIELD = 'cases/N02.yaml delta_T_K (vendor transcription of LE11)'


def case_rise(coords):
    """Case field rise dT = sqrt(x^2 + y^2) + z (K) at points coords (..., 3) in m."""
    x = np.asarray(coords, dtype=float)
    return np.hypot(x[..., 0], x[..., 1]) + x[..., 2]


def linear_rise(coords):
    x = np.asarray(coords, dtype=float)
    c0, g = LINEAR_FIELD
    return c0 + x @ np.asarray(g, dtype=float)


def uniform_rise(coords):
    return np.full(np.asarray(coords).shape[:-1], UNIFORM_RISE_K)


FIELD_OF = {'le11': case_rise, 'free_uniform': uniform_rise, 'free_linear': linear_rise, 'clamped': case_rise}


def check_case_formula(spec):
    """Raise ValueError when the case's delta_T_K is not the formula this module implements."""
    got = str(spec['parameters']['delta_T_K']).replace(' ', '')
    if got != CASE_FORMULA:
        raise ValueError(f'cases/N02.yaml delta_T_K is {got!r}; the kit implements {CASE_FORMULA!r}')


def prescribed_temperature(variant, coords, stress_free_K):
    """Nodal temperature (K) of the variant at node coordinates (N, 3), m."""
    return float(stress_free_K) + FIELD_OF[variant](coords)


def _bc(region, comps):
    return dict(field='displacement', region=region, value=0.0, components=list(comps))


def dirichlet(variant):
    """Displacement conditions of a variant (the temperature entry on 'all' stays as in the deck)."""
    if variant == 'le11':
        return [_bc('plane_x', 'x'), _bc('plane_y', 'y'), _bc('plane_z', 'z'), _bc('end_face', 'z')]
    if variant == 'free_uniform':
        return [_bc('plane_x', 'x'), _bc('plane_y', 'y'), _bc('plane_z', 'z')]
    if variant == 'free_linear':
        return [_bc('corner_o', 'xyz'), _bc('corner_x', 'yz'), _bc('corner_y', 'z')]
    if variant == 'clamped':
        return [_bc('all', 'xyz')]
    raise ValueError(f'unknown variant {variant!r}; one of {", ".join(VARIANTS)}')


def thermal_stress_scale(E, nu, alpha, rise):
    """E alpha |dT| / (1 - 2 nu), Pa: the stress of a fully restrained rise."""
    return E * alpha * abs(rise) / (1.0 - 2.0 * nu)


def rebuilt_stress(mesh, u, T, xi, E, nu, alpha, T_sf):
    """sigma = C (eps(u) - alpha (T_gp - T_sf) I) at natural points xi of every element, (E, Q, 3, 3)."""
    eps = fem.strain(mesh.coords, mesh.conn, u, xi)
    T_gp = np.einsum('qa,ea->eq', fem.shape(xi, mesh.nodes_per_element), T[mesh.conn])
    eps = eps - (alpha * (T_gp - T_sf))[..., None, None] * np.eye(3)
    return fem.hooke(eps, E, nu)


def stress_at_point(mesh, gp_stress, gp_xi, point, i, j):
    """Component (i, j) of Gauss point stress tensors (E, Q, 3, 3) at a physical point after
    extrapolation to nodes and nodal averaging, and at the nearest Gauss point. Returns
    (averaged, nearest, distance of the nearest point in m, its element row)."""
    nodal = fem.gp_to_nodes(gp_stress[..., i, j], mesh.conn, len(mesh.coords), gp_xi)
    avg = float(fem.interpolate(mesh.coords, mesh.conn, nodal, point))
    x, _, _ = fem.geometry(mesh.coords[mesh.conn], gp_xi)
    d = np.linalg.norm(x - point, axis=-1)
    e, g = np.unravel_index(np.argmin(d), d.shape)
    return avg, float(gp_stress[e, g, i, j]), float(d[e, g]), int(e)


def read_info(run_dir):
    path = Path(run_dir) / 'run_info.json'
    if not path.exists():
        raise FileNotFoundError(f'{path} not found; N02 runs are written by tools/run_n02.py')
    info = json.loads(path.read_text())
    if info.get('variant') not in VARIANTS:
        raise ValueError(f'run_info.json variant {info.get("variant")!r} is not one of {", ".join(VARIANTS)}')
    return info


def extract(run_dir, case_spec, conventions=None, mesh_file=None):
    spec = load_case(case_spec)
    check_case_formula(spec)
    par, acc = spec['parameters'], spec['proposed_acceptance']
    conv = resolve(conventions)
    info = read_info(run_dir)
    variant = info['variant']
    deck, mesh, res, _, warnings = load_run(run_dir, ['displacement', 'stress', 'temperature'], mesh_file,
                                            ('hex8', 'hex20'))
    element = element_type(deck)
    E, nu, alpha, T_sf = (float(par[k]) for k in ('E_Pa', 'nu', 'alpha_per_K', 'stress_free_K'))
    mat = deck['materials'][0]
    check_deck_values({'E': (mat['Elastic'].get('E'), E), 'nu': (mat['Elastic'].get('nu'), nu),
                       'thermal_expansion': (mat['Thermal'].get('thermal_expansion'), alpha),
                       'stress_free_temperature': (mat['Thermal'].get('stress_free_temperature'), T_sf)})
    formulation = deck['physics']['mechanics'].get('formulation', 'small_strain')
    if formulation != 'small_strain':
        warnings.append(f'formulation {formulation}: the stress rebuilt from the displacement uses small strain; '
                        'its limit is not applied')
    step = final_step(res, deck)
    rows = []

    rise = FIELD_OF[variant](mesh.coords)
    T_ref = T_sf + rise
    if 'temperature' not in step.fields:
        rows.append(blocked('temperature_nodal', 'K', 0.0, 'abs', acc['temperature_max_error_K'],
                            'field temperature not written', source=SRC_FIELD))
        T = None
    else:
        T = step.fields['temperature']
        err = float(np.max(np.abs(T - T_ref)))
        rows.append(metric('temperature_nodal', 'K', err, 0.0, 'abs', err, acc['temperature_max_error_K'],
                           'every node', step.time, 'solver',
                           f'largest |T - T_prescribed| over {len(T)} nodes; field {variant}; '
                           f'T_prescribed from {range_note(T_ref)}', SRC_FIELD if variant in ('le11', 'clamped')
                           else 'tools/vvlib/n02.py'))

    u = step.fields['displacement']
    res_u = dirichlet_residual(deck, mesh, 'displacement', u, step.time)
    rows.append(metric('dirichlet_residual_displacement', 'm', res_u, 0.0, 'abs', res_u,
                       note=f'largest constrained component; max |u| = {np.abs(u).max():.6g} m',
                       source='resolved.yaml dirichlet'))

    need = missing(conv, 'stress_components', GAUSS_KEY[element])
    if 'stress' not in step.fields or need:
        why = ('field stress not written' if 'stress' not in step.fields
               else 'convention not settled: ' + ', '.join(need))
        rows.append(blocked('stress', 'Pa', None, 'rel', None, why))
        return result('N02', variant, name_element(rows, element), warnings)
    sig = fem.voigt_to_tensor(step.fields['stress'], conv['stress_components'])
    xi = gauss_xi(conv, element)

    if T is not None:
        rebuilt = rebuilt_stress(mesh, u, T, xi, E, nu, alpha, T_sf)
        scale = max(float(np.abs(sig).max()), thermal_stress_scale(E, nu, alpha, np.abs(rise).max()))
        err = float(np.abs(sig - rebuilt).max() / scale)
        rows.append(metric('stress_rebuilt', '1', err, 0.0, 'rel', err,
                           PATCH_LIMIT if formulation == 'small_strain' else None, 'every integration point',
                           step.time, 'solver_vs_displacement',
                           'max |sigma_solver - C (eps(u) - alpha (T_gp - T_sf) I)| over the stress scale '
                           f'{scale:.6g} Pa, T_gp from the written nodal temperature; kit limit',
                           'tools/vvlib/n02.py'))

    if variant == 'le11':
        rows += _le11_rows(info, mesh, sig, xi, u, T, par, acc, E, nu, alpha, T_sf, step, warnings)
    elif variant in ('free_uniform', 'free_linear'):
        scale = thermal_stress_scale(E, nu, alpha, np.abs(rise).max())
        err = float(np.abs(sig).max() / scale)
        judged = variant == 'free_uniform' or element == 'hex20'
        note = (f'max |sigma| over E alpha dT_max / (1 - 2 nu) = {scale:.6g} Pa; kit limit'
                + ('' if judged else '; HEX8 cannot represent the quadratic free displacement, no limit'))
        rows.append(metric('free_expansion_stress', '1', err, 0.0, 'rel', err, PATCH_LIMIT if judged else None,
                           'every integration point', step.time, 'solver', note, 'tools/vvlib/n02.py'))
        if variant == 'free_uniform':
            u_ref = alpha * UNIFORM_RISE_K * mesh.coords
            err = float(np.abs(u - u_ref).max() / np.abs(u_ref).max())
            rows.append(metric('free_expansion_displacement', '1', err, 0.0, 'rel', err, PATCH_LIMIT, 'every node',
                               step.time, 'solver', 'max |u - alpha dT x| over max |alpha dT x|; kit limit',
                               'tools/vvlib/n02.py'))
    else:
        T_use = T_ref if T is None else T
        T_gp = np.einsum('qa,ea->eq', fem.shape(xi, mesh.nodes_per_element), T_use[mesh.conn])
        ref = -(E * alpha / (1.0 - 2.0 * nu)) * (T_gp - T_sf)
        expected = ref[..., None, None] * np.eye(3)
        err = float(np.abs(sig - expected).max() / np.abs(ref).max())
        rows.append(metric('clamped_stress', '1', err, 0.0, 'rel', err, PATCH_LIMIT, 'every integration point',
                           step.time, 'solver',
                           'max |sigma - (-E alpha (T_gp - T_sf) / (1 - 2 nu)) I| over its largest value '
                           f'{np.abs(ref).max():.6g} Pa; T_gp interpolated from the nodal field; kit limit',
                           'tools/vvlib/n02.py'))
        centre = mesh.nsets.get('centre')
        if centre is not None and len(centre):
            p = mesh.coords[centre[0]]
            avg, _, _, _ = stress_at_point(mesh, sig, xi, p, 2, 2)
            ref_c = -(E * alpha / (1.0 - 2.0 * nu)) * float(case_rise(p))
            rows.append(metric('clamped_sigma_zz_centre', 'Pa', avg, ref_c, 'scalar_pct', scalar_pct(avg, ref_c), None,
                               f'centre={p.tolist()} m', step.time, 'solver_extrapolated',
                               'extrapolated, nodally averaged; against -E alpha dT(x) / (1 - 2 nu) at the point '
                               '(differs from the nodal recovery by the interpolation error of the field); no limit',
                               'tools/vvlib/n02.py'))
    return result('N02', variant, name_element(rows, element), warnings)


def range_note(T):
    return f'{float(np.min(T)):.6g} to {float(np.max(T)):.6g} K'


def _le11_rows(info, mesh, sig, xi, u, T, par, acc, E, nu, alpha, T_sf, step, warnings):
    geometry = info.get('geometry') or {}
    status = geometry.get('status', 'placeholder')
    axis = info.get('axis', geometry.get('axis', 'z'))
    if axis not in AXIS_INDEX:
        raise ValueError(f'run_info.json axis {axis!r} is not x, y or z')
    k = AXIS_INDEX[axis]
    A = np.asarray(geometry.get('point_a_m', [np.nan] * 3), dtype=float)
    target, limit = float(par['target_Pa']), acc['axial_stress_relative_pct_max']
    if status == 'vendor_transcription':
        warnings.append('provisional pilot judgement: geometry, point A and the temperature formula are vendor '
                        'transcriptions (' + str(geometry.get('source')) + '); the P18 original must confirm them')
        tail = '; provisional: vendor-transcribed geometry, P18 original to confirm'
    elif status == 'p18':
        tail = ''
    else:
        warnings.append('placeholder geometry (' + str(geometry.get('source')) + '): the axial stress at A is '
                        'reported without a limit and is not a score')
        tail = '; placeholder geometry, no limit'
    gate = None if status not in ('vendor_transcription', 'p18') else limit
    label = f'sigma_{axis}{axis} in the mesh frame (Abaqus sigma_zz, ESRD sigma_y)'
    pos = f'A={A.tolist()} m'
    rows = []
    a_rows = mesh.nsets.get('point_a')
    if a_rows is not None and len(a_rows) and np.linalg.norm(mesh.coords[a_rows[0]] - A) > 1e-9 * np.abs(
            mesh.coords).max():
        raise ValueError('node set point_a is not at point A of the geometry in run_info.json')
    avg, near, dist, e = stress_at_point(mesh, sig, xi, A, k, k)
    rows.append(metric('sigma_axial', 'Pa', avg, target, 'scalar_pct', scalar_pct(avg, target), gate, pos, step.time,
                       'solver_extrapolated', label + '; extrapolated to nodes, averaged over adjacent elements' + tail,
                       SRC_TARGET))
    rows.append(metric('sigma_axial', 'Pa', near, target, 'scalar_pct', scalar_pct(near, target), gate, pos, step.time,
                       'solver_nearest_gp', label + f'; nearest Gauss point, element label {mesh.elem_ids[e]}, '
                       f'{dist:.4g} m from A' + tail, SRC_TARGET))
    if T is not None:
        rebuilt = rebuilt_stress(mesh, u, T, xi, E, nu, alpha, T_sf)
        avg_u, _, _, _ = stress_at_point(mesh, rebuilt, xi, A, k, k)
        rows.append(metric('sigma_axial', 'Pa', avg_u, target, 'scalar_pct', scalar_pct(avg_u, target), gate, pos,
                           step.time, 'from_displacement',
                           label + '; C (eps(u) - alpha (T_gp - T_sf) I), extrapolated and nodally averaged' + tail,
                           SRC_TARGET))
        T_A = float(fem.interpolate(mesh.coords, mesh.conn, T, A))
        rows.append(metric('temperature_at_A', 'K', T_A, T_sf + float(case_rise(A)), 'abs',
                           abs(T_A - T_sf - float(case_rise(A))), None, pos, step.time, 'solver',
                           'written nodal temperature at A; sign check of the stress: heating against the axial '
                           'restraint gives compression', SRC_FIELD))
    rows.append(blocked('finest_pair_change', '%', None, 'scalar_pct', acc.get('finest_pair_change_pct_max'),
                        'needs a refinement series, not a single run'))
    return rows
