"""N01 (NAFEMS LE10): sigma_yy at point D and the applied pressure resultant, for hex8, hex20, tet4
and tet10 runs.

The stress at D comes from the integration points by the recovery of fem.gp_to_nodes:
extrapolation to the element nodes, then the mean over the elements that share a node. On TET4,
whose stress is constant per element, this is the plain mean of the element values around D."""
import numpy as np

from . import fem
from .common import (blocked, check_deck_values, dirichlet_residual, element_type, final_step, load_case, load_run,
                     metric, name_element, nodal_loads, result, scalar_pct)
from .conventions import GAUSS_KEY, gauss_xi, missing, resolve

SRC_TARGET = 'cases/N01.yaml target_Pa'


def top_face_area(mesh):
    """Area (m^2) of the element faces whose nodes all lie on the plane z = max z, any face of an
    element. Four-node faces are integrated with 2x2 Gauss points (exact for bilinear faces), the
    curved eight-node faces of C3D20 with 3x3, the triangles of C3D4 and C3D10 with the 7-point rule
    of degree 5 (exact for flat faces). A face shared by two elements is counted once."""
    ztop = mesh.coords[:, 2].max()
    tol = 1e-9 * float(np.ptp(mesh.coords, axis=0).max())
    on_top = np.abs(mesh.coords[:, 2] - ztop) <= tol
    if fem.is_tet(mesh.nodes_per_element):
        local = np.array(fem.TET_FACES)[:, :3 if mesh.nodes_per_element == 4 else 6]
        faces = mesh.conn[:, local].reshape(-1, local.shape[1])
        faces = faces[on_top[faces].all(axis=1)]
        _, first = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
        normals = fem.tri_area_vectors(mesh.coords[faces[first]], fem.TRI_POINTS)
        return float(np.sum(fem.TRI_WEIGHTS * np.linalg.norm(normals, axis=-1)))
    if mesh.nodes_per_element == 20:
        faces = mesh.conn[:, np.array(fem.HEX20_FACES)].reshape(-1, 8)
        faces = faces[on_top[faces].all(axis=1)]
        _, first = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
        ab, w = fem.face_rule(3)
        normals = fem.face_area_vectors(mesh.coords[faces[first]], ab)
        return float(np.sum(w * np.linalg.norm(normals, axis=-1)))
    area, seen = 0.0, set()
    g = (1 - 1 / np.sqrt(3)) / 2, (1 + 1 / np.sqrt(3)) / 2
    for nodes in mesh.conn:
        for f in fem.FACES:
            face = nodes[list(f)]
            key = frozenset(face.tolist())
            if not on_top[face].all() or key in seen:
                continue
            seen.add(key)
            q = mesh.coords[face]
            for s in g:
                for t in g:
                    da = (1 - t) * (q[1] - q[0]) + t * (q[2] - q[3])
                    db = (1 - s) * (q[3] - q[0]) + s * (q[2] - q[1])
                    area += 0.25 * np.linalg.norm(np.cross(da, db))
    return area


def sigma_at_point(mesh, gp_stress, gp_xi, point, i=1, j=1):
    """Component (i, j) of Gauss point stress tensors (E, Q, 3, 3) at a physical point, (1) after
    extrapolation to nodes and nodal averaging, (2) at the nearest Gauss point. Returns
    (averaged value, nearest value, distance of the nearest point in m, its element row)."""
    nodal = fem.gp_to_nodes(gp_stress[..., i, j], mesh.conn, len(mesh.coords), gp_xi)
    avg = float(fem.interpolate(mesh.coords, mesh.conn, nodal, point))
    x, _, _ = fem.geometry(mesh.coords[mesh.conn], gp_xi)
    d = np.linalg.norm(x - point, axis=-1)
    e, g = np.unravel_index(np.argmin(d), d.shape)
    return avg, float(gp_stress[e, g, i, j]), float(d[e, g]), int(e)


def extract(run_dir, case_spec, conventions=None, mesh_file=None):
    spec = load_case(case_spec)
    par, acc = spec['parameters'], spec['proposed_acceptance']
    conv = resolve(conventions)
    deck, mesh, res, _, warnings = load_run(run_dir, ['displacement', 'stress'], mesh_file,
                                            ('hex8', 'hex20', 'tet4', 'tet10'))
    element = element_type(deck)
    recovery = ('element values averaged at the nodes' if element == 'tet4' else
                'extrapolated to nodes, averaged over adjacent elements')
    gauss_key = GAUSS_KEY[element]
    D = np.asarray(par['D_m'], dtype=float)
    target, limit = float(par['target_Pa']), acc['sigma_yy_relative_pct_max']
    E, nu = par['E_Pa'], par['nu']
    mat = deck['materials'][0]['Elastic']
    check_deck_values({'E': (mat.get('E'), E), 'nu': (mat.get('nu'), nu)})
    step = final_step(res, deck)
    u = step.fields['displacement']
    pos = f'D={D.tolist()} m'
    rows = []

    need = missing(conv, 'stress_components', gauss_key)
    if 'stress' not in step.fields or need:
        why = 'field stress not written' if 'stress' not in step.fields else 'convention not settled: ' + ', '.join(need)
        for v in ('solver_extrapolated', 'solver_nearest_gp'):
            rows.append(blocked('sigma_yy', 'Pa', target, 'scalar_pct', limit, why, pos, variant=v,
                                source=SRC_TARGET))
    else:
        sig = fem.voigt_to_tensor(step.fields['stress'], conv['stress_components'])
        avg, near, dist, e = sigma_at_point(mesh, sig, gauss_xi(conv, element), D)
        rows.append(metric('sigma_yy', 'Pa', avg, target, 'scalar_pct', scalar_pct(avg, target), limit, pos,
                           step.time, 'solver_extrapolated', recovery, SRC_TARGET))
        rows.append(metric('sigma_yy', 'Pa', near, target, 'scalar_pct', scalar_pct(near, target), limit, pos,
                           step.time, 'solver_nearest_gp',
                           f'nearest Gauss point, element label {mesh.elem_ids[e]}, {dist:.4g} m from D', SRC_TARGET))

    xi, _ = fem.solver_rule(mesh.nodes_per_element)
    sig_u = fem.hooke(fem.strain(mesh.coords, mesh.conn, u, xi), E, nu)
    avg, _, _, _ = sigma_at_point(mesh, sig_u, xi, D)
    rows.append(metric('sigma_yy', 'Pa', avg, target, 'scalar_pct', scalar_pct(avg, target), limit, pos,
                       step.time, 'from_displacement',
                       'Hooke stress of the displacement field, ' + ('element values averaged at the nodes'
                                                                     if element == 'tet4' else
                                                                     'extrapolated and nodally averaged'),
                       SRC_TARGET))
    rows.append(blocked('sigma_yy', 'Pa', target, 'scalar_pct', None, 'SPR recovery not implemented', pos,
                        variant='spr', source=SRC_TARGET))

    p = float(par['pressure_Pa'])
    F = nodal_loads(deck, mesh).sum(axis=0)
    area = top_face_area(mesh)
    F_ref = np.array([0.0, 0.0, -p * area])
    rows.append(metric('applied_load_resultant', 'N', F.tolist(), F_ref.tolist(), 'resultant_rel',
                       float(np.linalg.norm(F - F_ref) / np.linalg.norm(F_ref)),
                       note='input check: sum of deck nodal forces (x, y, z) against -p times the top face area '
                            'of the mesh in z; no limit',
                       source='cases/N01.yaml pressure_Pa; mesh top face area'))
    fb = acc['force_balance_relative_max']
    why = 'support reactions are not in the solver output'
    rows.append(blocked('force_balance', '1', 0.0, 'resultant_rel', fb,
                        why + '; |applied + reaction| / |applied| needs them', source='cases/N01.yaml'))
    rows.append(blocked('moment_resultant', '1', 0.0, 'resultant_rel', fb,
                        why + '; the moment of applied loads and reactions needs them', source='cases/N01.yaml'))
    (a0, a1), (b0, b1) = par['inner_axes_m'], par['outer_axes_m']
    exact = np.pi / 4 * (b0 * b1 - a0 * a1)
    rows.append(metric('loaded_area', 'm^2', area, exact, 'rel', abs(area - exact) / exact,
                       note='mesh face area against the curved quarter elliptic annulus; geometric approximation',
                       source='cases/N01.yaml inner_axes_m, outer_axes_m'))
    res_u = dirichlet_residual(deck, mesh, 'displacement', u, step.time)
    rows.append(metric('dirichlet_residual_displacement', 'm', res_u, 0.0, 'abs', res_u,
                       note=f'largest constrained component; max |u| = {np.abs(u).max():.6g} m',
                       source='resolved.yaml dirichlet'))
    rows.append(blocked('finest_pair_change', '%', None, 'scalar_pct', acc.get('finest_pair_change_pct_max'),
                        'needs a refinement series, not a single run'))
    return result('N01', 'pilot', name_element(rows, element), warnings)
