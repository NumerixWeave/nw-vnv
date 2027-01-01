"""V01: pressurized thick cylinder against the plane-strain Lame solution, for hex8, hex20, tet4 and
tet10 runs.

Point stresses come from the integration points by the recovery of fem.gp_to_nodes: extrapolation
to the element nodes, then the mean over the elements that share a node. On TET4, whose stress is
constant per element, this is the plain mean of the element values around a node. Linear elements
(HEX8, TET4) are judged against the linear order gates of the case, quadratic ones (HEX20, TET10)
against the quadratic gates."""
import numpy as np

from . import fem
from .common import (blocked, check_deck_values, dirichlet_residual, element_type, final_step, load_case, load_run,
                     metric, name_element, nodal_loads, reference, result, scalar_pct)
from .conventions import GAUSS_KEY, gauss_xi, missing, resolve

SRC_HOOP = 'tools/reference.py lame_stress'
SRC_FIELDS = 'tools/reference.py lame_displacement, lame_strain'

# Gauss points per direction of the error integrals, by nodes per element. The squared displacement
# error of a quadratic element has degree 6, which three points underestimate. Tetrahedra use the
# collapsed rule of fem.tet_rule with as many points per direction (27 and 64 points).
ERROR_POINTS = {8: 3, 20: 4, 4: 3, 10: 4}
ELEMENTS = ('hex8', 'hex20', 'tet4', 'tet10')
# Elements per block of the error integrals.
ERROR_BLOCK = 8192
LINEAR = ('hex8', 'tet4')


def error_rule(nodes):
    """Points (Q, 3), weights and a description of the rule of the error integrals."""
    n = ERROR_POINTS[nodes]
    if fem.is_tet(nodes):
        xi, w = fem.tet_rule(n)
        return xi, w, f'{n ** 3}-point collapsed Gauss rule'
    xi, w = fem.gauss_rule(n)
    return xi, w, 'x'.join([str(n)] * 3) + ' Gauss rule'


def exact_fields(x, p, a, b, E, nu):
    """Lame displacement (..., 3) in m and strain tensor (..., 3, 3) at physical points x (..., 3)."""
    ref = reference()
    r = np.hypot(x[..., 0], x[..., 1])
    c, s = x[..., 0] / r, x[..., 1] / r
    ur = ref.lame_displacement(r, p, a, b, E, nu)
    er, et = ref.lame_strain(r, p, a, b, E, nu)
    u = np.stack([ur * c, ur * s, np.zeros_like(r)], axis=-1)
    eps = np.zeros(r.shape + (3, 3))
    eps[..., 0, 0] = er * c * c + et * s * s
    eps[..., 1, 1] = er * s * s + et * c * c
    eps[..., 0, 1] = eps[..., 1, 0] = (er - et) * s * c
    return u, eps


def field_errors(mesh, u, p, a, b, E, nu):
    """Relative L2 displacement error and relative energy-norm error of nodal displacement u (N, 3),
    both integrated over the actual mesh (rule of error_rule: 3x3x3 Gauss points on the chordal
    HEX8 mesh, 4x4x4 on the curved HEX20 mesh, 27 and 64 collapsed Gauss points on TET4 and TET10)
    with the exact field evaluated at the physical quadrature points. The strain is recomputed from
    u at these points. Elements are taken in blocks of ERROR_BLOCK to bound the memory."""
    xi, w, _ = error_rule(mesh.conn.shape[1])
    N = fem.shape(xi, mesh.conn.shape[1])
    sums = np.zeros(4)
    for start in range(0, len(mesh.conn), ERROR_BLOCK):
        conn = mesh.conn[start:start + ERROR_BLOCK]
        x, detJ, dNdx = fem.geometry(mesh.coords[conn], xi)
        dV = detJ * w
        ue, ee = exact_fields(x, p, a, b, E, nu)
        uh = np.einsum('qa,eai->eqi', N, u[conn])
        grad = np.einsum('eai,eqaj->eqij', u[conn], dNdx)
        eh = 0.5 * (grad + np.swapaxes(grad, -1, -2))
        sums += [np.sum(dV * np.sum((uh - ue) ** 2, axis=-1)), np.sum(dV * np.sum(ue ** 2, axis=-1)),
                 np.sum(dV * fem.energy_product(eh - ee, E, nu)), np.sum(dV * fem.energy_product(ee, E, nu))]
    return float(np.sqrt(sums[0] / sums[1])), float(np.sqrt(sums[2] / sums[3]))


def bore_hoop(mesh, gp_stress, gp_xi):
    """Mean, min and max hoop stress (Pa) over the bore nodes after extrapolating Gauss point stress
    tensors (E, Q, 3, 3) to nodes and averaging over elements (fem.gp_to_nodes). The bore nodes of
    a 20-node or 10-node mesh include the mid-edge nodes."""
    nodal = fem.gp_to_nodes(gp_stress, mesh.conn, len(mesh.coords), gp_xi)
    rows = mesh.nsets['bore']
    h = fem.hoop(nodal[rows], mesh.coords[rows])
    return float(h.mean()), float(h.min()), float(h.max())


def stress_from_displacement(mesh, u, E, nu):
    """Stress tensors (E, Q, 3, 3) at the default points of the solver's rule (fem.solver_rule)
    from nodal displacement, and those points."""
    xi, _ = fem.solver_rule(mesh.nodes_per_element)
    return fem.hooke(fem.strain(mesh.coords, mesh.conn, u, xi), E, nu), xi


def extract(run_dir, case_spec, conventions=None, mesh_file=None):
    spec = load_case(case_spec)
    par, acc = spec['parameters'], spec['proposed_acceptance']
    conv = resolve(conventions)
    deck, mesh, res, _, warnings = load_run(run_dir, ['displacement', 'stress'], mesh_file, ELEMENTS)
    element = element_type(deck)
    gauss_key = GAUSS_KEY[element]
    shape_of_mesh, order, mids = (('chordal', 'linear', '') if element in LINEAR else
                                  ('curved', 'quadratic', '; mid-edge nodes take the mean of their two corners'))
    recovery = ('element values averaged at nodes' if element == 'tet4' else 'extrapolated and nodally averaged')
    a, b, depth, p = par['a_m'], par['b_m'], par['depth_m'], par['p_Pa']
    E, nu = par['E_Pa'], par['nu']
    mat = deck['materials'][0]['Elastic']
    check_deck_values({'E': (mat.get('E'), E), 'nu': (mat.get('nu'), nu)})
    step = final_step(res, deck)
    u = step.fields['displacement']
    ref_hoop = float(reference().lame_stress(a, p, a, b, nu)[1])
    limit = acc['bore_error_pct_max']
    rows = []

    if 'stress' not in step.fields:
        rows.append(blocked('bore_hoop_stress', 'Pa', ref_hoop, 'scalar_pct', limit,
                            'field stress not written', position='bore nodes', variant='solver_stress',
                            source=SRC_HOOP))
    elif missing(conv, 'stress_components', gauss_key):
        rows.append(blocked('bore_hoop_stress', 'Pa', ref_hoop, 'scalar_pct', limit,
                            'convention not settled: ' + ', '.join(missing(conv, 'stress_components', gauss_key)),
                            position='bore nodes', variant='solver_stress', source=SRC_HOOP))
    else:
        sig = fem.voigt_to_tensor(step.fields['stress'], conv['stress_components'])
        mean, lo, hi = bore_hoop(mesh, sig, gauss_xi(conv, element))
        rows.append(metric('bore_hoop_stress', 'Pa', mean, ref_hoop, 'scalar_pct', scalar_pct(mean, ref_hoop),
                           limit, position='bore nodes, mean', time_s=step.time, variant='solver_stress',
                           note=f'{recovery}; bore range {lo:.6g} to {hi:.6g} Pa{mids}',
                           source=SRC_HOOP))

    sig_u, xi = stress_from_displacement(mesh, u, E, nu)
    mean, lo, hi = bore_hoop(mesh, sig_u, xi)
    rows.append(metric('bore_hoop_stress', 'Pa', mean, ref_hoop, 'scalar_pct', scalar_pct(mean, ref_hoop),
                       limit, position='bore nodes, mean', time_s=step.time, variant='from_displacement',
                       note=f'Hooke stress of the displacement field at Gauss points, {recovery}; '
                            f'bore range {lo:.6g} to {hi:.6g} Pa{mids}', source=SRC_HOOP))

    l2, en = field_errors(mesh, u, p, a, b, E, nu)
    rule = error_rule(mesh.nodes_per_element)[2]
    rows.append(metric('displacement_L2_relative', '1', l2, 0.0, 'field_L2_rel', l2, time_s=step.time,
                       note=f'{rule} over the {shape_of_mesh} mesh', source=SRC_FIELDS))
    rows.append(metric('energy_norm_relative', '1', en, 0.0, 'energy_rel', en, time_s=step.time,
                       note=f'strain from the nodal displacement; {rule}', source=SRC_FIELDS))
    why = 'needs a refinement series, not a single run'
    rows.append(blocked('displacement_L2_order', '1', None, 'order_min', acc[f'{order}_L2_order_min'], why,
                        variant=order, source='cases/V01.yaml proposed_acceptance'))
    rows.append(blocked('energy_norm_order', '1', None, 'order_min', acc[f'{order}_energy_order_min'], why,
                        variant=order, source='cases/V01.yaml proposed_acceptance'))

    F = nodal_loads(deck, mesh).sum(axis=0)
    F_ref = np.array([p * a * depth, p * a * depth, 0.0])
    err = float(np.linalg.norm(F - F_ref) / np.linalg.norm(F_ref))
    rows.append(metric('applied_load_resultant', 'N', F.tolist(), F_ref.tolist(), 'resultant_rel', err,
                       note='input check: sum of deck nodal forces against p times projected bore area a*depth '
                            'in x and y; no limit', source='cases/V01.yaml p_Pa, a_m, depth_m'))

    res_u = dirichlet_residual(deck, mesh, 'displacement', u, step.time)
    rows.append(metric('dirichlet_residual_displacement', 'm', res_u, 0.0, 'abs', res_u,
                       note=f'largest constrained component; max |u| = {np.abs(u).max():.6g} m',
                       source='resolved.yaml dirichlet'))
    return result('V01', 'pilot', name_element(rows, element), warnings)


def element_size(mesh, depth):
    """In-plane element size h (m) of a V01 mesh: the square root of the cross-section area per
    element of one layer, with the layers counted from the distinct heights of the corner nodes.
    Both in-plane counts double per level, so h halves per level for every element type and
    whatever the number of layers."""
    z = mesh.coords[np.unique(mesh.corners), 2]
    layers = len(np.unique(np.round(z / depth, 9))) - 1
    return float(np.sqrt(fem.volume(mesh.coords, mesh.conn) * layers / (len(mesh.conn) * depth)))


def observed_orders(sizes, errors):
    """Observed orders log(e_k / e_k+1) / log(h_k / h_k+1) between consecutive runs ordered from the
    coarsest; NaN where an error is not positive and finite."""
    h, e = np.asarray(sizes, dtype=float), np.asarray(errors, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        p = np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:])
    return [float(v) if np.isfinite(v) else float('nan') for v in p]


def order_gates(element, acc):
    """(L2 gate, energy gate) of the case for an element type: the linear gates for HEX8 and TET4,
    the quadratic gates for HEX20 and TET10."""
    order = 'linear' if element in LINEAR else 'quadratic'
    return acc[f'{order}_L2_order_min'], acc[f'{order}_energy_order_min']
