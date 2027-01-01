"""N06: wrapped thick cylinder (NAFEMS R0031 test 2), isotropic liner with a bonded circumferential
orthotropic winding, internal pressure alone and with uniform heating.

Material data. The case file records E, nu and alpha of the liner and E_1, E_2, nu_12, alpha_1,
alpha_2 of the wrap, all transcribed from vendor pages (OptiStruct OS-V 0510, Abaqus R0031(2)),
not from the NAFEMS table. The wrap is taken transversely isotropic about the fibre (hoop) axis 1:
E_3 = E_2, nu_13 = nu_12, alpha_3 = alpha_2. nu_23, G_12 = G_13 and G_23 are not recorded;
ASSUMED holds the values used. The axisymmetric solution depends on nu_23 but on no shear
modulus; the shear moduli only change the discretization error.

Field fill. The solver runs the small-strain route with one Elastic.model 'field' card. The
driver fills the stiffness of every (element, Gauss point) in the mesh axes: the liner stiffness
as it is, the wrap stiffness rotated from (r, theta, z) at the polar angle of the Gauss point
(layered_cylinder.rotate_stiffness). The thermal strain is applied by the driver, not the solver:
the nodal forces f = sum over the Gauss points of w det J B^T (C : eps*) with
eps* = R diag(alpha_r, alpha_t, alpha_z) R^T dT at each point are added to the pressure forces,
and the extraction takes sigma = sigma_solver - C : eps* at the Gauss points. With the solver's own
rule this equals a solve with that eigenstrain.

Axial restraint. The reference condition is generalized plane strain with zero net axial force:
one plane held at u_z = 0, the other plane at one common u_z. The deck has two load steps with the
same loads: step 1 holds the top plane at u_z = 0 (plane strain), step 2 at u_z = delta. The
problem is linear, so the extraction combines them, sigma = sigma_1 + lambda (sigma_2 - sigma_1)
with lambda = -N_1 / (N_2 - N_1), N the net axial force. N is the volume integral of sigma_zz over
the mesh divided by the height (exact for a converged solve: u_z = z is in the element space).

Point stresses. Gauss point stresses are extrapolated to the nodes of each element and averaged at a
node over the elements of one layer only, so the two sides of the bond are recovered separately and
nothing is smoothed across it. The hoop stress at a radius is the mean over all nodes of its node
set (both planes, every angle; the range is reported).
"""
import json
from pathlib import Path

import numpy as np

from . import fem
from . import layered_cylinder as lc
from .common import (blocked, check_deck_values, dirichlet_residual, element_type, load_case, load_run, metric,
                     name_element, nodal_loads, result, scalar_pct)
from .conventions import GAUSS_KEY, gauss_xi, missing, resolve

ELEMENTS = ('hex8', 'hex20')
PROBES = (('inner_23', 'r_inner', 0), ('inner_25', 'r_bond', 0), ('outer_25', 'r_bond', 1),
          ('outer_27', 'r_outer', 1))
LAYER_NAMES = ('liner', 'wrap')
RUN_RECORD = 'n06.json'
FILL_RECORD = 'field_fill.npz'
SRC_VENDOR = 'cases/N06.yaml target_MPa (vendor transcriptions WRAP, WRAPA)'
SRC_CLOSED = 'tools/vvlib/layered_cylinder.py, generalized plane strain, zero net axial force'

# Wrap constants the case file does not record. nu_23 = 0.25 reproduces the vendor targets of both
# load cases to 0.2 MPa under the zero-force condition (nu_23 = 0 gives the 880.1 / 1062.4 MPa set);
# G_23 = E_2 / (2 (1 + nu_23)) for transverse isotropy; G_12 = G_13 is a typical carbon-epoxy value.
ASSUMED = dict(wrap_nu23=0.25, wrap_G12_Pa=10.0e9)


def material(par, assumed=None):
    """Liner and wrap data from the case parameters and the assumed constants, as a dict."""
    asm = dict(ASSUMED, **(assumed or {}))
    E1, E2 = (float(v) for v in par['wrap_E_Pa'])
    a1, a2 = (float(v) for v in par['wrap_alpha_per_K'])
    nu23 = float(asm['wrap_nu23'])
    return dict(liner_E_Pa=float(par['liner_E_Pa']), liner_nu=float(par['liner_nu']),
                liner_alpha_per_K=float(par['liner_alpha_per_K']), wrap_E1_Pa=E1, wrap_E2_Pa=E2, wrap_E3_Pa=E2,
                wrap_nu12=float(par['wrap_nu12']), wrap_nu13=float(par['wrap_nu12']), wrap_nu23=nu23,
                wrap_G12_Pa=float(asm['wrap_G12_Pa']), wrap_G13_Pa=float(asm['wrap_G12_Pa']),
                wrap_G23_Pa=E2 / (2 * (1 + nu23)), wrap_alpha1_per_K=a1, wrap_alpha2_per_K=a2,
                wrap_alpha3_per_K=a2)


def layer_stiffness(mat):
    """Pattern-1 stiffness (2, 6, 6) of liner and wrap in the cylindrical axes (r, theta, z), and
    thermal expansion (2, 3) in the same axes. Wrap axis 1 (fibre) is theta, 2 is r, 3 is z."""
    liner = lc.isotropic_pattern1(mat['liner_E_Pa'], mat['liner_nu'])
    E1, E2, E3 = mat['wrap_E1_Pa'], mat['wrap_E2_Pa'], mat['wrap_E3_Pa']
    # (r, theta, z) = (2, 1, 3): nu_rt = nu_21 = nu_12 E_2 / E_1, nu_rz = nu_23, nu_tz = nu_13.
    S = lc.orthotropic_compliance((E2, E1, E3), (mat['wrap_nu12'] * E2 / E1, mat['wrap_nu23'], mat['wrap_nu13']),
                                  (mat['wrap_G12_Pa'], mat['wrap_G23_Pa'], mat['wrap_G13_Pa']))
    wrap = lc.stiffness_pattern1(S)
    alpha = np.array([[mat['liner_alpha_per_K']] * 3,
                      [mat['wrap_alpha2_per_K'], mat['wrap_alpha1_per_K'], mat['wrap_alpha3_per_K']]])
    return np.array([liner, wrap]), alpha


def closed_form(mat, radii, pressure, dT, axial='zero_force'):
    """layered_cylinder.Solution of the two-layer cylinder."""
    C, alpha = layer_stiffness(mat)
    layers = [lc.Layer.from_pattern1(C[i], alpha[i]) for i in range(2)]
    return lc.solve(layers, radii, pressure, dT, axial)


def closed_form_hoop(mat, radii, pressure, dT, axial='zero_force'):
    """Hoop stresses (Pa) at the four probes of PROBES."""
    s = closed_form(mat, radii, pressure, dT, axial)
    a, b, c = radii
    r = {'r_inner': a, 'r_bond': b, 'r_outer': c}
    return [float(s.stress(r[nset], layer)[1]) for _, nset, layer in PROBES]


def element_layers(mesh, bond_radius):
    """Layer of every element, 0 liner and 1 wrap, from the mean radius of its corners."""
    X = mesh.coords[mesh.corners]
    return (np.hypot(X[..., 0], X[..., 1]).mean(axis=1) > bond_radius).astype(np.int64)


def gauss_fields(mesh, layers, xi, mat, dT):
    """At the points xi (Q, 3) of every element: physical points x (E, Q, 3), stiffness in the mesh
    axes (E, Q, 6, 6) (Pattern-1) and thermal strain tensors (E, Q, 3, 3)."""
    C_cyl, alpha = layer_stiffness(mat)
    x, _, _ = fem.geometry(mesh.coords[mesh.conn], xi)
    R = lc.cylindrical_basis(np.arctan2(x[..., 1], x[..., 0]))
    C = np.empty(x.shape[:2] + (6, 6))
    eps = np.empty(x.shape[:2] + (3, 3))
    for k in (0, 1):
        sel = layers == k
        C[sel] = lc.rotate_stiffness(C_cyl[k], R[sel])
        eps[sel] = lc.rotate_tensor2(np.diag(alpha[k]) * dT, R[sel])
    return x, C, eps


def thermal_forces(mesh, xi, w, C, eps):
    """Nodal forces (N, 3) in N equivalent to the eigenstrain eps (E, Q, 3, 3) with stiffness C
    (E, Q, 6, 6): f_a = sum_q w_q det J_q (C : eps*)_q grad N_a. Their sum is zero."""
    _, detJ, dNdx = fem.geometry(mesh.coords[mesh.conn], xi)
    sig = lc.contract(C, eps)
    fe = np.einsum('eq,eqij,eqaj->eai', detJ * w, sig, dNdx)
    F = np.zeros_like(mesh.coords)
    np.add.at(F, mesh.conn, fe)
    return F


def side_nodal(stress, mesh, layers, xi):
    """Nodal stress tensors (2, N, 3, 3) recovered from each layer's elements alone (NaN off the layer)."""
    out = np.full((2, len(mesh.coords), 3, 3), np.nan)
    for k in (0, 1):
        sel = layers == k
        out[k] = fem.gp_to_nodes(stress[sel], mesh.conn[sel], len(mesh.coords), xi)
    return out


def radial(t, xy):
    """Radial component e_r . t . e_r of tensors t (..., 3, 3) at points xy (..., >=2)."""
    th = np.arctan2(xy[..., 1], xy[..., 0])
    e = np.stack([np.cos(th), np.sin(th), np.zeros_like(th)], axis=-1)
    return np.einsum('...i,...ij,...j->...', e, t, e)


def read_record(run_dir):
    """The driver's n06.json of a run folder; FileNotFoundError when it is missing."""
    path = Path(run_dir) / RUN_RECORD
    if not path.exists():
        raise FileNotFoundError(f'{path} not found: N06 runs are made with tools/run_n06.py')
    return json.loads(path.read_text())


def _top_delta(deck):
    """Prescribed u_z (m) of the top plane in step 2, from the deck's tabular value."""
    for bc in deck['boundary_conditions']['dirichlet']:
        if bc['region'] == 'top':
            value = bc['value']
            return float(np.asarray(value['table'], dtype=float)[-1, 1]) if isinstance(value, dict) else float(value)
    raise ValueError('the deck holds no top plane')


def extract(run_dir, case_spec, conventions=None, mesh_file=None):
    spec = load_case(case_spec)
    par, acc = spec['parameters'], spec['proposed_acceptance']
    conv = resolve(conventions)
    deck, mesh, res, _, warnings = load_run(run_dir, ['displacement', 'stress'], mesh_file, ELEMENTS)
    element = element_type(deck)
    rec = read_record(run_dir)
    radii = [float(v) for v in par['radii_m']]
    p = float(par['pressure_Pa'])
    dT = float(rec['delta_T_K'])
    if dT not in [float(v) for v in par['delta_T_K']]:
        raise ValueError(f'run delta_T_K {dT} is not one of the case values {par["delta_T_K"]}')
    load_case_index = [float(v) for v in par['delta_T_K']].index(dT)
    mat = material(par, {k: rec['material'][k] for k in ASSUMED})
    check_deck_values({k: (rec['material'].get(k), v) for k, v in mat.items()})
    check_deck_values({'pressure_Pa': (rec.get('pressure_Pa'), p), 'r_a': (rec['radii_m'][0], radii[0]),
                       'r_b': (rec['radii_m'][1], radii[1]), 'r_c': (rec['radii_m'][2], radii[2])})
    if missing(conv, 'stress_components', GAUSS_KEY[element]):
        raise ValueError('stress conventions not settled: ' + ', '.join(missing(conv, 'stress_components',
                                                                                GAUSS_KEY[element])))
    xi = gauss_xi(conv, element)
    w = fem.solver_rule(mesh.nodes_per_element)[1]
    layers = element_layers(mesh, radii[1])
    _, C, eps_star = gauss_fields(mesh, layers, xi, mat, dT)
    fill = Path(run_dir) / FILL_RECORD
    if fill.exists():
        saved = np.load(fill)
        if saved['C_voigt'].shape != C.shape or not np.allclose(saved['C_voigt'], C, rtol=1e-12,
                                                                 atol=1e-12 * np.abs(C).max()):
            raise ValueError(f'{fill}: the stiffness the driver filled differs from the one recomputed here')
    else:
        warnings.append(f'{FILL_RECORD} not in the run folder; the filled stiffness is not cross-checked')

    times = [float(s.time) for s in res.steps]
    s1, s2 = res.at_time(1.0), res.at_time(2.0)
    if s1 is None or s2 is None:
        raise ValueError(f'N06 needs the written steps at t = 1 and t = 2; written times {times}')
    h = float(np.ptp(mesh.coords[:, 2]))
    delta = _top_delta(deck)
    _, detJ, _ = fem.geometry(mesh.coords[mesh.conn], xi)
    dV = detJ * w

    sig_out, sig, consist = [], [], 0.0
    sig_star = lc.contract(C, eps_star)
    for s in (s1, s2):
        so = fem.voigt_to_tensor(s.fields['stress'], conv['stress_components'])
        # The solver stress must be the filled stiffness times the strain of its own displacement.
        from_u = lc.contract(C, fem.strain(mesh.coords, mesh.conn, s.fields['displacement'], xi))
        consist = max(consist, float(np.abs(so - from_u).max() / np.abs(so).max()))
        sig_out.append(so)
        sig.append(so - sig_star)
    N1, N2 = (float(np.einsum('eq,eq->', dV, t[..., 2, 2]) / h) for t in sig)
    lam = -N1 / (N2 - N1)
    stress = sig[0] + lam * (sig[1] - sig[0])
    u = s1.fields['displacement'] + lam * (s2.fields['displacement'] - s1.fields['displacement'])
    eps0 = lam * delta / h

    sol = closed_form(mat, radii, p, dT)
    sol_ps = closed_form(mat, radii, p, dT, 'plane_strain')
    vendor = [1e6 * float(v) for v in par['target_MPa'][load_case_index]]
    nodal = side_nodal(stress, mesh, layers, xi)
    nodal_ps = side_nodal(sig[0], mesh, layers, xi)
    limit = acc['each_hoop_error_pct_max']
    rows, series = [], []
    r_of = {'r_inner': radii[0], 'r_bond': radii[1], 'r_outer': radii[2]}
    heated = dT != 0.0
    case_tag = f'dT={dT:g} K'
    for (probe, nset, k), ref_v in zip(PROBES, vendor):
        nodes = mesh.nsets[nset]
        hoop = fem.hoop(nodal[k, nodes], mesh.coords[nodes])
        mean = float(hoop.mean())
        pos = f'{probe} ({LAYER_NAMES[k]} side, r = {1e3 * r_of[nset]:g} mm), mean over {len(nodes)} nodes'
        note = f'{LAYER_NAMES[k]} elements only; range {hoop.min():.6g} to {hoop.max():.6g} Pa'
        ref_c = float(sol.stress(r_of[nset], k)[1])
        disputed = heated and probe == 'outer_25'
        if disputed:
            rows.append(metric('hoop_stress', 'Pa', mean, ref_v, 'scalar_pct', scalar_pct(mean, ref_v), None,
                               position=pos, time_s=2.0, variant=f'vendor, {case_tag}',
                               note=note + '; disputed target (1056.0 MPa OptiStruct, 1096 MPa Abaqus manual): '
                                           'not judged until the original R0031 table is checked',
                               source=SRC_VENDOR))
        else:
            rows.append(metric('hoop_stress', 'Pa', mean, ref_v, 'scalar_pct', scalar_pct(mean, ref_v), limit,
                               position=pos, time_s=2.0, variant=f'vendor, {case_tag}', note=note,
                               source=SRC_VENDOR))
        rows.append(metric('hoop_stress', 'Pa', mean, ref_c, 'scalar_pct', scalar_pct(mean, ref_c), limit,
                           position=pos, time_s=2.0, variant=f'closed form, {case_tag}',
                           note=note + f'; nu23 = {mat["wrap_nu23"]:g}', source=SRC_CLOSED))
        hoop_ps = fem.hoop(nodal_ps[k, nodes], mesh.coords[nodes])
        ref_ps = float(sol_ps.stress(r_of[nset], k)[1])
        rows.append(metric('hoop_stress', 'Pa', float(hoop_ps.mean()), ref_ps, 'scalar_pct',
                           scalar_pct(float(hoop_ps.mean()), ref_ps), position=pos, time_s=1.0,
                           variant=f'plane strain step, {case_tag}',
                           note='step 1 alone (top plane held at u_z = 0) against the plane-strain closed form; '
                                'diagnostic, no limit', source=SRC_CLOSED.replace('zero net axial force',
                                                                                  'plane strain')))
        series.append(dict(probe=probe, layer=LAYER_NAMES[k], radius_m=r_of[nset], hoop_Pa=mean,
                           hoop_min_Pa=float(hoop.min()), hoop_max_Pa=float(hoop.max()), vendor_Pa=ref_v,
                           closed_form_Pa=ref_c, radial_Pa=float(radial(nodal[k, nodes], mesh.coords[nodes]).mean())))

    bond = mesh.nsets['r_bond']
    sr = [radial(nodal[k, bond], mesh.coords[bond]) for k in (0, 1)]
    jump = 100.0 * abs(float(sr[0].mean() - sr[1].mean())) / p
    worst = 100.0 * float(np.abs(sr[0] - sr[1]).max()) / p
    ref_sr = float(sol.stress(radii[1], 0)[0])
    rows.append(metric('radial_traction_jump', '% of p', jump, 0.0, 'abs', jump, acc['radial_jump_over_pressure_pct_max'],
                       position=f'r = {1e3 * radii[1]:g} mm, means over {len(bond)} bond nodes', time_s=2.0,
                       variant=case_tag,
                       note=f'|mean sigma_r(liner side) - mean sigma_r(wrap side)| / p; largest at one node '
                            f'{worst:.4g} %; mean sigma_r liner {sr[0].mean():.6g} Pa, wrap {sr[1].mean():.6g} Pa, '
                            f'closed form {ref_sr:.6g} Pa', source='cases/N06.yaml proposed_acceptance'))
    hoop_jump = series[1]['hoop_Pa'] - series[2]['hoop_Pa']
    ref_jump = series[1]['closed_form_Pa'] - series[2]['closed_form_Pa']
    rows.append(metric('hoop_stress_jump', 'Pa', hoop_jump, ref_jump, 'scalar_pct', scalar_pct(hoop_jump, ref_jump),
                       position=f'r = {1e3 * radii[1]:g} mm, liner side minus wrap side', time_s=2.0,
                       variant=case_tag, note='diagnostic of the orientation fill; no limit', source=SRC_CLOSED))
    rows.append(metric('axial_strain', '1', eps0, sol.eps0, 'scalar_pct', scalar_pct(eps0, sol.eps0),
                       time_s=2.0, variant=case_tag,
                       note=f'lambda delta / h with lambda = {lam:.9g}; net axial force N1 = {N1:.6g} N (plane strain), '
                            f'N2 = {N2:.6g} N (u_z top = {delta:.6g} m); no limit', source=SRC_CLOSED))
    rows.append(blocked('finest_pair_hoop_change', '%', None, 'pct_change', acc['finest_pair_change_pct_max'],
                        'needs a refinement series, not a single run', variant=case_tag,
                        source='cases/N06.yaml proposed_acceptance'))
    rows.append(metric('stress_field_consistency', '1', consist, 0.0, 'abs', consist, time_s=2.0,
                       note='largest |sigma_solver - C_gp : eps(u)| / max |sigma_solver| over both steps, with the '
                            'stiffness the driver filled; near round-off when the field fill is in effect',
                       source='solver stress and displacement output'))
    F = nodal_loads(deck, mesh).sum(axis=0)
    F_ref = np.array([p * radii[0] * h, p * radii[0] * h, 0.0])
    err = float(np.linalg.norm(F - F_ref) / np.linalg.norm(F_ref))
    rows.append(metric('applied_load_resultant', 'N', F.tolist(), F_ref.tolist(), 'resultant_rel', err,
                       note='input check: sum of deck nodal forces (pressure, plus thermal forces of zero sum) '
                            'against p a h in x and y; no limit', source='cases/N06.yaml pressure_Pa, radii_m'))
    for s in (s1, s2):
        res_u = dirichlet_residual(deck, mesh, 'displacement', s.fields['displacement'], s.time)
        rows.append(metric('dirichlet_residual_displacement', 'm', res_u, 0.0, 'abs', res_u, time_s=s.time,
                           note=f'largest constrained component; max |u| = {np.abs(u).max():.6g} m after combination',
                           source='resolved.yaml dirichlet'))
    if rec.get('assumed_note'):
        warnings.append(rec['assumed_note'])
    return result('N06', case_tag, name_element(rows, element), warnings, series={'probes': series})
