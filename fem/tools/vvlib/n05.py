"""N05: laminated strip in three-point bending (NAFEMS R0031 test 1), quarter model with every ply
meshed on its own.

Geometry and lay-up. GEOMETRY holds the span L = 30 mm between the supports, the total thickness
1 mm and the seven plies 0/90/0/90/0/90/0 of 0.1, 0.1, 0.1, 0.4, 0.1, 0.1, 0.1 mm, bottom first,
recorded from the vendor descriptions of the test (OptiStruct OS-V 0500, Abaqus R0031(1)), not
from the NAFEMS report. The layered beam with these values gives 683.9 MPa at E and -4.10 MPa at
the first interface, the two vendor targets, which supports the transcription. ASSUMED holds what
the transcriptions do not fix: the overhang beyond A, the width, the position of D along the span,
nu_13 and E_3. Fibre direction 1 is x in the 0 degree plies and y in the 90 degree plies; axis 3
is z in both.

Frame (tools/mesh_n05.py): support line A at x = 0 on the bottom face, load line C at x = L / 2
on the top face, mid-span plane x = L / 2 and mid-width plane y = 0 are symmetry planes. Points:
E at (L / 2, 0, -t / 2), the bottom of the mid-span section; D at (x_D, 0, z_1), z_1 the interface
between the bottom ply and the next. The shear resultant between A and C is negative in this frame,
which is the sign of the vendor shear target.

Field fill. The solver runs the small-strain route with one Elastic.model 'field' card. The
driver fills every (element, Gauss point) with the ply stiffness rotated about z to the mesh axes
(orthotropic.rotate_stiffness); the extraction recomputes the field and compares it with the one
the driver saved.

Point stresses. Direct extrapolation: Gauss point stresses extrapolated to the element nodes and
averaged at a node over the elements of one ply only, so each side of an interface is recovered
separately. Equilibrium recovery: tau_xz(z) = -int_{bottom}^{z} (d sigma_xx / dx + d sigma_xy / dy)
dz' along the line x = x_D, y = 0 with a free bottom face. The derivatives are those of the
ply-wise nodal field of the direct extrapolation, interpolated with the shape functions of the
elements next to the line, and the elements on both sides of the line are averaged (a central
difference on HEX8). An element's own extrapolated field is not used: the HEX8 strain eps_xx does
not vary along the element's own x axis, so its sigma_xx gradient there is close to zero.
"""
import json
from pathlib import Path

import numpy as np

from . import fem
from . import laminated_beam as lb
from . import orthotropic as ot
from .common import (blocked, check_deck_values, dirichlet_residual, element_type, load_case, load_run, metric,
                     name_element, nodal_loads, result, scalar_pct)
from .conventions import GAUSS_KEY, gauss_xi, missing, resolve

ELEMENTS = ('hex8', 'hex20')
RUN_RECORD = 'n05.json'
FILL_RECORD = 'field_fill.npz'

# Vendor transcriptions (OptiStruct OS-V 0500, Abaqus R0031(1)), to be confirmed against R0031.
GEOMETRY = dict(span_m=0.030, ply_thickness_m=[1e-4, 1e-4, 1e-4, 4e-4, 1e-4, 1e-4, 1e-4],
                ply_angle_deg=[0.0, 90.0, 0.0, 90.0, 0.0, 90.0, 0.0])
# Not fixed by the transcriptions. Overhang and width do not enter the beam solution; x_D is mid-way
# between A and C, where the beam shear is uniform; nu_13 = nu_23 and E_3 = E_2.
ASSUMED = dict(overhang_m=0.005, width_m=0.010, x_D_m=0.0075, nu13=0.3, E3_Pa=5.0e9)
GEOMETRY.update({k: ASSUMED[k] for k in ('overhang_m', 'width_m', 'x_D_m')})

SRC_VENDOR = 'cases/N05.yaml targets (vendor transcriptions STRIP, STRIPA)'
SRC_BEAM = 'tools/vvlib/laminated_beam.py, layered beam with shear deflection'


def material(par, assumed=None):
    """Ply constants in the material axes from the case parameters and the assumed values."""
    asm = dict(ASSUMED, **(assumed or {}))
    return dict(E1_Pa=float(par['E1_Pa']), E2_Pa=float(par['E2_Pa']), E3_Pa=float(asm['E3_Pa']),
                nu12=float(par['nu12']), nu13=float(asm['nu13']), nu23=float(par['nu23']),
                G12_Pa=float(par['G12_Pa']), G13_Pa=float(par['G13_Pa']), G23_Pa=float(par['G23_Pa']))


def ply_stiffness(mat):
    """Pattern-1 stiffness (6, 6) of a ply in its material axes (Pa)."""
    S = ot.orthotropic_compliance((mat['E1_Pa'], mat['E2_Pa'], mat['E3_Pa']), (mat['nu12'], mat['nu13'], mat['nu23']),
                                  (mat['G12_Pa'], mat['G13_Pa'], mat['G23_Pa']))
    return ot.stiffness_pattern1(S)


def ply_stiffness_mesh(mat, angles=None):
    """Pattern-1 stiffness (n_ply, 6, 6) of every ply in the mesh axes."""
    angles = GEOMETRY['ply_angle_deg'] if angles is None else angles
    C = ply_stiffness(mat)
    return np.array([ot.rotate_stiffness(C, ot.rotation_z(a)) for a in angles])


def interfaces(geometry=None):
    """Ply interface heights (n + 1,) in m, bottom first, centred on z = 0."""
    t = np.asarray((geometry or GEOMETRY)['ply_thickness_m'], dtype=float)
    return np.concatenate([[0.0], np.cumsum(t)]) - t.sum() / 2


def element_plies(mesh, z_interfaces):
    """Ply index of every element from the height of its corner mean."""
    zc = mesh.coords[mesh.corners][..., 2].mean(axis=1)
    return np.clip(np.searchsorted(z_interfaces, zc) - 1, 0, len(z_interfaces) - 2).astype(np.int64)


def gauss_fields(mesh, plies, mat, n_gp, angles=None):
    """Stiffness (E, Q, 6, 6) in the mesh axes at the Q Gauss points of every element."""
    Cp = ply_stiffness_mesh(mat, angles)
    return np.ascontiguousarray(np.broadcast_to(Cp[plies][:, None], (len(plies), n_gp, 6, 6)))


def beam_reference(mat, q, geometry=None, mode='free'):
    """Layered beam values for the case: sigma_xx at E, tau_xz at the two outer interfaces (both
    plies 1-2 from the bottom and from the top), deflection at mid-span, with the beam parts."""
    g = geometry or GEOMETRY
    z = interfaces(g)
    E, G = lb.ply_moduli(ply_stiffness_mesh(mat, g['ply_angle_deg']), mode)
    beam = lb.LayeredBeam(z, E, G)
    ref = lb.three_point(beam, g['span_m'], q)
    ref.update(sigma_E=beam.sigma_xx(ref['M'], z[0], 'above'), tau_D=beam.tau_xz(ref['V'], z[1]),
               tau_D_top=beam.tau_xz(ref['V'], z[-2]), EI=beam.EI, beam=beam)
    return ref


def stiffness_matrix(mesh, C, xi, w):
    """Global stiffness (3N, 3N) in N/m with the per-point stiffness C (E, Q, 6, 6) at points xi."""
    import scipy.sparse as sp
    _, detJ, dNdx = fem.geometry(mesh.coords[mesh.conn], xi)
    T = ot.to_tensor4(C)
    n = mesh.nodes_per_element
    Ke = np.einsum('eq,eqaj,eqijkl,eqbl->eaibk', detJ * w, dNdx, T, dNdx, optimize=True)
    Ke = Ke.reshape(len(mesh.conn), 3 * n, 3 * n)
    dof = (3 * mesh.conn[:, :, None] + np.arange(3)).reshape(len(mesh.conn), -1)
    N = 3 * len(mesh.coords)
    return sp.csr_matrix((Ke.ravel(), (np.repeat(dof, 3 * n, axis=1).ravel(), np.tile(dof, (1, 3 * n)).ravel())),
                         shape=(N, N))


def direct_solve(mesh, C, F, deck, xi, w):
    """Direct sparse solve of the discrete problem the solver sees: stiffness from C at the solver's
    Gauss points, nodal forces F (N, 3), the deck's zero Dirichlet conditions. Returns u (N, 3) in m
    and the Gauss point stress (E, Q, 3, 3) in Pa."""
    import scipy.sparse.linalg as spl
    K = stiffness_matrix(mesh, C, xi, w)
    fixed = np.zeros(K.shape[0], dtype=bool)
    for bc in deck['boundary_conditions']['dirichlet']:
        if float(bc['value']) != 0.0:
            raise ValueError('only zero Dirichlet conditions are supported')
        for c in bc['components']:
            fixed[3 * mesh.nsets[bc['region']] + 'xyz'.index(c)] = True
    u = np.zeros(K.shape[0])
    free = ~fixed
    u[free] = spl.spsolve(K[free][:, free].tocsc(), np.asarray(F, dtype=float).ravel()[free])
    u = u.reshape(-1, 3)
    return u, ot.contract(C, fem.strain(mesh.coords, mesh.conn, u, xi))


def ply_side_nodal(stress, mesh, plies, xi, nodes):
    """Nodal stress tensors {ply: (len(nodes), 3, 3)} at `nodes`, each recovered from the elements of
    that ply alone; a ply that does not touch a node gives NaN there."""
    nodes = np.asarray(nodes)
    touch = np.flatnonzero(np.isin(mesh.conn, nodes).any(axis=1))
    out = {}
    for k in np.unique(plies[touch]):
        sel = touch[plies[touch] == k]
        nodal = fem.gp_to_nodes(stress[sel], mesh.conn[sel], len(mesh.coords), xi)
        out[int(k)] = nodal[nodes]
    return out


def equilibrium_shear(stress, mesh, plies, xi, x_line, n_pts=4):
    """tau_xz along the line x = x_line, y = 0 from equilibrium (see the module docstring).
    Returns rows (z_bottom, z_top, tau at z_top) of the element layers and the elements used.
    Needs axis-aligned bricks."""
    corners = mesh.coords[mesh.corners]
    lo, hi = corners.min(axis=1), corners.max(axis=1)
    scale = float(np.ptp(mesh.coords, axis=0).max())
    tol = 1e-9 * scale
    sel = np.flatnonzero((lo[:, 0] <= x_line + tol) & (hi[:, 0] >= x_line - tol) & (np.abs(lo[:, 1]) <= tol))
    if not len(sel):
        raise ValueError(f'no elements meet the line x = {x_line} m, y = 0')
    nodes = np.unique(mesh.conn[sel])
    where = np.full(len(mesh.coords), -1)
    where[nodes] = np.arange(len(nodes))
    side = ply_side_nodal(stress, mesh, plies, xi, nodes)
    g, gw = np.polynomial.legendre.leggauss(n_pts)
    layers = {}
    for e in sel:
        a, b = lo[e], hi[e]
        if not np.allclose(corners[e], np.where(fem.CORNERS > 0, b, a), rtol=0, atol=tol):
            raise ValueError(f'element row {e} is not an axis-aligned brick')
        xi_x = 2 * (x_line - a[0]) / (b[0] - a[0]) - 1
        pts = np.column_stack([np.full(n_pts, xi_x), np.full(n_pts, -1.0), g])
        _, _, dNdx = fem.geometry(mesh.coords[mesh.conn[e]][None], pts)
        ev = side[int(plies[e])][where[mesh.conn[e]]]
        f = (np.einsum('qa,a->q', dNdx[0, :, :, 0], ev[:, 0, 0]) +
             np.einsum('qa,a->q', dNdx[0, :, :, 1], ev[:, 0, 1]))
        key = (round(a[2] / tol), round(b[2] / tol))
        layers.setdefault(key, (a[2], b[2], []))[2].append(0.5 * (b[2] - a[2]) * float(np.sum(gw * f)))
    rows, tau = [], 0.0
    for key in sorted(layers):
        za, zb, parts = layers[key]
        tau -= float(np.mean(parts))
        rows.append((float(za), float(zb), tau))
    return rows, sel


def read_record(run_dir):
    """The driver's n05.json of a run folder; FileNotFoundError when it is missing."""
    path = Path(run_dir) / RUN_RECORD
    if not path.exists():
        raise FileNotFoundError(f'{path} not found: N05 runs are made with tools/run_n05.py')
    return json.loads(path.read_text())


def _at(rows_eq, z, tol):
    hits = [t for _, zb, t in rows_eq if abs(zb - z) <= tol]
    return hits[0] if hits else float('nan')


def extract(run_dir, case_spec, conventions=None, mesh_file=None):
    spec = load_case(case_spec)
    par, acc = spec['parameters'], spec['proposed_acceptance']
    tgt = par['targets']
    conv = resolve(conventions)
    deck, mesh, res, _, warnings = load_run(run_dir, ['displacement', 'stress'], mesh_file, ELEMENTS)
    element = element_type(deck)
    rec = read_record(run_dir)
    geo = dict(GEOMETRY, **{k: rec['geometry'][k] for k in GEOMETRY})
    mat = material(par, {k: rec['material'][k] for k in ('nu13', 'E3_Pa')})
    check_deck_values({k: (rec['material'].get(k), v) for k, v in mat.items()})
    q = float(par['line_load_N_m'])
    check_deck_values({'line_load_N_m': (rec.get('line_load_N_m'), q)})
    for k in ('span_m', 'ply_thickness_m', 'ply_angle_deg'):
        if not np.allclose(np.asarray(geo[k], dtype=float), np.asarray(GEOMETRY[k], dtype=float), rtol=1e-12):
            warnings.append(f'run geometry {k} = {geo[k]} differs from the transcription {GEOMETRY[k]}')
    if rec.get('solver_kind', 'tifem') != 'tifem':
        warnings.append(f'results from {rec["solver_kind"]}, not from TiFEM: a reference of the discrete problem')
    if missing(conv, 'stress_components', GAUSS_KEY[element]):
        raise ValueError('stress conventions not settled: ' + ', '.join(missing(conv, 'stress_components',
                                                                                GAUSS_KEY[element])))
    xi = gauss_xi(conv, element)
    z_if = interfaces(geo)
    plies = element_plies(mesh, z_if)
    C = gauss_fields(mesh, plies, mat, len(xi), geo['ply_angle_deg'])
    fill = Path(run_dir) / FILL_RECORD
    if fill.exists():
        saved = np.load(fill)
        if saved['C_voigt'].shape != C.shape or not np.allclose(saved['C_voigt'], C, rtol=1e-12,
                                                                 atol=1e-12 * np.abs(C).max()):
            raise ValueError(f'{fill}: the stiffness the driver filled differs from the one recomputed here')
    else:
        warnings.append(f'{FILL_RECORD} not in the run folder; the filled stiffness is not cross-checked')

    s = res.at_time(float(deck['solver']['time']['total']))
    if s is None:
        raise ValueError(f'no step written at the total time; written times {[float(t.time) for t in res.steps]}')
    stress = fem.voigt_to_tensor(s.fields['stress'], conv['stress_components'])
    u = s.fields['displacement']
    from_u = ot.contract(C, fem.strain(mesh.coords, mesh.conn, u, xi))
    consist = float(np.abs(stress - from_u).max() / np.abs(stress).max())

    tol = 1e-9 * float(np.ptp(mesh.coords, axis=0).max())
    ref = beam_reference(mat, q, geo, 'free')
    ref_cyl = beam_reference(mat, q, geo, 'cylindrical')
    names = [f'ply {k + 1} ({int(a)} deg)' for k, a in enumerate(geo['ply_angle_deg'])]
    rows, series = [], {}

    # E: bending stress (bottom ply) and deflection.
    e_node = mesh.nsets['point_E']
    if len(e_node) != 1:
        raise ValueError(f'node set point_E holds {len(e_node)} nodes')
    sig_E = float(ply_side_nodal(stress, mesh, plies, xi, e_node)[0][0, 0, 0])
    w_E = float(u[e_node[0], 2])
    pos_E = f'E (x = {1e3 * geo["span_m"] / 2:g} mm, y = 0, z = {1e3 * z_if[0]:g} mm)'
    sig_lim, w_lim, tau_lim = (acc['bending_stress_error_pct_max'], acc['deflection_error_pct_max'],
                               acc['shear_stress_error_pct_max'])
    rows.append(metric('bending_stress', 'Pa', sig_E, float(tgt['sigma_E_Pa']), 'scalar_pct',
                       scalar_pct(sig_E, float(tgt['sigma_E_Pa'])), sig_lim, position=pos_E, variant='vendor',
                       note='sigma_xx, bottom ply elements only, direct extrapolation', source=SRC_VENDOR))
    rows.append(metric('bending_stress', 'Pa', sig_E, ref['sigma_E'], 'scalar_pct', scalar_pct(sig_E, ref['sigma_E']),
                       sig_lim, position=pos_E, variant='layered beam',
                       note='sigma_xx, bottom ply elements only; beam with free width (sigma_yy = 0)', source=SRC_BEAM))
    for variant, r, lim, src in (('vendor', float(tgt['w_E_m']), w_lim, SRC_VENDOR),
                                 ('layered beam', ref['w'], w_lim, SRC_BEAM),
                                 ('layered beam, cylindrical', ref_cyl['w'], None, SRC_BEAM)):
        note = 'u_z of the node' if variant == 'vendor' else (
            f'bending {ref["w_bending"]:.6g} m + shear {ref["w_shear"]:.6g} m' if lim else
            'beam in cylindrical bending; diagnostic, no limit')
        rows.append(metric('deflection', 'm', w_E, r, 'scalar_pct', scalar_pct(w_E, r), lim, position=pos_E,
                           variant=variant, note=note, source=src))

    # D: interlaminar shear at the first interface from the bottom (scored) and from the top.
    col = mesh.nsets['column_D']
    zc = mesh.coords[col, 2]
    order = np.argsort(zc)
    col, zc = col[order], zc[order]
    side = ply_side_nodal(stress, mesh, plies, xi, col)
    eq_rows, eq_elems = equilibrium_shear(stress, mesh, plies, xi, float(geo['x_D_m']))
    closure = eq_rows[-1][2]
    tau_scale = max(abs(t) for _, _, t in eq_rows)
    for label, k_if, ref_tau, scored in (('D', 1, ref['tau_D'], True), ('D top', len(z_if) - 2, ref['tau_D_top'],
                                                                        False)):
        z = z_if[k_if]
        node = int(np.flatnonzero(np.abs(zc - z) <= tol)[0])
        pos = f'{label} (x = {1e3 * geo["x_D_m"]:g} mm, y = 0, z = {1e3 * z:g} mm, {names[k_if - 1]} / {names[k_if]})'
        values = [('below', float(side[k_if - 1][node, 0, 2]),
                   f'{names[k_if - 1]} elements only, direct extrapolation'),
                  ('above', float(side[k_if][node, 0, 2]), f'{names[k_if]} elements only, direct extrapolation'),
                  ('equilibrium', _at(eq_rows, z, tol),
                   f'equilibrium recovery from the bottom face over {len(eq_elems)} elements; top-face closure '
                   f'{closure:.4g} Pa ({100 * abs(closure) / tau_scale:.3g} % of the largest value)')]
        for method, v, note in values:
            if scored:
                rows.append(metric('interlaminar_shear', 'Pa', v, float(tgt['tau_D_Pa']), 'scalar_pct',
                                   scalar_pct(v, float(tgt['tau_D_Pa'])), tau_lim, position=pos,
                                   variant=f'vendor, {method}', note='tau_xz; ' + note, source=SRC_VENDOR))
            rows.append(metric('interlaminar_shear', 'Pa', v, ref_tau, 'scalar_pct', scalar_pct(v, ref_tau),
                               tau_lim if scored else None, position=pos, variant=f'layered beam, {method}',
                               note='tau_xz; ' + note + ('' if scored else '; diagnostic, no limit'), source=SRC_BEAM))

    # Through-thickness traces on each side of every interface.
    beam = ref['beam']
    trace = []
    for k, vals in sorted(side.items()):
        for r, node in enumerate(col):
            if np.isnan(vals[r, 0, 0]):
                continue
            z = float(zc[r])
            where = 'bottom of ply' if abs(z - z_if[k]) <= tol else ('top of ply' if abs(z - z_if[k + 1]) <= tol
                                                                      else 'inside')
            trace.append(dict(x_m=float(geo['x_D_m']), z_m=z, ply=k + 1, angle_deg=geo['ply_angle_deg'][k],
                              where=where, sigma_xx_Pa=float(vals[r, 0, 0]), tau_xz_Pa=float(vals[r, 0, 2]),
                              beam_sigma_xx_Pa=float(-(q * geo['x_D_m'] / 2) * (z - beam.z0) * beam.E[k] / beam.EI),
                              beam_tau_xz_Pa=beam.tau_xz(ref['V'], z)))
    series['column_D'] = trace
    series['equilibrium_D'] = [dict(z_bottom_m=za, z_top_m=zb, tau_xz_top_Pa=t,
                                    beam_tau_xz_top_Pa=beam.tau_xz(ref['V'], zb)) for za, zb, t in eq_rows]
    colE = mesh.nsets['column_E']
    zE = mesh.coords[colE, 2]
    oE = np.argsort(zE)
    colE, zE = colE[oE], zE[oE]
    sideE = ply_side_nodal(stress, mesh, plies, xi, colE)
    traceE = []
    for k, vals in sorted(sideE.items()):
        for r in range(len(colE)):
            if np.isnan(vals[r, 0, 0]):
                continue
            traceE.append(dict(x_m=float(geo['span_m'] / 2), z_m=float(zE[r]), ply=k + 1,
                               angle_deg=geo['ply_angle_deg'][k], sigma_xx_Pa=float(vals[r, 0, 0]),
                               beam_sigma_xx_Pa=beam.sigma_xx(ref['M'], float(zE[r]),
                                                              'above' if abs(zE[r] - z_if[k]) <= tol else 'below'),
                               u_z_m=float(u[colE[r], 2])))
    series['column_E'] = traceE

    rows.append(blocked('mesh_convergence', '%', None, 'pct_change', None,
                        'needs the refinement series of the study, not a single run',
                        source='cases/N05.yaml study'))
    rows.append(metric('stress_field_consistency', '1', consist, 0.0, 'abs', consist,
                       note='largest |sigma_solver - C_gp : eps(u)| / max |sigma_solver| with the stiffness the driver '
                            'filled; near round-off when the field fill is in effect',
                       source='solver stress and displacement output'))
    F = nodal_loads(deck, mesh).sum(axis=0)
    F_ref = np.array([0.0, 0.0, -q * geo['width_m'] / 4])
    err = float(np.linalg.norm(F - F_ref) / np.linalg.norm(F_ref))
    rows.append(metric('applied_load_resultant', 'N', F.tolist(), F_ref.tolist(), 'resultant_rel', err,
                       note='input check: sum of deck nodal forces against -q b / 4 (quarter of the width, half '
                            'of the line on the mid-span plane); no limit', source='cases/N05.yaml line_load_N_m'))
    res_u = dirichlet_residual(deck, mesh, 'displacement', u, s.time)
    rows.append(metric('dirichlet_residual_displacement', 'm', res_u, 0.0, 'abs', res_u, time_s=s.time,
                       note='largest constrained component', source='resolved.yaml dirichlet'))
    warnings.append('geometry, ply order and nu13, E3, width, overhang and x_D are transcriptions or assumptions '
                    '(vvlib/n05.py GEOMETRY, ASSUMED); not confirmed against R0031')
    return result('N05', element, name_element(rows, element), warnings, series=series)
