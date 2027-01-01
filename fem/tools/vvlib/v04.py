"""V04: quarter notched round bar pulled quasi-statically, classical GTN or J2 (no damage).

A run folder holds resolved.yaml, probes.csv (one row per accepted load step, written by
tools/run_v04.py), run_status.json and results/ (npz step folders). The quarter model is
symmetric in x and y about the bar axis z; axial forces are multiplied by four for the full bar.
Extension is the mean u_z of node set loaded_end, the end z = 0 being held (fixed_end).

Coordinates of the .inp mesh are multiplied by the deck's mesh.scale_factor (mm to m); Dirichlet
values are in m and are not scaled. The mesh has 8-node (C3D8, mesh.element_type hex8) or 20-node
(C3D20, hex20) bricks; both have eight Gauss points per element.

The probe reaction of a node set is the sum of the z internal force over its nodes at the
converged state, from the solver residual r = f_int - f_ext with no external loads.

For a completed run, void fraction, void growth and triaxiality are reported only when the
in-element pressure oscillation of the final step is within PRESSURE_OSCILLATION_P95_MAX; when it
is larger or cannot be evaluated, their rows are blocked and the value is kept in the reason. An
incomplete run is not screened: void fraction and void growth keep their values up to the last
accepted load step, without an error or a limit check and with "not judged" in the note, and
triaxiality is blocked.

Two runs are compared with compare(): the largest force difference at matched extension, in
percent of the peak force of the second (reference) run.
"""
import csv
import json
import tempfile
from pathlib import Path

import numpy as np

from . import fem, io
from .common import (PACKAGE_ROOT, blocked, check_deck_values, check_fields, check_order,  # noqa: F401
                     element_mismatch, element_type, load_case, mesh_path, metric, result, table_value)
from .fem import EDGES, FACE_EDGES

# Element types the V04 bar runs with: bricks only.
ELEMENT_NODES = {'hex8': 8, 'hex20': 20}

CASE_ID = 'V04'
SYMMETRY_FACTOR = 4.0
REGIONS = ('sym_x', 'sym_y', 'fixed_end', 'loaded_end')
FIELDS = ('displacement', 'stress', 'peeq', 'volfrc', 'triaxiality')
CONVERGED = ('converged', 'converged_at_floor')
SRC_CASE = 'cases/V04.yaml'
SRC_DECK = 'inputs/V04.yaml'

# Largest accepted 95th percentile of the in-element pressure range over the element-mean von Mises
# stress. Proposed screening value; it is not part of the case file.
PRESSURE_OSCILLATION_P95_MAX = 0.5
SRC_SCREEN = 'tools/vvlib/v04.py PRESSURE_OSCILLATION_P95_MAX (proposed)'

# Per accepted load step, quarter model, SI units. kinetic_energy_J stays empty for quasi-static
# runs. external_work_J is the trapezoidal integral of reaction_loaded_z_N over u_end_m.
PROBE_COLUMNS = ('probe', 'step', 'time_s', 'dt_s', 'u_end_m', 'u_end_target_m', 'u_fixed_m',
                 'reaction_loaded_z_N', 'reaction_fixed_z_N', 'free_residual_max_N', 'max_void_fraction',
                 'max_peeq', 'newton_status', 'newton_iterations', 'external_work_J', 'kinetic_energy_J')
TEXT_COLUMNS = ('newton_status',)


# Probe file ------------------------------------------------------------------------------------

def _probe_cell(v):
    if v is None:
        return ''
    if isinstance(v, (bool, np.bool_)):
        return 'true' if v else 'false'
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    return str(v)


def append_probe(path, row):
    """Append one row (dict keyed by PROBE_COLUMNS; missing keys are empty) to probes.csv,
    writing the header when the file is new."""
    path = Path(path)
    new = not path.exists()
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=PROBE_COLUMNS)
        if new:
            w.writeheader()
        w.writerow({k: _probe_cell(row.get(k)) for k in PROBE_COLUMNS})


def read_probes(path):
    """probes.csv as a dict of columns: float arrays (empty cells NaN), lists of str for the
    text columns."""
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    out = {}
    for k in PROBE_COLUMNS:
        if k in TEXT_COLUMNS:
            out[k] = [r.get(k) or '' for r in rows]
        else:
            out[k] = np.array([float(r[k]) if r.get(k) not in (None, '') else np.nan for r in rows], dtype=float)
    return out


def read_status(run_dir):
    """run_status.json of a run folder as a dict, or {} when absent."""
    p = Path(run_dir) / 'run_status.json'
    return json.loads(p.read_text()) if p.exists() else {}


# Mesh ------------------------------------------------------------------------------------------

def read_hex_inp(path):
    """Read an .inp mesh keeping nodes, node sets and the C3D8 or C3D20 element blocks. Element
    blocks of other types (surface or line elements a mesher may add) and element sets are
    skipped. A file with both 8-node and 20-node bricks is refused (ValueError). Coordinates are
    returned as written (no scaling)."""
    keep, skip, bricks = [], False, set()
    for raw in Path(path).read_text().splitlines():
        line = raw.strip()
        if line.startswith('*') and not line.startswith('**'):
            parts = [p.strip() for p in line.split(',')]
            key = parts[0].lower()
            skip = False
            if key == '*element':
                opts = {p.split('=', 1)[0].strip().lower(): p.split('=', 1)[1].strip() for p in parts[1:] if '=' in p}
                # Variants of a brick (C3D8R, C3D8RH, C3D20R, ...) share its connectivity.
                brick = next((b for b in io.BRICK_NODES if opts.get('type', '').upper().startswith(b)), None)
                if brick is None:
                    skip = True
                else:
                    bricks.add(brick)
                    raw = f'*Element, type={brick}'
            elif key == '*elset':
                skip = True
        if not skip:
            keep.append(raw)
    if len(bricks) > 1:
        raise ValueError(f'{path} mixes 8-node (C3D8) and 20-node (C3D20) bricks')
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / 'mesh.inp'
        p.write_text('\n'.join(keep) + '\n')
        mesh = io.read_inp(p, *bricks)
    if len(mesh.conn) == 0:
        raise ValueError(f'no C3D8 or C3D20 elements in {path}')
    return mesh


def plane_offsets(coords, rtol=1e-6):
    """Distance of every node from the plane of each deck region (x = 0 for sym_x, y = 0 for
    sym_y, smallest z for fixed_end, largest z for loaded_end), and the tolerance for a node to
    lie on a plane: rtol times the larger of the bar length and the largest radius."""
    x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
    tol = rtol * max(float(z.max()) - float(z.min()), float(np.hypot(x, y).max()))
    return {'sym_x': np.abs(x), 'sym_y': np.abs(y), 'fixed_end': np.abs(z - z.min()),
            'loaded_end': np.abs(z - z.max())}, tol


def add_mid_nodes(mesh, rtol=1e-6):
    """20-node mesh on the geometry of an 8-node mesh: one new node at the midpoint of every
    unique element edge, labelled after the largest node label. A region of REGIONS gains the new
    nodes that lie on its plane and whose two corner nodes it holds. Any other node set gains the
    new nodes on the edges of every element face whose four corner nodes it holds: a set that joins
    two faces one element apart also gains the nodes between them, and a set that lies on a single
    line of nodes gains none."""
    if mesh.nodes_per_element != 8:
        raise ValueError(f'needs 8-node bricks; the mesh has {mesh.nodes_per_element} nodes per element')
    s = np.sort(mesh.conn, axis=1)
    bad = np.where(np.any(s[:, 1:] == s[:, :-1], axis=1))[0]
    if len(bad):
        raise ValueError(f'element {int(mesh.elem_ids[bad[0]])} has a repeated corner node')
    n = len(mesh.coords)
    pairs = np.sort(mesh.conn[:, np.array(EDGES)].reshape(-1, 2), axis=1)
    edges, inverse = np.unique(pairs, axis=0, return_inverse=True)
    elem_edges = inverse.reshape(-1, len(EDGES))
    coords = np.concatenate([mesh.coords, 0.5 * (mesh.coords[edges[:, 0]] + mesh.coords[edges[:, 1]])])
    offsets, tol = plane_offsets(coords, rtol)
    faces = mesh.conn[:, np.array(fem.FACES)].reshape(-1, 4)
    face_edges = elem_edges[:, np.array(FACE_EDGES)].reshape(-1, 4)
    nsets = {}
    for name, rows in mesh.nsets.items():
        inside = np.zeros(n, dtype=bool)
        inside[rows] = True
        if name in offsets:
            take = inside[edges].all(axis=1) & (offsets[name][n:] <= tol)
        else:
            take = np.zeros(len(edges), dtype=bool)
            take[face_edges[inside[faces].all(axis=1)]] = True
        nsets[name] = np.concatenate([rows, n + np.where(take)[0]])
    return io.Mesh(node_ids=np.concatenate([mesh.node_ids, mesh.node_ids.max() + 1 + np.arange(len(edges))]),
                   coords=coords, elem_ids=mesh.elem_ids, conn=np.concatenate([mesh.conn, n + elem_edges], axis=1),
                   nsets=nsets, elsets=mesh.elsets)


def outer_surface_nodes(mesh, planes=REGIONS):
    """Rows of the corner nodes on boundary faces that do not lie wholly in one of the node sets
    `planes` (symmetry planes and ends): the lateral surface of the bar. Mid-edge nodes are left
    out. Faces with repeated nodes are ignored."""
    f = mesh.corners[:, np.array(fem.FACES)].reshape(-1, 4)
    s = np.sort(f, axis=1)
    s = s[np.all(s[:, 1:] != s[:, :-1], axis=1)]
    keys, counts = np.unique(s, axis=0, return_counts=True)
    bnd = keys[counts == 1]
    keep = np.ones(len(bnd), dtype=bool)
    for name in planes:
        inside = np.zeros(len(mesh.coords), dtype=bool)
        inside[mesh.nsets[name]] = True
        keep &= ~inside[bnd].all(axis=1)
    return np.unique(bnd[keep])


def neck(mesh, u=None, planes=REGIONS, rtol=1e-6):
    """Notch throat of the bar about the z axis: the lateral surface node of smallest initial
    radius gives the throat plane z_t; the ring is the lateral surface nodes within rtol times
    the bar length of z_t. Only corner nodes are used: the mid-edge nodes of straight edges lie
    inside the circle through the corners. Returns z_t (m), the ring size, the initial and
    current diameters (2 x mean radius, m; current from nodal displacement u, or the initial one
    when u is None), and the relative spread of the initial ring radii."""
    nodes = outer_surface_nodes(mesh, planes)
    if len(nodes) == 0:
        raise ValueError('no lateral surface nodes found')
    x = mesh.coords[nodes]
    r0 = np.hypot(x[:, 0], x[:, 1])
    zt = float(x[np.argmin(r0), 2])
    length = float(np.ptp(mesh.coords[:, 2]))
    ring = nodes[np.abs(x[:, 2] - zt) <= rtol * length]
    r_init = np.hypot(mesh.coords[ring, 0], mesh.coords[ring, 1])
    cur = mesh.coords[ring] + (0.0 if u is None else np.asarray(u)[ring])
    r_cur = np.hypot(cur[:, 0], cur[:, 1])
    return dict(z_m=zt, ring_nodes=int(len(ring)), d0_m=float(2 * r_init.mean()), d_m=float(2 * r_cur.mean()),
                spread=float(np.ptp(r_init) / r_init.mean()))


def mesh_summary(mesh, regions=REGIONS, rtol=1e-6):
    """Node and element counts, nodes per element, node set sizes, and the plane checks of the
    regions over all nodes, mid-edge nodes included: largest |x|
    on sym_x, |y| on sym_y, |z - z_min| on fixed_end and |z - z_max| on loaded_end (mesh units),
    and the number of nodes within rtol times the mesh size of a region's plane that the set does
    not hold. Missing regions are listed. Also whether all coordinates are finite, the smallest x
    and y (the quarter bar lies in x >= 0, y >= 0), the bar length, largest radius and the notch
    throat."""
    c = mesh.coords
    zmin, zmax = float(c[:, 2].min()), float(c[:, 2].max())
    offsets, tol = plane_offsets(c, rtol)
    out = dict(nodes=int(len(c)), elements=int(len(mesh.conn)), nodes_per_element=mesh.nodes_per_element,
               nsets={k: int(len(v)) for k, v in sorted(mesh.nsets.items())},
               missing=[r for r in regions if r not in mesh.nsets or len(mesh.nsets[r]) == 0],
               plane_offset={}, plane_unlisted={}, finite=bool(np.all(np.isfinite(c))),
               min_x=float(c[:, 0].min()), min_y=float(c[:, 1].min()),
               length=zmax - zmin, max_radius=float(np.hypot(c[:, 0], c[:, 1]).max()), tol=tol)
    for r in regions:
        if r in mesh.nsets and len(mesh.nsets[r]) and r in offsets:
            out['plane_offset'][r] = float(offsets[r][mesh.nsets[r]].max())
            on_plane = np.where(offsets[r] <= tol)[0]
            out['plane_unlisted'][r] = int(len(np.setdiff1d(on_plane, mesh.nsets[r])))
    if not out['missing']:
        n = neck(mesh, planes=regions)
        out['throat'] = dict(z=n['z_m'], diameter=n['d0_m'], ring_nodes=n['ring_nodes'], spread=n['spread'])
    return out


# Deck ------------------------------------------------------------------------------------------

def prescribed(value, t):
    """Prescribed value at time t: a number, a linear 'ramp' (start to end over [t_start, t_end],
    held outside), or a 'tabular' table."""
    if isinstance(value, dict) and value.get('type') == 'ramp':
        t0, t1 = float(value.get('t_start', 0.0)), float(value['t_end'])
        a = 1.0 if t1 <= t0 else min(max((t - t0) / (t1 - t0), 0.0), 1.0)
        return float(value['start']) + a * (float(value['end']) - float(value['start']))
    return table_value(value, t)


_AXIS = {'x': 0, 'y': 1, 'z': 2}


def displacement_residual(deck, mesh, u, t):
    """Largest |u - prescribed| over the displacement Dirichlet conditions at time t (m)."""
    parts = [0.0]
    for bc in deck['boundary_conditions']['dirichlet']:
        if bc['field'] != 'displacement':
            continue
        rows = mesh.nsets[bc['region']]
        target = prescribed(bc['value'], t)
        for c in bc.get('components', ['x', 'y', 'z']):
            parts.append(float(np.abs(u[rows, _AXIS[c]] - target).max()))
    return float(np.max(parts))


def drive(deck):
    """The displacement condition on loaded_end."""
    for bc in deck['boundary_conditions']['dirichlet']:
        if bc['field'] == 'displacement' and bc['region'] == 'loaded_end':
            return bc
    raise ValueError('no displacement condition on loaded_end')


def branch(deck):
    """('gtn', update_flag) when the deck enables GTN damage with a GTN card, else ('j2', 'j2')."""
    dmg = (deck.get('physics') or {}).get('damage') or {}
    gtn = deck['materials'][0].get('GTN')
    if dmg.get('enabled') and dmg.get('model') == 'gtn' and gtn is not None:
        return 'gtn', gtn.get('update_flag', 'implicit')
    return 'j2', 'j2'


def check_case_values(deck, par):
    """Raise ValueError when the drive end value or, for GTN, fc differs from the case. Returns
    the accepted differences from the shipped deck: the element type, when it is not the same."""
    pairs = {'loaded_end ramp end': (drive(deck)['value'].get('end'), par['end_displacement_m'])}
    if branch(deck)[0] == 'gtn':
        pairs['GTN.fc'] = (deck['materials'][0]['GTN'].get('fc'), par['void_coalescence'])
    check_deck_values(pairs)
    used, shipped = element_type(deck), element_type(io.read_yaml(PACKAGE_ROOT / SRC_DECK))
    return [] if used == shipped else [f'mesh.element_type {used} differs from {shipped} in the shipped deck {SRC_DECK}']


def load(run_dir, mesh_file=None, fields=FIELDS):
    """Resolved deck, mesh in m, results (None when no step folder is readable), mesh path and
    warnings. A mesh that does not fit mesh.element_type is refused (ValueError). Field shapes are
    checked against the mesh; fields with NaN or infinite values and an output.directory other
    than <run>/results are warned about."""
    run_dir = Path(run_dir)
    deck = io.read_yaml(run_dir / 'resolved.yaml')
    path, warnings = mesh_path(run_dir, deck, mesh_file)
    out_dir = Path(str((deck.get('output') or {}).get('directory', '')))
    if (out_dir.parent.name, out_dir.name) != (run_dir.name, 'results'):
        warnings.append(f'output.directory {out_dir} in resolved.yaml is not {run_dir.name}/results; '
                        f'the solver wrote its fields elsewhere')
    mesh = read_hex_inp(path)
    mismatch = element_mismatch(element_type(deck), mesh)
    if mismatch:
        raise ValueError(f'mesh {path}: {mismatch}')
    mesh.coords = mesh.coords * float(deck['mesh'].get('scale_factor', 1.0))
    missing = [r for r in REGIONS if r not in mesh.nsets]
    if missing:
        raise ValueError(f'mesh {path} lacks node sets {missing}')
    try:
        res = io.read_results(run_dir, fields)
    except FileNotFoundError as e:
        res = None
        warnings.append(f'no field output read: {e}')
    if res is not None:
        if res.missing_steps:
            warnings.append(f'{len(res.missing_steps)} steps listed in manifest.json have no step folder')
        warnings += check_order(mesh, res)
        warnings += check_fields(mesh, res)
        for s in res.steps:
            for k in ('volfrc', 'triaxiality'):
                if k in s.fields:
                    a = s.fields[k]
                    want = (len(mesh.conn), 8)
                    if a.shape == want + (1,):
                        s.fields[k] = a.reshape(want)
                    elif a.shape != want:
                        raise ValueError(f'step {s.step}: field {k} has shape {a.shape}; needs {want}')
                    if not _finite(s.fields[k]):
                        warnings.append(f'field {k} holds NaN or infinite values in step {s.step}')
    return deck, mesh, res, path, warnings


def _finite(*arrays):
    """True when every value of every array is finite."""
    return all(np.all(np.isfinite(np.asarray(a, dtype=float))) for a in arrays)


# Curves ----------------------------------------------------------------------------------------

def force_curve(pr):
    """Extension (m) and full-bar axial force (N) at the probe rows."""
    return pr['u_end_m'].copy(), SYMMETRY_FACTOR * pr['reaction_loaded_z_N']


def curve_difference(ua, fa, ub, fb):
    """Largest |F_a - F_b| at matched extension over the common range, in percent of the peak
    |F_b| there. Both curves start from (0, 0); values between samples are linear. Returns
    (percent, extension of the largest difference, peak |F_b|, grid, F_a, F_b on the grid).
    Raises ValueError when an extension sequence is not strictly increasing."""
    curves = []
    for u, f in ((ua, fa), (ub, fb)):
        u, f = np.asarray(u, dtype=float), np.asarray(f, dtype=float)
        if len(u) == 0 or u[0] > 0:
            u, f = np.concatenate([[0.0], u]), np.concatenate([[0.0], f])
        if np.any(~(np.diff(u) > 0)):
            raise ValueError('extension is not strictly increasing')
        curves.append((u, f))
    (ua, fa), (ub, fb) = curves
    hi = min(ua[-1], ub[-1])
    grid = np.unique(np.concatenate([ua[ua <= hi], ub[ub <= hi]]))
    ga, gb = np.interp(grid, ua, fa), np.interp(grid, ub, fb)
    peak = float(np.max(np.abs(gb)))
    d = np.abs(ga - gb)
    k = int(np.argmax(d))
    pct = float(100 * d[k] / peak) if peak > 0 else float('nan')
    return pct, float(grid[k]), peak, grid, ga, gb


def _mean_and_mises(stress):
    """Mean stress and von Mises stress from Voigt stress (..., 6): normal components first,
    then the shear components in any order."""
    s = np.asarray(stress, dtype=float)
    sm = (s[..., 0] + s[..., 1] + s[..., 2]) / 3.0
    dev = (s[..., 0] - sm) ** 2 + (s[..., 1] - sm) ** 2 + (s[..., 2] - sm) ** 2
    seq = np.sqrt(1.5 * (dev + 2.0 * (s[..., 3] ** 2 + s[..., 4] ** 2 + s[..., 5] ** 2)))
    return sm, seq


def triaxiality(stress):
    """sigma_m / sigma_eq from Voigt Cauchy stress (..., 6), shear components in any order; the
    von Mises stress is floored at 1e-12 max(|sigma_m|, 1 Pa), as the solver output does."""
    sm, seq = _mean_and_mises(stress)
    return sm / np.maximum(seq, 1e-12 * np.maximum(np.abs(sm), 1.0))


# Pressure screen -------------------------------------------------------------------------------

def pressure_oscillation(stress, peeq, peeq_min=1e-4):
    """Pressure range over the Gauss points of an element divided by the element-mean von Mises
    stress, over the plastic elements (element-mean peeq above peeq_min, mean von Mises stress
    above zero). stress is (elements, points, 6), peeq (elements, points).

    Returns max, median and p95 of the ratio, n_plastic, n_elements and negative_triax_fraction
    (the fraction of plastic elements whose triaxiality averaged over the points is negative). The
    ratios are None, with a reason, when no element is plastic or an input holds NaN or infinite
    values."""
    s, e = np.asarray(stress, dtype=float), np.asarray(peeq, dtype=float)
    out = dict(max=None, median=None, p95=None, n_plastic=None, n_elements=int(s.shape[0]),
               negative_triax_fraction=None)
    bad = [name for name, a in (('stress', s), ('peeq', e)) if not _finite(a)]
    if bad:
        out['reason'] = f'{" and ".join(bad)} with NaN or infinite values'
        return out
    sm, q = _mean_and_mises(s)
    p_range = np.ptp(-sm, axis=1)
    q_mean = q.mean(axis=1)
    plastic = (e.mean(axis=1) > peeq_min) & (q_mean > 0)
    out['n_plastic'] = int(plastic.sum())
    if not plastic.any():
        out['reason'] = f'no element with mean peeq above {peeq_min:g} and a nonzero von Mises stress'
        return out
    ratio = p_range[plastic] / q_mean[plastic]
    out.update(max=float(ratio.max()), median=float(np.median(ratio)), p95=float(np.percentile(ratio, 95)),
               negative_triax_fraction=float(np.mean(triaxiality(s[plastic]).mean(axis=1) < 0)))
    return out


def _not_screened(why):
    return f'local fields not usable: the pressure oscillation screen could not be evaluated: {why}'


_SCREEN_CAUSE = {'hex8': 'volumetric locking of the fully integrated HEX8; DEV-013',
                 'hex20': 'HEX20 with eight points; screen of DEV-013'}


def screen_step(step, element='hex8'):
    """Apply the pressure screen to one output step. Returns the pressure_oscillation dict (None
    when the fields are missing or misshapen) and the reason the local fields are not usable, ''
    when the screen passes. The limit is the same for both element types; `element` only sets the
    wording of the reason, and an unknown name raises ValueError. One extra trailing axis of length
    1 on a field is dropped."""
    if element not in _SCREEN_CAUSE:
        raise ValueError(f'unknown element type {element!r}')
    absent =[k for k in ('stress', 'peeq') if step.fields.get(k) is None]
    if absent:
        return None, _not_screened(f'{" and ".join(absent)} not written')
    stress, peeq = step.fields['stress'], step.fields['peeq']
    if stress.ndim == 4 and stress.shape[-1] == 1:
        stress = stress[..., 0]
    if peeq.ndim == 3 and peeq.shape[-1] == 1:
        peeq = peeq[..., 0]
    if stress.ndim != 3 or stress.shape[1:] != (8, 6) or peeq.shape != stress.shape[:2]:
        return None, _not_screened(f'stress has shape {stress.shape} and peeq {peeq.shape}')
    osc = pressure_oscillation(stress, peeq)
    if osc['p95'] is None:
        return osc, _not_screened(osc['reason'])
    if not osc['p95'] <= PRESSURE_OSCILLATION_P95_MAX:
        return osc, (f'local fields not usable: in-element pressure oscillation p95 = {osc["p95"]:.4g} exceeds '
                     f'{PRESSURE_OSCILLATION_P95_MAX:g} ({_SCREEN_CAUSE[element]})')
    return osc, ''


def _screened(r, unusable):
    """Row r as it is when `unusable` is empty; otherwise a blocked row with that reason and the
    value (or the earlier blocking reason) of r."""
    if not unusable:
        return r
    if r['observed'] is None:
        tail = r['note'].removeprefix('blocked: ')
    else:
        tail = f'unscreened value {r["observed"]:.6g}'
    return blocked(r['quantity'], r['units'], r['reference'], r['error_metric'], r['threshold'],
                   f'{unusable}; {tail}', r['position'], r['time_s'], r['variant'], r['source'])


def _complete(pr, status, total):
    """(complete, reason) of a run: run_status.json says completed and the last probe reaches the
    total time."""
    if not len(pr['time_s']):
        return False, 'probes.csv has no rows'
    t_last = float(pr['time_s'][-1])
    if status.get('completed') is not True:
        why = status.get('error') or 'run_status.json missing or not completed'
        return False, f'run did not complete ({why}); last accepted load step at t = {t_last:.6g}'
    if not t_last >= total * (1 - 1e-9):
        return False, f'last accepted load step at t = {t_last:.6g}, before the total time {total:.6g}'
    return True, ''


# Single run ------------------------------------------------------------------------------------

def extract(run_dir, case_spec, mesh_file=None):
    run_dir = Path(run_dir)
    spec = load_case(case_spec)
    par, acc = spec['parameters'], spec['proposed_acceptance']
    deck, mesh, res, _, warnings = load(run_dir, mesh_file)
    warnings += check_case_values(deck, par)
    kind, route = branch(deck)
    element = element_type(deck)
    tcfg = deck['solver']['time']
    total, n_steps = float(tcfg['total']), tcfg.get('n_steps')
    variant = f'{kind}-{route}-n{n_steps}' if kind == 'gtn' else f'j2-n{n_steps}'
    if element != 'hex8':
        variant += f'-{element}'
    if n_steps not in par['increments']:
        warnings.append(f'n_steps {n_steps} is not one of the case increments {par["increments"]}')
    U = float(par['end_displacement_m'])
    status = read_status(run_dir)
    if not status:
        warnings.append('run_status.json missing')
    if (run_dir / 'probes.csv').exists():
        pr = read_probes(run_dir / 'probes.csv')
    else:
        pr = {k: ([] if k in TEXT_COLUMNS else np.array([])) for k in PROBE_COLUMNS}
        warnings.append('probes.csv missing')
    complete, why = _complete(pr, status, total)
    if not complete:
        warnings.append(why)
    lim_f = acc['pilot_max_void_fraction_below']
    rows = []

    def tail_rows():
        rows.append(blocked('kinetic_internal_ratio', '%', 0.0, 'ratio_pct', acc['kinetic_internal_pct_max'],
                            'quasi-static analysis has no kinetic energy; the ratio applies to the explicit '
                            'slow-loading runs, which are not part of this verification part', source=SRC_CASE))
        rows.append(blocked('solver_curve_difference', '%', 0.0, 'peak_normalized_pct',
                            acc['solver_curve_difference_pct_max'],
                            'needs two runs at matched displacement: tools/compare_v04.py RUN_A RUN_B',
                            source=SRC_CASE))
        reason = 'validation is outside the verification part; the case has no validation dataset'
        rows.append(blocked('heldout_force_error', '%', None, 'scalar_pct', acc['heldout_force_error_pct_max'],
                            reason, source=SRC_CASE))
        rows.append(blocked('heldout_diameter_error', '%', None, 'scalar_pct', acc['heldout_diameter_error_pct_max'],
                            reason, source=SRC_CASE))

    if not len(pr['time_s']):
        rows.append(blocked('end_displacement', 'm', U, 'abs', None, why, 'loaded_end',
                            source=SRC_CASE + ' end_displacement_m'))
        if kind == 'gtn':
            rows.append(blocked('max_void_fraction', '1', lim_f, 'max_value', lim_f, why, source=SRC_CASE))
        tail_rows()
        return result(CASE_ID, variant, rows, warnings)

    t = pr['time_s']
    t_last = float(t[-1])
    u, F = force_curve(pr)
    Rl, Rf = pr['reaction_loaded_z_N'], pr['reaction_fixed_z_N']
    inc = '' if complete else f'; {why}'

    def nan_in(*cols):
        """Reason naming the probe columns that hold empty or NaN cells, or ''."""
        bad_cols = [c for c in cols if not _finite(pr[c])]
        return f'probes.csv column {", ".join(bad_cols)} holds empty or NaN cells' if bad_cols else ''

    last_u = '' if _finite(u[-1]) else 'probes.csv u_end_m of the last load step is empty or NaN'
    if last_u:
        rows.append(blocked('end_displacement', 'm', U, 'abs', None, last_u, 'loaded_end', t_last,
                            source=SRC_CASE + ' end_displacement_m'))
    else:
        rows.append(metric('end_displacement', 'm', float(u[-1]), U, 'abs', abs(float(u[-1]) - U),
                           position='loaded_end', time_s=t_last,
                           note='mean u_z on loaded_end at the last accepted load step' + inc,
                           source=SRC_CASE + ' end_displacement_m'))
    drv = drive(deck)['value']
    miss = nan_in('time_s', 'u_end_m')
    if miss:
        rows.append(blocked('drive_residual', 'm', 0.0, 'abs', None, miss, 'loaded_end',
                            source='resolved.yaml dirichlet'))
    else:
        target = np.array([prescribed(drv, x) for x in t])
        r_drive = float(np.max(np.abs(pr['u_end_m'] - target)))
        rows.append(metric('drive_residual', 'm', r_drive, 0.0, 'abs', r_drive, position='loaded_end',
                           note='largest |mean u_z - ramp| over the accepted load steps',
                           source='resolved.yaml dirichlet'))
    miss = nan_in('u_fixed_m')
    if miss:
        rows.append(blocked('fixed_end_displacement', 'm', 0.0, 'abs', None, miss, 'fixed_end',
                            source='resolved.yaml dirichlet'))
    else:
        r_fixed = float(np.max(np.abs(pr['u_fixed_m'])))
        rows.append(metric('fixed_end_displacement', 'm', r_fixed, 0.0, 'abs', r_fixed, position='fixed_end',
                           note='largest |mean u_z| on fixed_end over the accepted load steps',
                           source='resolved.yaml dirichlet'))

    miss = nan_in('u_end_m', 'reaction_loaded_z_N')
    if miss:
        for q in ('peak_axial_force', 'final_axial_force'):
            rows.append(blocked(q, 'N', None, '', None, miss, 'full bar', source='probes.csv'))
    else:
        k_peak = int(np.argmax(F))
        rows.append(metric('peak_axial_force', 'N', float(F[k_peak]), None, '', None, position='full bar',
                           time_s=float(t[k_peak]),
                           note=f'4 x reaction on loaded_end; at extension {u[k_peak]:.6g} m' + inc,
                           source='probes.csv'))
        rows.append(metric('final_axial_force', 'N', float(F[-1]), None, '', None, position='full bar',
                           time_s=t_last, note=f'4 x reaction on loaded_end at extension {u[-1]:.6g} m' + inc,
                           source='probes.csv'))
    miss = nan_in('reaction_loaded_z_N')
    scale = float(np.max(np.abs(Rl))) if not miss else float('nan')
    if miss or not scale > 0:
        miss = miss or 'reaction on loaded_end is zero'
        for q in ('force_balance', 'free_residual'):
            rows.append(blocked(q, '%', 0.0, 'peak_normalized_pct', None, miss, source='probes.csv'))
    else:
        miss = nan_in('reaction_fixed_z_N')
        if miss:
            rows.append(blocked('force_balance', '%', 0.0, 'peak_normalized_pct', None, miss, source='probes.csv'))
        else:
            bal = 100 * np.abs(Rl + Rf) / scale
            kb = int(np.argmax(bal))
            rows.append(metric('force_balance', '%', float(bal[kb]), 0.0, 'peak_normalized_pct', float(bal[kb]),
                               time_s=float(t[kb]),
                               note=f'largest |R_loaded + R_fixed| over the load steps, in percent of the peak '
                                    f'|R_loaded| {scale:.6g} N (quarter model); no limit in the case',
                               source='probes.csv'))
        miss = nan_in('free_residual_max_N')
        if miss:
            rows.append(blocked('free_residual', '%', 0.0, 'peak_normalized_pct', None, miss, source='probes.csv'))
        else:
            fr = float(np.max(100 * pr['free_residual_max_N'] / scale))
            rows.append(metric('free_residual', '%', fr, 0.0, 'peak_normalized_pct', fr,
                               note='largest |r| over the free degrees of freedom at the converged states, in '
                                    'percent of the peak |R_loaded|; no limit in the case', source='probes.csv'))

    st = pr['newton_status']
    bad = [i for i, s in enumerate(st) if s not in CONVERGED]
    hist = {s: st.count(s) for s in sorted(set(st))}
    rows.append(metric('unconverged_load_steps', '1', float(len(bad)), 0.0, 'count', float(len(bad)),
                       note=f'Newton status counts {hist}; kept steps only (a failed step is cut back or stops '
                            f'the run)', source='probes.csv'))
    n_rows = len(t)
    rows.append(metric('accepted_load_steps', '1', float(n_rows), float(n_steps or 0), 'count',
                       float(n_rows - (n_steps or 0)),
                       note='accepted load steps against solver.time.n_steps; more rows mean cut-back substeps',
                       source='resolved.yaml solver.time'))
    if n_steps and n_rows > n_steps:
        warnings.append(f'{n_rows - n_steps} extra load steps: the cut-back policy subdivided some steps')

    if not _finite(pr['external_work_J'][-1]):
        rows.append(blocked('external_work', 'J', None, '', None,
                            'probes.csv external_work_J of the last load step is empty or NaN', 'full bar', t_last,
                            source='probes.csv'))
    else:
        work = SYMMETRY_FACTOR * float(pr['external_work_J'][-1])
        rows.append(metric('external_work', 'J', work, None, '', None, position='full bar', time_s=t_last,
                           note='4 x trapezoidal integral of the loaded_end reaction over the extension; equals '
                                'the internal (stored plus dissipated) energy at equilibrium' + inc,
                           source='probes.csv'))
    tail_rows()

    # The pressure screen of the final step decides how the void fraction and triaxiality rows are
    # reported. An incomplete run has no final step; its void fraction and void growth are reported
    # but not judged.
    last = res.at_time(total) if res is not None and complete else None
    lim_p = PRESSURE_OSCILLATION_P95_MAX
    osc, unusable, why_f = None, '', ''
    if last is None:
        if not complete:
            why_f = f'{"no field output" if res is None else "fields at the total time are not used"}: {why}'
        elif res is None:
            why_f = 'no field output'
        else:
            why_f = f'no step written at the total time {total:g}; last written step at t = {res.steps[-1].time:g}'
        if complete:
            unusable = _not_screened(why_f)
    else:
        osc, unusable = screen_step(last, element)
    if osc is None or osc['p95'] is None:
        rows.append(blocked('pressure_oscillation_p95', '1', lim_p, 'max_value', lim_p, unusable or why_f,
                            time_s=total, source=SRC_SCREEN))
    else:
        basis = '' if element == 'hex8' else ('; the limit was proposed for the fully integrated HEX8; a 20-node '
                                              'element can carry a linear pressure variation, so the value is an '
                                              'upper indication')
        rows.append(metric('pressure_oscillation_p95', '1', osc['p95'], lim_p, 'max_value', osc['p95'], lim_p,
                           time_s=last.time,
                           note=f'95th percentile over the plastic elements of the in-element pressure range over '
                                f'the element-mean von Mises stress; max {osc["max"]:.4g}, median '
                                f'{osc["median"]:.4g}; {osc["n_plastic"]} plastic of {osc["n_elements"]} elements; '
                                f'negative mean triaxiality in a fraction {osc["negative_triax_fraction"]:.4g} of '
                                f'the plastic elements; proposed limit, not in the case' + basis, source=SRC_SCREEN))
    unjudged = '' if complete else f'; not judged: {why}; pressure oscillation not screened'

    miss = nan_in('max_void_fraction')
    if kind == 'gtn' and miss:
        rows.append(_screened(blocked('max_void_fraction', '1', lim_f, 'max_value', lim_f, miss, source=SRC_CASE),
                              unusable))
        rows.append(_screened(blocked('void_growth_above_seed', '1', 0.0, 'abs', None, miss,
                                      source='resolved.yaml GTN.initial_void_fraction'), unusable))
    elif kind == 'gtn':
        f0 = float(deck['materials'][0]['GTN'].get('initial_void_fraction', 0.0))
        fmax = float(np.max(pr['max_void_fraction']))
        kf = int(np.argmax(pr['max_void_fraction']))
        r = metric('max_void_fraction', '1', fmax, lim_f, 'max_value', fmax if complete else None, lim_f,
                   time_s=float(t[kf]),
                   note=f'largest void fraction over all Gauss points and load steps; seed {f0:g}; the limit '
                        f'is strict (below {lim_f:g})' + unjudged,
                   source=SRC_CASE + ' pilot_max_void_fraction_below')
        if complete:
            r['within_limit'] = bool(fmax < lim_f)
        rows.append(_screened(r, unusable))
        r = metric('void_growth_above_seed', '1', fmax - f0, 0.0, 'abs', fmax - f0 if complete else None,
                   time_s=float(t[kf]),
                   note='largest void fraction minus the initial void fraction; no limit in the case' + unjudged,
                   source='resolved.yaml GTN.initial_void_fraction')
        rows.append(_screened(r, unusable))
    else:
        rows.append(blocked('max_void_fraction', '1', lim_f, 'max_value', lim_f, 'J2 branch has no void fraction',
                            source=SRC_CASE))

    if last is None:
        rows.append(blocked('neck_diameter', 'm', None, 'reduction_pct', None, why_f, 'notch throat', total))
        rows.append(blocked('throat_triaxiality', '1', None, '', None, unusable or why_f, time_s=total))
    else:
        ud = last.fields.get('displacement')
        if ud is None or not _finite(ud):
            why_u = 'field displacement not written' if ud is None else 'field displacement holds NaN or infinite values'
            rows.append(blocked('neck_diameter', 'm', None, 'reduction_pct', None, why_u, 'notch throat', last.time))
            rows.append(blocked('dirichlet_residual_displacement', 'm', 0.0, 'abs', None, why_u, time_s=last.time,
                                source='resolved.yaml dirichlet'))
        else:
            nk = neck(mesh, ud)
            red = 100 * (nk['d0_m'] - nk['d_m']) / nk['d0_m']
            which = '' if element == 'hex8' else ' (corner nodes only, mid-edge nodes not used)'
            rows.append(metric('neck_diameter', 'm', nk['d_m'], nk['d0_m'], 'reduction_pct', red,
                               position=f'notch throat z={nk["z_m"]:.6g} m', time_s=last.time,
                               note=f'2 x mean radius of {nk["ring_nodes"]} lateral surface nodes in the throat plane{which}; '
                                    f'reference is the initial diameter; error is the reduction in percent; '
                                    f'no limit in the case', source='results displacement'))
            if nk['spread'] > 1e-3:
                warnings.append(f'throat ring radii spread {nk["spread"]:.3g} of the mean; the throat plane may '
                                f'not be a node layer')
            bc = displacement_residual(deck, mesh, ud, last.time)
            rows.append(metric('dirichlet_residual_displacement', 'm', bc, 0.0, 'abs', bc, time_s=last.time,
                               note='largest |u - prescribed| over all displacement conditions at the final step',
                               source='resolved.yaml dirichlet'))
        key = 'volfrc' if kind == 'gtn' and 'volfrc' in last.fields else 'peeq'
        field = last.fields.get(key)
        tri = last.fields.get('triaxiality')
        if tri is None and 'stress' in last.fields:
            tri = triaxiality(last.fields['stress'])
        if field is None or tri is None:
            r = blocked('throat_triaxiality', '1', None, '', None,
                        f'fields {key} and stress or triaxiality not both written', time_s=last.time)
            rows.append(_screened(r, unusable))
        elif not _finite(field, tri):
            r = blocked('throat_triaxiality', '1', None, '', None,
                        f'field {key} or the triaxiality holds NaN or infinite values', time_s=last.time)
            rows.append(_screened(r, unusable))
        else:
            e, g = np.unravel_index(int(np.argmax(field)), field.shape)
            c = mesh.coords[mesh.corners[e]].mean(axis=0)
            label = '' if element == 'hex8' else '; the point number is the output index, its location is not verified'
            r = metric('throat_triaxiality', '1', float(tri[e, g]), None, '', None,
                       position=f'element {int(mesh.elem_ids[e])} point {int(g)}, centroid r='
                                f'{np.hypot(c[0], c[1]):.4g} m z={c[2]:.4g} m',
                       time_s=last.time,
                       note=f'stress triaxiality at the Gauss point of the largest {key} '
                            f'({float(field[e, g]):.6g}); no limit in the case' + label, source='results')
            rows.append(_screened(r, unusable))
            if key == 'volfrc':
                fl = float(field.max())
                pf = float(pr['max_void_fraction'][-1])
                if not abs(fl - pf) <= 1e-9 * max(abs(pf), 1e-12):
                    warnings.append(f'largest volfrc of the final step {fl:.9g} differs from the probe {pf:.9g}')

    def num(v, cast=float):
        return None if not np.isfinite(v) else cast(v)

    series = [dict(step=num(pr['step'][i], int), time_s=float(t[i]), extension_m=float(u[i]),
                   force_full_N=float(F[i]), reaction_fixed_full_N=float(SYMMETRY_FACTOR * Rf[i]),
                   max_void_fraction=num(pr['max_void_fraction'][i]), max_peeq=num(pr['max_peeq'][i]),
                   newton_status=st[i], newton_iterations=num(pr['newton_iterations'][i], int),
                   external_work_full_J=num(SYMMETRY_FACTOR * pr['external_work_J'][i]))
              for i in range(n_rows)]
    return result(CASE_ID, variant, rows, warnings, series={'force': series})


# Two runs --------------------------------------------------------------------------------------

def deck_differences(a, b):
    """Dotted top-level keys (and solver.<key>) whose values differ between two resolved decks,
    apart from the study parameters mesh.file, solver.time, output and name."""
    out = []
    for k in sorted(set(a) | set(b)):
        if k in ('output', 'name'):
            continue
        va, vb = a.get(k), b.get(k)
        if isinstance(va, dict) and isinstance(vb, dict) and k in ('mesh', 'solver'):
            for j in sorted(set(va) | set(vb)):
                if (k, j) in (('mesh', 'file'), ('solver', 'time')):
                    continue
                if va.get(j) != vb.get(j):
                    out.append(f'{k}.{j}')
        elif va != vb:
            out.append(k)
    return out


def screen_run(run_dir, total, element='hex8'):
    """Reason the local fields of a run folder are not usable at the total time, '' when the
    pressure screen passes, and the list of field files the screen used. Unreadable field output
    counts as a screen that was not evaluated. `element` is the element type of the run."""
    try:
        last = io.read_results(run_dir, ('stress', 'peeq')).at_time(total)
    except (OSError, ValueError, KeyError) as e:
        return _not_screened(f'no field output read: {e}'), []
    if last is None:
        return _not_screened(f'no step written at the total time {total:g}'), []
    return screen_step(last, element)[1], list(last.files.values())


def compare(run_a, run_b, case_spec):
    """Compare the force-extension curves of two runs (run_b is the reference, normally the finer
    one) at matched extension; also the peak force and the largest void fraction. The curve
    difference is blocked unless both runs completed, every accepted step has a converged Newton
    status, extension and reaction are present at every step and the last extension is the end
    displacement. The void fraction difference is blocked unless both runs pass the pressure
    screen; the field files the screen used are listed under files['screen']. The same folder given
    twice is refused (ValueError)."""
    spec = load_case(case_spec)
    acc = spec['proposed_acceptance']
    run_a, run_b = Path(run_a), Path(run_b)
    if run_a.resolve() == run_b.resolve():
        raise ValueError(f'{run_a} is given twice; a run is not a reference for itself')
    da, db = io.read_yaml(run_a / 'resolved.yaml'), io.read_yaml(run_b / 'resolved.yaml')
    warnings = [f'{run.name}: {w}' for run, d in ((run_a, da), (run_b, db))
                for w in check_case_values(d, spec['parameters'])]
    diff = deck_differences(da, db)
    if diff:
        warnings.append(f'decks differ beyond the study parameters in: {", ".join(diff)}')
    pa, pb = read_probes(run_a / 'probes.csv'), read_probes(run_b / 'probes.csv')
    ok_a, why_a = _complete(pa, read_status(run_a), float(da['solver']['time']['total']))
    ok_b, why_b = _complete(pb, read_status(run_b), float(db['solver']['time']['total']))
    lim = acc['solver_curve_difference_pct_max']
    U = float(spec['parameters']['end_displacement_m'])
    variant = f'{run_a.name} vs {run_b.name}'
    rows = []
    problems = []
    for name, ok, w, p in ((run_a.name, ok_a, why_a, pa), (run_b.name, ok_b, why_b, pb)):
        if not ok:
            problems.append(f'{name}: {w}')
            continue
        bad = sum(s not in CONVERGED for s in p['newton_status'])
        if bad:
            problems.append(f'{name}: {bad} accepted load steps without a converged Newton status')
        if not _finite(p['u_end_m'], p['reaction_loaded_z_N']):
            problems.append(f'{name}: probes.csv u_end_m or reaction_loaded_z_N holds empty or NaN cells')
        elif not abs(p['u_end_m'][-1] - U) <= 1e-6 * U:
            problems.append(f'{name}: last extension {p["u_end_m"][-1]:.9g} m is not the end displacement {U:g} m')
    ua, fa = force_curve(pa)
    ub, fb = force_curve(pb)
    if not problems:
        pct, u_at, peak, grid, ga, gb = curve_difference(ua, fa, ub, fb)
        if not peak > 0:
            problems.append(f'{run_b.name}: peak force is zero')
    if problems:
        rows.append(blocked('solver_curve_difference', '%', 0.0, 'peak_normalized_pct', lim, '; '.join(problems),
                            source=SRC_CASE + ' solver_curve_difference_pct_max'))
        return result(CASE_ID, variant, rows, warnings)
    rows.append(metric('solver_curve_difference', '%', pct, 0.0, 'peak_normalized_pct', pct, lim,
                       position='full bar',
                       note=f'largest |F_a - F_b| at matched extension over [0, {grid[-1]:.6g}] m, at {u_at:.6g} m, '
                            f'in percent of the peak |F_b| {peak:.6g} N; linear between load steps; '
                            f'a = {run_a.name}, b = {run_b.name} (reference)',
                       source=SRC_CASE + ' solver_curve_difference_pct_max'))
    pk_a, pk_b = float(np.max(np.abs(fa))), float(np.max(np.abs(fb)))
    d_pk = 100 * abs(pk_a - pk_b) / pk_b
    rows.append(metric('peak_force_difference', '%', d_pk, 0.0, 'scalar_pct', d_pk, position='full bar',
                       note=f'peak |force| a {pk_a:.6g} N, b {pk_b:.6g} N; no limit in the case', source='probes.csv'))
    va, vb = pa['max_void_fraction'], pb['max_void_fraction']
    screen_files = []
    if np.any(np.isfinite(va)) or np.any(np.isfinite(vb)):
        if _finite(va, vb):
            fa_max, fb_max = float(np.max(va)), float(np.max(vb))
            d_f = float(abs(fa_max - fb_max))
            r = metric('max_void_fraction_difference', '1', d_f, 0.0, 'abs', d_f,
                       note=f'largest void fraction a {fa_max:.6g}, b {fb_max:.6g}; no limit in the case',
                       source='probes.csv')
            unusable = []
            for run, d, f in ((run_a, da, fa_max), (run_b, db, fb_max)):
                reason, used = screen_run(run, float(d['solver']['time']['total']), element_type(d))
                screen_files += used
                if reason:
                    unusable.append(f'{run.name}: {reason}; its unscreened largest void fraction {f:.6g}')
            rows.append(_screened(r, '; '.join(unusable)))
        else:
            rows.append(blocked('max_void_fraction_difference', '1', 0.0, 'abs', None,
                                'probes.csv max_void_fraction holds empty or NaN cells in a run', source='probes.csv'))
    series = [dict(extension_m=float(x), force_a_N=float(p), force_b_N=float(q),
                   difference_pct=float(100 * abs(p - q) / peak)) for x, p, q in zip(grid, ga, gb)]
    return result(CASE_ID, variant, rows, warnings, series={'compare': series}, files={'screen': screen_files})
