"""Side-by-side diagnostics of several V04 run folders written by tools/run_v04.py, for comparing
GTN stress update routes (rate_tangent against implicit) on the same mesh. Prints one table with a
column per run and, with --out, writes it as CSV (one row per quantity) or as JSON (all values,
by run; chosen by the .json suffix). Nothing is judged; no file in the run folders is written.

Quantities, per run (Gauss point fields of the last written step unless stated):
  max_f              largest void fraction (volfrc) over all Gauss points, its element label,
                     point index, reference coordinates (mm) and distance to the notch root plane
                     (mm). The notch root plane is the throat plane of vvlib/v04.neck().
  f_<point>@<u>      void fraction at three Gauss points chosen once on the first run (the
                     reference): max_f (largest final f), axis (nearest to the bar axis in the
                     notch root plane), root (nearest to the notch root circle). It is given at a
                     common grid of extensions, linear in extension between the written steps of
                     each run; extension 0 carries the initial void fraction of the deck. All runs
                     must have the same mesh (node coordinates, element labels, connectivity).
  pressure spread    per plastic element (some Gauss point with peeq > 1e-4 and a positive mean von
                     Mises stress) the range of the Gauss point pressure -sigma_m divided by the
                     element mean of the von Mises stress; median, 95th percentile and maximum
                     over the plastic elements, and their count. vvlib/v04.pressure_oscillation()
                     (the DEV-013 screen) uses the same ratio but calls an element plastic when its
                     mean peeq exceeds 1e-4; its p95, median, max and count are listed as screen_*.
  negative triax     share of the plastic elements (same set) whose mean Gauss point
                     triaxiality, from the stress, is below zero; screen_negative_triax is the
                     value over the screen's set.
  peeq contrast      largest (max - min) peeq over the Gauss points of one element, its element,
                     centroid and distance to the notch root plane, and that range over the element
                     mean peeq; also the largest such relative range over the plastic elements.
  reactions          R_loaded and R_fixed (z, quarter model, probes.csv) at the last accepted
                     step; |R_loaded + R_fixed| in N and relative to |R_loaded|.
  Newton             accepted load steps (probes.csv rows) against solver.time.n_steps, Newton
                     iterations over the accepted steps (total, mean, max; probes.csv), attempts
                     and rejected attempts from solver_iterations.csv.
  linear solves      from solver_iterations.csv: inner Krylov solves, those stopped at the
                     iteration cap (linear_exit_flag 1), the relative residual they stopped at
                     (linear_norm / linear_initial_norm, median and max), the iterations used
                     (mean, max); the Newton residual ||R|| at acceptance of each accepted attempt
                     (nk_norm of its last row; max, median) and the largest free residual of
                     probes.csv (max, median).
  build              NumerixWeave and engine commits when run_status.json, variant.json,
                     run_info.json or manifest.json record them; GTN update_flag, increments,
                     Krylov cap and Newton tolerances from resolved.yaml.

solver_iterations.csv holds one row per Newton iteration of every attempt, rejected ones and
cut-back substeps included; its step column is the load step of probes.csv. An attempt starts
where newton_iter returns to 1; it is accepted when its nk_exit_flag is converged or
converged_at_floor.

Runs on different meshes of the same bar (--cross-mesh, diagnose_cross()):
  The runs are refused above when their meshes differ. With --cross-mesh the three points above
  are physical points in the reference configuration (mm), picked once on the first run; every
  run is probed at its Gauss point nearest to each (distance in mm, element label, point index
  and the point's own coordinates are listed) and by the mean void fraction over its Gauss points
  within --probe-radius-mm (default 0.25 mm) of the point, with their count. Both are given at the
  common grid of extensions above; its last point is the matched final extension, the smallest of
  the runs' final extensions. Per run also: mesh file name and sha256, node and element counts,
  the element size at the notch (mean edge length of the bricks whose corner z range comes within
  0.5 mm of the run's own notch root plane; each brick's 12 straight corner-to-corner edges, mean
  per brick, then over the bricks), the load R_loaded_z (quarter model) at the grid of extensions
  (linear in u_end between the probes.csv rows, 0 at extension 0), and max_f, the pressure spread
  and the negative triaxiality share both at the last written step (final.*) and at the matched
  final extension (matched.*: volfrc, stress and peeq of every Gauss point linear in extension
  between the two written steps around it; their solver step numbers and the weight of the later
  one are listed).
  Distances to the notch root plane are to each run's own plane.

Examples:
  python tools/diag_v04.py runs/V04/cuda-A runs/V04/cuda-B --out runs/V04/diag_A_B.csv
  python tools/diag_v04.py runs/V04/coarse runs/V04/fine --cross-mesh --probe-radius-mm 0.25 \\
      --out runs/V04/diag_mesh.csv
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vvlib import conventions, fem, io, v04  # noqa: E402
from vvlib.common import element_type  # noqa: E402

PEEQ_MIN = 1e-4
POINTS = ('max_f', 'axis', 'root')
PROBE_RADIUS_MM = 0.25
NOTCH_BAND_M = 0.5e-3
CAP_FLAG = '1'
NOT_RUN = 'not_run'
BUILD_KEYS = {'numerixweave_commit': ('numerixweave_commit', 'solver_commit', 'nw_commit'),
              'engine_commit': ('engine_commit', 'taichi_commit', 'nw_engine_commit')}


# Fields --------------------------------------------------------------------------------------

def gauss_xyz(mesh, element):
    """Reference coordinates (E, 8, 3) of the Gauss points in solver output order, in the units
    of mesh.coords."""
    xi = conventions.gauss_xi(conventions.resolve(), element)
    N = fem.shape(xi, mesh.nodes_per_element)
    return np.einsum('qa,eai->eqi', N, mesh.coords[mesh.conn])


def same_mesh(a, b, rtol=1e-9):
    """Reason two meshes differ (node count, element labels, connectivity, coordinates), or ''."""
    if a.coords.shape != b.coords.shape:
        return f'{len(a.coords)} against {len(b.coords)} nodes'
    if a.conn.shape != b.conn.shape or not np.array_equal(a.elem_ids, b.elem_ids):
        return f'{len(a.conn)} against {len(b.conn)} elements or other element labels'
    if not np.array_equal(a.conn, b.conn):
        return 'connectivity differs'
    scale = float(np.ptp(a.coords, axis=0).max())
    if not np.abs(a.coords - b.coords).max() <= rtol * scale:
        return 'node coordinates differ'
    return ''


def pressure_spread(stress, peeq, peeq_min=PEEQ_MIN):
    """Range of the Gauss point pressure over the element mean von Mises stress, over the plastic
    elements: some Gauss point with peeq above peeq_min and a positive mean von Mises stress.
    stress (E, Q, 6), peeq (E, Q). Returns median, p95, max, the row of the largest, n_plastic,
    n_elements and negative_triax (share of plastic elements whose mean point triaxiality is
    negative); None values when no element is plastic."""
    s, e = np.asarray(stress, dtype=float), np.asarray(peeq, dtype=float)
    sm, q = v04._mean_and_mises(s)
    q_mean = q.mean(axis=1)
    plastic = (e > peeq_min).any(axis=1) & (q_mean > 0)
    out = dict(median=None, p95=None, max=None, max_row=None, n_plastic=int(plastic.sum()),
               n_elements=int(s.shape[0]), negative_triax=None)
    if not plastic.any():
        return out
    rows = np.where(plastic)[0]
    ratio = np.ptp(-sm[rows], axis=1) / q_mean[rows]
    k = int(np.argmax(ratio))
    out.update(median=float(np.median(ratio)), p95=float(np.percentile(ratio, 95)), max=float(ratio[k]),
               max_row=int(rows[k]),
               negative_triax=float(np.mean(v04.triaxiality(s[rows]).mean(axis=1) < 0)))
    return out


def peeq_contrast(peeq, peeq_min=PEEQ_MIN):
    """Largest in-element peeq range (max - min over the points) with its row and the element
    mean, the range over the mean of that element (None when the mean is 0), and the largest
    range over the mean among the elements with some point above peeq_min, with its row."""
    e = np.asarray(peeq, dtype=float)
    rng, mean = np.ptp(e, axis=1), e.mean(axis=1)
    k = int(np.argmax(rng))
    out = dict(max=float(rng[k]), row=k, mean=float(mean[k]),
               relative=float(rng[k] / mean[k]) if mean[k] > 0 else None, max_relative=None, max_relative_row=None)
    plastic = np.where((e > peeq_min).any(axis=1) & (mean > 0))[0]
    if len(plastic):
        rel = rng[plastic] / mean[plastic]
        j = int(np.argmax(rel))
        out.update(max_relative=float(rel[j]), max_relative_row=int(plastic[j]))
    return out


def pick_points(xyz, volfrc, z_root, r_root):
    """(row, point) of the Gauss points max_f (largest volfrc), axis (nearest to (0, 0, z_root))
    and root (nearest to the circle of radius r_root in the plane z_root). First in output order
    on ties."""
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    r = np.hypot(x, y)
    shape = xyz.shape[:2]
    out = {'max_f': np.unravel_index(int(np.argmax(volfrc)), shape),
           'axis': np.unravel_index(int(np.argmin(r ** 2 + (z - z_root) ** 2)), shape),
           'root': np.unravel_index(int(np.argmin((r - r_root) ** 2 + (z - z_root) ** 2)), shape)}
    return {k: (int(v[0]), int(v[1])) for k, v in out.items()}


def history_at(ext, values, grid, start=None):
    """Values at the extensions `grid`, linear between the samples (ext, values); `start` is the
    value at extension 0, put in front when the first sample lies above 0. NaN outside the
    sampled range."""
    ext, values = np.asarray(ext, dtype=float), np.asarray(values, dtype=float)
    if start is not None and (len(ext) == 0 or ext[0] > 0):
        ext, values = np.concatenate([[0.0], ext]), np.concatenate([[start], values])
    if len(ext) == 0:
        return np.full(len(grid), np.nan)
    if np.any(np.diff(ext) <= 0):
        raise ValueError('extension of the written steps is not strictly increasing')
    return np.interp(grid, ext, values, left=np.nan, right=np.nan)


# Solver records --------------------------------------------------------------------------------

def read_iterations(path):
    """solver_iterations.csv as a list of row dicts (strings), [] when absent."""
    p = Path(path)
    if not p.exists():
        return []
    with open(p, newline='') as f:
        return list(csv.DictReader(f))


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float('nan')


def attempts(rows):
    """Group Newton rows into attempts: a new attempt starts at newton_iter 1 or a new step.
    Returns a list of dicts with step, status (nk_exit_flag of the last row), accepted and rows."""
    def it_of(r):
        v = _num(r.get('newton_iter'))
        return int(v) if np.isfinite(v) else 0

    out = []
    for r in rows:
        it, step = it_of(r), r.get('step')
        if not out or it <= 1 or step != out[-1]['step'] or it <= it_of(out[-1]['rows'][-1]):
            out.append(dict(step=step, rows=[]))
        out[-1]['rows'].append(r)
    for a in out:
        a['status'] = (a['rows'][-1].get('nk_exit_flag') or '').strip()
        a['accepted'] = a['status'] in v04.CONVERGED
    return out


def _stats(values):
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if not len(v):
        return dict(n=0, mean=None, median=None, max=None)
    return dict(n=int(len(v)), mean=float(v.mean()), median=float(np.median(v)), max=float(v.max()))


def solver_summary(pr, rows, n_steps, krylov_maxiter):
    """Newton and Krylov counts of a run from its probes (dict of columns) and Newton rows."""
    iters = pr['newton_iterations'] if len(pr['time_s']) else np.array([])
    st = pr['newton_status']
    out = dict(accepted_steps=int(len(pr['time_s'])), n_steps=n_steps,
               extra_substeps=int(len(pr['time_s']) - n_steps) if n_steps else None,
               newton_status={s: st.count(s) for s in sorted(set(st))},
               newton_total=float(np.nansum(iters)) if len(iters) else None,
               newton_mean=_stats(iters)['mean'], newton_max=_stats(iters)['max'],
               free_residual_N=_stats(pr['free_residual_max_N']) if len(pr['time_s']) else _stats([]),
               iteration_rows=len(rows))
    if not rows:
        out['iterations_file'] = 'absent'
        return out
    att = attempts(rows)
    acc = [a for a in att if a['accepted']]
    solves = [r for r in rows if (r.get('linear_exit_flag') or '').strip() != NOT_RUN]
    capped = [r for r in solves if (r.get('linear_exit_flag') or '').strip() == CAP_FLAG]
    rel = [_num(r.get('linear_norm')) / _num(r.get('linear_initial_norm')) for r in capped
           if _num(r.get('linear_initial_norm')) > 0]
    final = [_num(a['rows'][-1].get('nk_norm')) for a in acc]
    first = [_num(a['rows'][0].get('nk_initial_norm')) for a in acc]
    final_rel = [f / s for f, s in zip(final, first) if s > 0]
    li = [_num(r.get('linear_iters')) for r in solves]
    out.update(iterations_file='present', attempts=len(att), accepted_attempts=len(acc),
               rejected_attempts=len(att) - len(acc),
               rejected_status={s: sum(1 for a in att if not a['accepted'] and a['status'] == s)
                                for s in sorted({a['status'] for a in att if not a['accepted']})},
               krylov_solves=len(solves), krylov_capped=len(capped),
               krylov_capped_in_accepted=sum(1 for a in acc for r in a['rows']
                                             if (r.get('linear_exit_flag') or '').strip() == CAP_FLAG),
               krylov_maxiter=krylov_maxiter,
               capped_relative_residual=_stats(rel), linear_iters=_stats(li),
               linear_iters_total=float(np.nansum(li)) if li else 0.0,
               newton_residual_at_acceptance_N=_stats(final),
               newton_residual_at_acceptance_relative=_stats(final_rel))
    if len(acc) != out['accepted_steps']:
        out['mismatch'] = (f'{len(acc)} converged attempts in solver_iterations.csv against '
                           f'{out["accepted_steps"]} probes.csv rows')
    return out


def build_info(run_dir, deck):
    """Commits recorded in the run folder and the GTN and solver settings of the deck."""
    run_dir = Path(run_dir)
    found = {k: None for k in BUILD_KEYS}
    where = {}
    for name in ('run_status.json', 'variant.json', 'run_info.json', 'manifest.json'):
        p = run_dir / name
        if not p.exists():
            continue
        try:
            doc = json.loads(p.read_text())
        except ValueError:
            continue
        docs = [doc] + [v for v in doc.values() if isinstance(v, dict)]
        for k, aliases in BUILD_KEYS.items():
            for d in docs:
                for a in aliases:
                    if found[k] is None and d.get(a):
                        found[k], where[k] = str(d[a]), name
    kind, route = v04.branch(deck)
    mech = deck['solver'].get('mechanical') or {}
    return dict(found, recorded_in=where, material=kind, update_flag=route,
                corrector=(deck['materials'][0].get('GTN') or {}).get('corrector'),
                n_steps=deck['solver']['time'].get('n_steps'), element=element_type(deck),
                linear_solver=mech.get('linear_solver'), krylov_maxiter=mech.get('nk_krylov_maxiter'),
                rtol=mech.get('rtol'), atol=mech.get('atol'), eta=mech.get('nk_eta_constant'))


# Runs ------------------------------------------------------------------------------------------

def _final_stress(run_dir, step, shape):
    """Stress (E, 8, 6) of written step `step`; None when not written."""
    d = io.results_dir(run_dir)
    p = d / f'step_{step:08d}' / 'stress.npy'
    if p.exists():
        a = np.load(p).astype(np.float64)
    else:
        s = next((s for s in io.read_results(run_dir, ('stress',)).steps if s.step == step), None)
        a = None if s is None else s.fields.get('stress')
    if a is None:
        return None
    if a.shape == shape + (1,):
        a = a.reshape(shape)
    if a.shape != shape:
        raise ValueError(f'{run_dir}: stress of step {step} has shape {a.shape}; needs {shape}')
    return a


def read_run(run_dir, mesh_file=None):
    """Deck, mesh (m), written steps (displacement, peeq, volfrc), probes, Newton rows, status and
    warnings of one run folder."""
    run_dir = Path(run_dir)
    deck, mesh, res, path, warnings = v04.load(run_dir, mesh_file, fields=('displacement', 'peeq', 'volfrc'))
    if res is None:
        raise ValueError(f'{run_dir}: no field output')
    if (run_dir / 'probes.csv').exists():
        pr = v04.read_probes(run_dir / 'probes.csv')
    else:
        pr = {k: ([] if k in v04.TEXT_COLUMNS else np.array([])) for k in v04.PROBE_COLUMNS}
        warnings.append('probes.csv missing')
    return dict(dir=run_dir, deck=deck, mesh=mesh, mesh_path=Path(path), res=res, probes=pr, warnings=warnings,
                rows=read_iterations(run_dir / 'solver_iterations.csv'), status=v04.read_status(run_dir))


def _extensions(run):
    """Extension (m) of every written step: mean u_z of loaded_end, or the probes at its time."""
    loaded = run['mesh'].nsets['loaded_end']
    pr = run['probes']
    out = []
    for s in run['res'].steps:
        u = s.fields.get('displacement')
        if u is not None:
            out.append(float(u[loaded, 2].mean()))
        elif len(pr['time_s']):
            out.append(float(np.interp(s.time, pr['time_s'], pr['u_end_m'])))
        else:
            out.append(float('nan'))
    return np.array(out)


def _where(xyz_m, z_root):
    """Coordinates in mm and distance to the notch root plane in mm."""
    return dict(x_mm=1e3 * float(xyz_m[0]), y_mm=1e3 * float(xyz_m[1]), z_mm=1e3 * float(xyz_m[2]),
                notch_plane_distance_mm=1e3 * abs(float(xyz_m[2]) - z_root))


def diagnose(run_dirs, n_points=10, mesh_file=None):
    """Diagnostics of the runs (the first is the reference for the history points). Raises
    ValueError when the meshes differ or a run has no field output."""
    if len(run_dirs) < 1:
        raise ValueError('give at least one run folder')
    runs = [read_run(r, mesh_file) for r in run_dirs]
    ref = runs[0]
    for r in runs[1:]:
        why = same_mesh(ref['mesh'], r['mesh'])
        if why:
            raise ValueError(f'{r["dir"]} has another mesh than {ref["dir"]}: {why} '
                             f'(compare runs on different meshes with --cross-mesh)')
    mesh = ref['mesh']
    element = element_type(ref['deck'])
    xyz = gauss_xyz(mesh, element)
    nk = v04.neck(mesh)
    z_root, r_root = nk['z_m'], 0.5 * nk['d0_m']
    centroids = mesh.coords[mesh.corners].mean(axis=1)

    ref_last = ref['res'].steps[-1]
    points = None
    if 'volfrc' in ref_last.fields:
        points = pick_points(xyz, ref_last.fields['volfrc'], z_root, r_root)
    else:
        ref['warnings'].append('no volfrc in the last written step; no history points')

    exts = [_extensions(r) for r in runs]
    u_hi = min(float(e[-1]) for e in exts)
    # Clipped so that rounding cannot put the last point beyond the shortest run.
    grid = (np.minimum(u_hi * np.arange(1, n_points + 1) / n_points, u_hi) if np.isfinite(u_hi) and u_hi > 0
            else np.array([]))

    out = dict(notch_root=dict(z_mm=1e3 * z_root, radius_mm=1e3 * r_root), element=element,
               grid_extension_m=[float(g) for g in grid], points={}, runs=[])
    if points is not None:
        for name, (e, g) in points.items():
            out['points'][name] = dict(element=int(mesh.elem_ids[e]), point=g, **_where(xyz[e, g], z_root))

    for run, ext in zip(runs, exts):
        deck, pr, res = run['deck'], run['probes'], run['res']
        last = res.steps[-1]
        d = dict(run=run['dir'].name, path=str(run['dir']), warnings=run['warnings'],
                 completed=run['status'].get('completed'), last_written_step=last.step, last_written_time=last.time,
                 written_steps=len(res.steps), build=build_info(run['dir'], deck))
        if len(pr['time_s']) and not abs(last.time - float(pr['time_s'][-1])) <= 1e-9 * max(abs(last.time), 1.0):
            d['warnings'].append(f'last written step at t = {last.time:g}, last accepted step at '
                                 f't = {float(pr["time_s"][-1]):g}; field quantities are from the written step')
        if len(res.steps) < 3:
            d['warnings'].append(f'{len(res.steps)} written steps; the histories are linear between them '
                                 f'(run with --frequency 1 for every step)')
        vf = last.fields.get('volfrc')
        if vf is not None:
            e, g = np.unravel_index(int(np.argmax(vf)), vf.shape)
            d['max_f'] = dict(value=float(vf[e, g]), element=int(mesh.elem_ids[e]), point=int(g),
                              **_where(xyz[e, g], z_root))
        f0 = float((deck['materials'][0].get('GTN') or {}).get('initial_void_fraction', 0.0))
        if points is not None and len(grid):
            have = [s for s in res.steps if 'volfrc' in s.fields]
            ix = [i for i, s in enumerate(res.steps) if 'volfrc' in s.fields]
            d['history'] = {}
            for name, (e, g) in points.items():
                vals = [s.fields['volfrc'][e, g] for s in have]
                d['history'][name] = [float(v) for v in history_at(ext[ix], vals, grid, start=f0)] if have else None
        peeq = last.fields.get('peeq')
        stress = _final_stress(run['dir'], last.step, (len(mesh.conn), 8, 6))
        if stress is not None and peeq is not None:
            sp = pressure_spread(stress, peeq)
            if sp['max_row'] is not None:
                k = sp['max_row']
                sp['max_element'] = int(mesh.elem_ids[k])
                sp['max_where'] = _where(centroids[k], z_root)
            d['pressure'] = sp
            d['screen'] = v04.pressure_oscillation(stress, peeq)
        else:
            d['warnings'].append('stress or peeq not written in the last written step')
        if peeq is not None:
            pc = peeq_contrast(peeq)
            pc['element'] = int(mesh.elem_ids[pc['row']])
            pc['where'] = _where(centroids[pc['row']], z_root)
            if pc['max_relative_row'] is not None:
                pc['max_relative_element'] = int(mesh.elem_ids[pc['max_relative_row']])
            d['peeq_contrast'] = pc
        if len(pr['time_s']):
            rl, rf = float(pr['reaction_loaded_z_N'][-1]), float(pr['reaction_fixed_z_N'][-1])
            d['reactions'] = dict(time_s=float(pr['time_s'][-1]), loaded_N=rl, fixed_N=rf, sum_N=abs(rl + rf),
                                  relative=abs(rl + rf) / abs(rl) if rl else None)
        d['solver'] = solver_summary(pr, run['rows'], d['build']['n_steps'], d['build']['krylov_maxiter'])
        if 'mismatch' in d['solver']:
            d['warnings'].append(d['solver']['mismatch'])
        out['runs'].append(d)
    return out


# Runs on different meshes ----------------------------------------------------------------------

def file_sha256(path):
    """Hex sha256 of a file."""
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def notch_element_size(mesh, z_root, band=NOTCH_BAND_M):
    """Mean edge length (mesh units) of the bricks near the plane z = z_root, and their count. An
    element is near when the z range of its corner nodes comes within `band` of the plane. Its edge
    length is the mean straight corner-to-corner length of its 12 edges in the reference
    configuration; the result is the plain mean of that over the near elements (None when there
    are none)."""
    c = mesh.coords[mesh.corners]
    if c.shape[1] != 8:
        raise ValueError(f'needs bricks; the mesh has {c.shape[1]} corner nodes per element')
    z = c[..., 2]
    near = (z.min(axis=1) <= z_root + band) & (z.max(axis=1) >= z_root - band)
    e = np.array(fem.EDGES)
    length = np.linalg.norm(c[:, e[:, 0]] - c[:, e[:, 1]], axis=-1).mean(axis=1)
    return (float(length[near].mean()) if near.any() else None), int(near.sum())


def probe(xyz, point, radius):
    """Gauss point of xyz (E, Q, 3) nearest to `point` (first in output order on ties), its
    distance, and the mask (E, Q) of the Gauss points within `radius` of `point` (same units)."""
    d = np.linalg.norm(np.asarray(xyz, dtype=float) - np.asarray(point, dtype=float), axis=-1)
    k = np.unravel_index(int(np.argmin(d)), d.shape)
    return (int(k[0]), int(k[1])), float(d[k]), d <= radius


def bracket(ext, u, rtol=1e-9):
    """Written steps around extension u: (i, j, w) with u = (1 - w) ext[i] + w ext[j]; i == j
    when u is a written extension within rtol of the largest |ext|. None when u lies outside
    [ext[0], ext[-1]] by more than that tolerance."""
    ext = np.asarray(ext, dtype=float)
    if not len(ext) or not np.isfinite(u):
        return None
    if np.any(np.diff(ext) <= 0):
        raise ValueError('extension of the written steps is not strictly increasing')
    tol = rtol * max(float(np.abs(ext).max()), abs(u), 1e-30)
    near = np.where(np.abs(ext - u) <= tol)[0]
    if len(near):
        return int(near[0]), int(near[0]), 0.0
    if u < ext[0] or u > ext[-1]:
        return None
    j = int(np.searchsorted(ext, u))
    return j - 1, j, float((u - ext[j - 1]) / (ext[j] - ext[j - 1]))


def _step_field(run, step, name, shape):
    if name == 'stress':
        return _final_stress(run['dir'], step.step, shape + (6,))
    return step.fields.get(name)


def fields_at(run, ext, u, names):
    """Gauss point fields `names` at extension u, each linear in extension between the two
    written steps around u that hold the fields other than stress (one step when u is a written
    extension). Returns (fields by name, the steps used, the weight of the later step), or None
    when u lies outside those steps or stress is asked for and one of them lacks it."""
    shape = (len(run['mesh'].conn), 8)
    have = [i for i, s in enumerate(run['res'].steps) if all(n == 'stress' or n in s.fields for n in names)]
    b = bracket(np.asarray(ext)[have], u) if have else None
    if b is None:
        return None
    i, j, w = b
    si, sj = run['res'].steps[have[i]], run['res'].steps[have[j]]
    out = {}
    for n in names:
        a = _step_field(run, si, n, shape)
        if a is not None and i != j:
            b_ = _step_field(run, sj, n, shape)
            a = None if b_ is None else (1 - w) * a + w * b_
        if a is None:
            return None
        out[n] = a
    return out, sorted({si.step, sj.step}), w


def field_state(mesh, xyz, z_root, volfrc, stress, peeq):
    """Largest void fraction with its Gauss point, and the pressure spread (pressure_spread) with
    the element of its largest value, from one set of Gauss point fields (any may be None)."""
    centroids = mesh.coords[mesh.corners].mean(axis=1)
    out = {}
    if volfrc is not None:
        e, g = np.unravel_index(int(np.argmax(volfrc)), volfrc.shape)
        out['max_f'] = dict(value=float(volfrc[e, g]), element=int(mesh.elem_ids[e]), point=int(g),
                            **_where(xyz[e, g], z_root))
    if stress is not None and peeq is not None:
        sp = pressure_spread(stress, peeq)
        if sp['max_row'] is not None:
            sp['max_element'] = int(mesh.elem_ids[sp['max_row']])
            sp['max_where'] = _where(centroids[sp['max_row']], z_root)
        out['pressure'] = sp
    return out


CROSS_NOTE = ('cross-mesh comparison: f at physical points of the reference run (the first), taken at the nearest '
              'Gauss point of each run and as the mean over its Gauss points within the probe radius; all runs '
              'compared at the same extensions')


def diagnose_cross(run_dirs, n_points=10, mesh_file=None, probe_radius_mm=PROBE_RADIUS_MM):
    """Diagnostics of runs of the same bar on different meshes (the first is the reference).

    The probe points are physical points in the reference configuration, picked once on the
    reference run as in diagnose(): max_f, axis, root. In every run the void fraction is given at
    the Gauss point nearest to each (its distance, element, point and coordinates are listed)
    and as the mean over its Gauss points within probe_radius_mm of it (None when there are none),
    at the common grid of extensions of diagnose(): n_points equal steps up to the smallest final
    extension of the runs (the matched final extension). The load R_loaded_z (quarter model,
    probes.csv) is given at the same extensions, linear in u_end between the accepted steps and
    0 at extension 0. The largest void fraction, pressure spread and negative triaxiality share
    are given at the last written step (final) and at the matched final extension (matched; the
    Gauss point fields volfrc, stress and peeq linear in extension between the written steps
    around it). Each run's own notch root plane is used for its distances to the plane and its
    element size at the notch (notch_element_size, within NOTCH_BAND_M of the plane)."""
    if len(run_dirs) < 1:
        raise ValueError('give at least one run folder')
    if not probe_radius_mm > 0:
        raise ValueError('the probe radius must be positive')
    runs = [read_run(r, mesh_file) for r in run_dirs]
    for run in runs:
        run['element'] = element_type(run['deck'])
        run['xyz'] = gauss_xyz(run['mesh'], run['element'])
        run['neck'] = v04.neck(run['mesh'])
    ref = runs[0]
    z_ref, r_ref = ref['neck']['z_m'], 0.5 * ref['neck']['d0_m']

    points = {}
    ref_last = ref['res'].steps[-1]
    if 'volfrc' in ref_last.fields:
        for name, (e, g) in pick_points(ref['xyz'], ref_last.fields['volfrc'], z_ref, r_ref).items():
            points[name] = dict(element=int(ref['mesh'].elem_ids[e]), point=g, **_where(ref['xyz'][e, g], z_ref))
    else:
        ref['warnings'].append('no volfrc in the last written step; no probe points')

    exts = [_extensions(r) for r in runs]
    u_hi = min(float(e[-1]) for e in exts)
    grid = (np.minimum(u_hi * np.arange(1, n_points + 1) / n_points, u_hi) if np.isfinite(u_hi) and u_hi > 0
            else np.array([]))

    out = dict(mode='cross_mesh', note=CROSS_NOTE, notch_root=dict(z_mm=1e3 * z_ref, radius_mm=1e3 * r_ref),
               probe_radius_mm=float(probe_radius_mm), notch_band_mm=1e3 * NOTCH_BAND_M,
               grid_extension_m=[float(g) for g in grid], matched_extension_m=u_hi if len(grid) else None,
               points=points, runs=[])
    for run, ext in zip(runs, exts):
        deck, pr, res, mesh, xyz = run['deck'], run['probes'], run['res'], run['mesh'], run['xyz']
        z_root = run['neck']['z_m']
        last = res.steps[-1]
        size, n_near = notch_element_size(mesh, z_root)
        d = dict(run=run['dir'].name, path=str(run['dir']), warnings=run['warnings'],
                 completed=run['status'].get('completed'), last_written_step=last.step, last_written_time=last.time,
                 written_steps=len(res.steps), final_extension_m=float(ext[-1]), build=build_info(run['dir'], deck),
                 mesh=dict(file=run['mesh_path'].name, path=str(run['mesh_path']),
                           sha256=file_sha256(run['mesh_path']), nodes=int(len(mesh.coords)),
                           elements=int(len(mesh.conn)), element=run['element'], notch_z_mm=1e3 * z_root,
                           notch_radius_mm=0.5e3 * run['neck']['d0_m'],
                           notch_element_size_mm=None if size is None else 1e3 * size, notch_elements=n_near))
        if abs(z_root - z_ref) > NOTCH_BAND_M:
            d['warnings'].append(f'notch root plane at z = {1e3 * z_root:.6g} mm, {1e3 * z_ref:.6g} mm in the '
                                 f'reference run; the probe points are those of the reference')
        if len(pr['time_s']) and not abs(last.time - float(pr['time_s'][-1])) <= 1e-9 * max(abs(last.time), 1.0):
            d['warnings'].append(f'last written step at t = {last.time:g}, last accepted step at '
                                 f't = {float(pr["time_s"][-1]):g}; field quantities are from the written step')
        if len(res.steps) < 3:
            d['warnings'].append(f'{len(res.steps)} written steps; the histories are linear between them '
                                 f'(run with --frequency 1 for every step)')

        f0 = float((deck['materials'][0].get('GTN') or {}).get('initial_void_fraction', 0.0))
        have = [s for s in res.steps if 'volfrc' in s.fields]
        ix = [i for i, s in enumerate(res.steps) if 'volfrc' in s.fields]
        d['probes'], d['history'] = {}, {}
        for name, p in points.items():
            (e, g), dist, within = probe(1e3 * xyz, (p['x_mm'], p['y_mm'], p['z_mm']), probe_radius_mm)
            d['probes'][name] = dict(element=int(mesh.elem_ids[e]), point=g, distance_mm=dist,
                                     n_within=int(within.sum()), **_where(xyz[e, g], z_root))
            if not within.any():
                d['warnings'].append(f'no Gauss point within {probe_radius_mm:g} mm of point {name}')
            if not (have and len(grid)):
                continue
            near = [s.fields['volfrc'][e, g] for s in have]
            d['history'][name] = dict(nearest=[float(v) for v in history_at(ext[ix], near, grid, start=f0)],
                                      radius_mean=None)
            if within.any():
                mean = [float(s.fields['volfrc'][within].mean()) for s in have]
                d['history'][name]['radius_mean'] = [float(v) for v in history_at(ext[ix], mean, grid, start=f0)]
        if len(pr['time_s']) and len(grid):
            # The grid comes from the field extensions; snap rounding past the last probes row onto it.
            ue = np.asarray(pr['u_end_m'], dtype=float)
            gl = np.where(np.abs(grid - ue[-1]) <= 1e-9 * abs(ue[-1]), ue[-1], grid)
            d['load_N'] = [float(v) for v in history_at(ue, pr['reaction_loaded_z_N'], gl, start=0.0)]

        shape = (len(mesh.conn), 8, 6)
        d['final'] = field_state(mesh, xyz, z_root, last.fields.get('volfrc'),
                                 _final_stress(run['dir'], last.step, shape), last.fields.get('peeq'))
        if 'pressure' not in d['final']:
            d['warnings'].append('stress or peeq not written in the last written step')
        if len(grid):
            m = fields_at(run, ext, u_hi, ('volfrc', 'stress', 'peeq'))
            if m is None:
                m = fields_at(run, ext, u_hi, ('volfrc',))
                if m is not None:
                    d['warnings'].append('stress or peeq not written around the matched final extension')
            if m is None:
                d['warnings'].append(f'no written step holds volfrc around the matched final extension {u_hi:g} m')
            else:
                f, steps, w = m
                d['matched'] = dict(extension_m=u_hi, steps=steps, weight=w,
                                    **field_state(mesh, xyz, z_root, f.get('volfrc'), f.get('stress'), f.get('peeq')))
        if len(pr['time_s']):
            rl, rf = float(pr['reaction_loaded_z_N'][-1]), float(pr['reaction_fixed_z_N'][-1])
            d['reactions'] = dict(time_s=float(pr['time_s'][-1]), loaded_N=rl, fixed_N=rf, sum_N=abs(rl + rf),
                                  relative=abs(rl + rf) / abs(rl) if rl else None)
        d['solver'] = solver_summary(pr, run['rows'], d['build']['n_steps'], d['build']['krylov_maxiter'])
        if 'mismatch' in d['solver']:
            d['warnings'].append(d['solver']['mismatch'])
        out['runs'].append(d)
    return out


# Table -----------------------------------------------------------------------------------------

def _g(d, *keys):
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def table(out):
    """Rows (label, value per run) of the side-by-side table."""
    R = out['runs']
    rows = []

    def add(label, *keys, f=None):
        vals = [_g(r, *keys) for r in R]
        rows.append((label, [f(v) if (f and v is not None) else v for v in vals]))

    add('run', 'run')
    add('update_flag', 'build', 'update_flag')
    add('corrector', 'build', 'corrector')
    add('n_steps', 'build', 'n_steps')
    add('krylov_maxiter', 'build', 'krylov_maxiter')
    add('newton_rtol', 'build', 'rtol')
    add('newton_atol', 'build', 'atol')
    add('numerixweave_commit', 'build', 'numerixweave_commit')
    add('engine_commit', 'build', 'engine_commit')
    add('completed', 'completed')
    add('last_written_time', 'last_written_time')
    add('written_steps', 'written_steps')
    for k in ('value', 'element', 'point', 'x_mm', 'y_mm', 'z_mm', 'notch_plane_distance_mm'):
        add(f'max_f.{k}', 'max_f', k)
    for name in POINTS:
        p = out['points'].get(name)
        if p is None:
            continue
        tag = f'{name} (el {p["element"]} pt {p["point"]}, r {math.hypot(p["x_mm"], p["y_mm"]):.4g} mm, ' \
              f'dz {p["notch_plane_distance_mm"]:.4g} mm)'
        for i, u in enumerate(out['grid_extension_m']):
            rows.append((f'f.{tag} @ {u:.4g} m', [(_g(r, 'history', name) or [None] * (i + 1))[i] for r in R]))
    for k in ('median', 'p95', 'max', 'n_plastic', 'n_elements', 'max_element'):
        add(f'pressure_spread.{k}', 'pressure', k)
    add('pressure_spread.max_notch_plane_distance_mm', 'pressure', 'max_where', 'notch_plane_distance_mm')
    add('negative_triax_share', 'pressure', 'negative_triax')
    for k in ('p95', 'median', 'max', 'n_plastic', 'negative_triax_fraction'):
        add(f'screen.{k}', 'screen', k)
    for k in ('max', 'element', 'mean', 'relative', 'max_relative', 'max_relative_element'):
        add(f'peeq_contrast.{k}', 'peeq_contrast', k)
    add('peeq_contrast.notch_plane_distance_mm', 'peeq_contrast', 'where', 'notch_plane_distance_mm')
    for k in ('loaded_N', 'fixed_N', 'sum_N', 'relative'):
        add(f'reaction.{k}', 'reactions', k)
    for k in ('accepted_steps', 'extra_substeps', 'newton_total', 'newton_mean', 'newton_max', 'iterations_file',
              'attempts', 'rejected_attempts', 'krylov_solves', 'krylov_capped', 'krylov_capped_in_accepted',
              'linear_iters_total'):
        add(f'solver.{k}', 'solver', k)
    add('solver.newton_status', 'solver', 'newton_status', f=lambda v: json.dumps(v, sort_keys=True))
    add('solver.rejected_status', 'solver', 'rejected_status', f=lambda v: json.dumps(v, sort_keys=True))
    for k in ('median', 'max'):
        add(f'solver.capped_relative_residual.{k}', 'solver', 'capped_relative_residual', k)
    for k in ('mean', 'max'):
        add(f'solver.linear_iters.{k}', 'solver', 'linear_iters', k)
    for label, key in (('newton_residual_at_acceptance_N', 'newton_residual_at_acceptance_N'),
                       ('newton_residual_at_acceptance_rel', 'newton_residual_at_acceptance_relative'),
                       ('free_residual_max_N', 'free_residual_N')):
        for k in ('max', 'median'):
            add(f'solver.{label}.{k}', 'solver', key, k)
    return rows


def _fmt(v):
    if v is None:
        return '-'
    if isinstance(v, bool):
        return 'yes' if v else 'no'
    if isinstance(v, float):
        return f'{v:.6g}'
    return str(v)


def _plain(o):
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


def table_cross(out):
    """Rows (label, value per run) of the side-by-side table of diagnose_cross()."""
    R = out['runs']
    rows = []

    def add(label, *keys, f=None):
        vals = [_g(r, *keys) for r in R]
        rows.append((label, [f(v) if (f and v is not None) else v for v in vals]))

    add('run', 'run')
    for k in ('file', 'sha256', 'nodes', 'elements', 'element', 'notch_element_size_mm', 'notch_elements',
              'notch_z_mm', 'notch_radius_mm'):
        add(f'mesh.{k}', 'mesh', k)
    add('update_flag', 'build', 'update_flag')
    add('corrector', 'build', 'corrector')
    add('n_steps', 'build', 'n_steps')
    add('numerixweave_commit', 'build', 'numerixweave_commit')
    add('engine_commit', 'build', 'engine_commit')
    add('completed', 'completed')
    add('last_written_time', 'last_written_time')
    add('written_steps', 'written_steps')
    add('final_extension_m', 'final_extension_m')
    for name in POINTS:
        p = out['points'].get(name)
        if p is None:
            continue
        tag = f'{name} ({p["x_mm"]:.4g}, {p["y_mm"]:.4g}, {p["z_mm"]:.4g}) mm'
        for k in ('distance_mm', 'element', 'point', 'x_mm', 'y_mm', 'z_mm', 'n_within'):
            add(f'probe.{tag}.{k}', 'probes', name, k)
        for kind in ('nearest', 'radius_mean'):
            for i, u in enumerate(out['grid_extension_m']):
                rows.append((f'f.{tag}.{kind} @ {u:.4g} m',
                             [(_g(r, 'history', name, kind) or [None] * (i + 1))[i] for r in R]))
    for i, u in enumerate(out['grid_extension_m']):
        rows.append((f'R_loaded_z_N @ {u:.4g} m', [(r.get('load_N') or [None] * (i + 1))[i] for r in R]))
    add('matched.extension_m', 'matched', 'extension_m')
    add('matched.steps', 'matched', 'steps', f=lambda v: ' '.join(str(s) for s in v))
    add('matched.weight', 'matched', 'weight')
    for state in ('final', 'matched'):
        for k in ('value', 'element', 'point', 'x_mm', 'y_mm', 'z_mm', 'notch_plane_distance_mm'):
            add(f'{state}.max_f.{k}', state, 'max_f', k)
        for k in ('median', 'p95', 'max', 'n_plastic', 'n_elements', 'max_element'):
            add(f'{state}.pressure_spread.{k}', state, 'pressure', k)
        add(f'{state}.pressure_spread.max_notch_plane_distance_mm', state, 'pressure', 'max_where',
            'notch_plane_distance_mm')
        add(f'{state}.negative_triax_share', state, 'pressure', 'negative_triax')
    for k in ('loaded_N', 'fixed_N', 'sum_N', 'relative'):
        add(f'reaction.{k}', 'reactions', k)
    for k in ('accepted_steps', 'newton_total', 'newton_max', 'attempts', 'rejected_attempts', 'krylov_solves',
              'krylov_capped'):
        add(f'solver.{k}', 'solver', k)
    return rows


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('runs', type=Path, nargs='+', help='run folders; the first is the reference')
    P.add_argument('--points', type=int, default=10, help='extensions of the void fraction histories')
    P.add_argument('--mesh', type=Path, default=None,
                   help='mesh file to read when the file named in resolved.yaml is not present')
    P.add_argument('--out', type=Path, default=None, help='write the table (.csv) or all values (.json)')
    P.add_argument('--cross-mesh', action='store_true',
                   help='runs on different meshes: probe physical points of the reference run (diagnose_cross)')
    P.add_argument('--probe-radius-mm', type=float, default=PROBE_RADIUS_MM,
                   help='with --cross-mesh, radius (mm) of the Gauss point mean around each probe point')
    a = P.parse_args(argv)
    if a.points < 1:
        P.error('--points must be positive')
    if not a.probe_radius_mm > 0:
        P.error('--probe-radius-mm must be positive')
    try:
        out = diagnose_cross(a.runs, a.points, a.mesh, a.probe_radius_mm) if a.cross_mesh else \
            diagnose(a.runs, a.points, a.mesh)
    except (FileNotFoundError, ValueError) as e:
        P.error(str(e))
    rows = table_cross(out) if a.cross_mesh else table(out)
    text = [(label, [_fmt(v) for v in vals]) for label, vals in rows]
    w0 = max(len(t[0]) for t in text)
    widths = [max(len(t[1][i]) for t in text) for i in range(len(out['runs']))]
    for label, vals in text:
        print(label.ljust(w0) + '  ' + '  '.join(v.ljust(w) for v, w in zip(vals, widths)))
    print(f'notch root plane z = {out["notch_root"]["z_mm"]:.6g} mm, radius {out["notch_root"]["radius_mm"]:.6g} mm')
    if a.cross_mesh:
        print(f'{out["note"]}; probe radius {out["probe_radius_mm"]:g} mm, matched final extension '
              f'{_fmt(out["matched_extension_m"])} m')
    for r in out['runs']:
        for w in r['warnings']:
            print(f'warning: {r["run"]}: {w}')
    if a.out is not None:
        if a.out.suffix.lower() == '.json':
            a.out.write_text(json.dumps(_plain(out), indent=2) + '\n')
        else:
            with open(a.out, 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['quantity'] + [r['run'] for r in out['runs']])
                for label, vals in rows:
                    w.writerow([label] + ['' if v is None else (repr(v) if isinstance(v, float) else v) for v in vals])
        print('written', a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
