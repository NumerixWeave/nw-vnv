"""Run N05, the laminated strip of NAFEMS R0031 test 1 in three-point bending, for one study variant.

The variant is the number of elements between the support A and the load line C, over the half
width and through each ply (optionally in proportion to the ply thickness), and the element (hex8
fully integrated, hex20 with the solver's 2x2x2 rule).

The driver
- builds the mesh (tools/mesh_n05.py) and the consistent nodal forces of the line load at C; nodes
  with equal force vectors share one load entry;
- writes inputs/N05.yaml with the mesh, the loads and the output folder as
  runs/N05/<backend>-<utc stamp>/resolved.yaml;
- builds the solver, checks that its node coordinates and connectivity are the mesh rows, fills the
  per-(element, Gauss point) stiffness field with the ply stiffness rotated to the mesh axes
  (vvlib.n05.gauss_fields), reads it back and solves the single load step.
With --direct the same discrete problem is solved with SciPy instead of TiFEM (a reference for the
solver, not a TiFEM result); the results are written in the solver's npz layout.

Files in the run folder: mesh/N05_<variant>.inp, resolved.yaml, results/ (npz, float64),
n05.json (variant, geometry and material data with the assumed values, load total, versions),
field_fill.npz (the filled stiffness C_voigt (E, Q, 6, 6) in Pa, Pattern-1, in solver order, and the
ply of every element), run_status.json. Exit code 0 when the step converges, 2 when it fails, 1 for
other errors.

Score with: python tools/evaluate.py N05 <run folder>

Examples:
  python tools/run_n05.py --span 12 --width 2 --ply 1                       # coarse HEX8
  python tools/run_n05.py --span 120 --width 8 --ply 4 --element hex20 --backend cuda
"""
import argparse
import datetime
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_hex20  # noqa: E402
import mesh_n05  # noqa: E402
from vvlib import common, fem, io, n05  # noqa: E402
from vvlib.conventions import gauss_xi, resolve  # noqa: E402

CASE = 'N05'


def build_loads(mesh, F):
    """Load entries of the nodal forces F (N, 3): nodes with equal vectors share one entry and one
    node set load_group<k> (added to mesh.nsets). Nodes with zero force get no entry."""
    rows = np.flatnonzero(np.abs(F).max(axis=1) > 0.0)
    loads = []
    for k, (vector, members) in enumerate(build_hex20.group_forces(F, rows)):
        region = f'load_group{k}'
        mesh.nsets[region] = members
        loads.append(dict(type='traction', region=region, value=[float(v) for v in vector]))
    return loads


def configure(d, mesh_file, element, loads, out_dir, rtol=None, krylov_maxiter=None):
    """Apply the variant to the deck dict `d` in place and return it. hex20 drops mesh.integration
    (the solver then uses the 2x2x2 rule)."""
    d['mesh']['file'] = str(mesh_file)
    d['mesh']['element_type'] = element
    if element == 'hex20':
        d['mesh'].pop('integration', None)
    d['boundary_conditions']['loads'] = loads
    d['output'].update(directory=str(out_dir), format='npz', frequency=1)
    mech = d['solver']['mechanical']
    if rtol is not None:
        mech['rtol'] = float(rtol)
    if krylov_maxiter is not None:
        mech['nk_krylov_maxiter'] = int(krylov_maxiter)
    return d


def prepare(par, n_span, n_width, ply_elements, element, n_over=None, assumed=None):
    """Mesh, plies, Gauss point stiffness, nodal forces and load summary of one variant."""
    geo = dict(n05.GEOMETRY, **{k: v for k, v in (assumed or {}).items() if k in n05.GEOMETRY})
    mat = n05.material(par, assumed)
    q = float(par['line_load_N_m'])
    layout = mesh_n05.Layout(n_span, n_width, ply_elements, n_over, geo)
    mesh = mesh_n05.build(layout, element)
    plies = n05.element_plies(mesh, layout.z_interfaces)
    xi = gauss_xi(resolve(), element)
    C = n05.gauss_fields(mesh, plies, mat, len(xi), geo['ply_angle_deg'])
    F = mesh_n05.line_load_forces(mesh, layout, q)
    expected = np.array([0.0, 0.0, -q * geo['width_m'] / 4])
    total = F.sum(axis=0)
    if not np.linalg.norm(total - expected) <= 1e-12 * np.linalg.norm(expected):
        raise ValueError(f'load resultant {total.tolist()} N differs from -q b / 4 = {expected.tolist()} N')
    summary = dict(resultant_N=total.tolist(), loaded_nodes=int(np.count_nonzero(np.abs(F).max(axis=1))),
                   force_max_N=float(np.abs(F).max()))
    return dict(mesh=mesh, layout=layout, plies=plies, xi=xi, C=C, F=F, mat=mat, geo=geo, q=q, summary=summary)


def check_solver_mesh(manager, mesh):
    """Problem text when the solver's nodes or connectivity are not the mesh rows, else ''."""
    pos = np.asarray(manager.position.to_numpy(), dtype=float)
    if pos.shape != mesh.coords.shape:
        return f'solver holds {pos.shape[0]} nodes, the mesh {len(mesh.coords)}'
    worst = float(np.abs(pos - mesh.coords).max())
    if worst > 1e-12 * float(np.ptp(mesh.coords, axis=0).max()):
        return f'solver node coordinates differ from the mesh rows by up to {worst:.3g} m'
    icon = np.asarray(manager.ICON.to_numpy(), dtype=np.int64)
    if icon.shape != mesh.conn.shape or not np.array_equal(icon, mesh.conn):
        return 'solver connectivity (ICON) differs from the mesh element rows'
    return ''


def fill_field(manager, C):
    """Fill the solver's per-(element, Gauss point) stiffness with C (E, Q, 6, 6) and read it back.
    Returns the largest relative difference of the read-back field and the fill count."""
    from tifem.Sim_managers.elastic_field import elastic_field_law
    law = elastic_field_law(manager)
    if (law.n_elem, law.n_gp) != C.shape[:2]:
        raise RuntimeError(f'stiffness field shape ({law.n_elem}, {law.n_gp}) is not {C.shape[:2]}')
    law.set_C_voigt(C)
    back = law.get_C_voigt()
    return float(np.abs(back - C).max() / np.abs(C).max()), int(law.n_fills)


def variant_tag(n_span, n_width, ply_elements, element):
    plies = 'x'.join(str(v) for v in ply_elements) if len(set(ply_elements)) > 1 else str(ply_elements[0])
    return f'{n_span}x{n_width}_ply{plies}_{element}'


def write_run(root, run, n_span, n_width, ply_elements, element, backend='cpu', rtol=None, krylov_maxiter=None,
              n_over=None, validate=None, solver_kind='tifem', assumed=None):
    """Write the run folder `run` of one variant (mesh, resolved.yaml, n05.json, field_fill.npz) from
    the case and deck under `root`. `assumed` overrides entries of vvlib.n05.ASSUMED (a sensitivity
    variant). `validate(deck dict)` is called before anything is written (the solver's
    ConfigLoader.from_dict in a run). Returns the deck, the prepare() dict and the record."""
    import yaml
    root, run = Path(root), Path(run)
    par = yaml.safe_load((root / 'cases' / f'{CASE}.yaml').read_text())['parameters']
    unknown = set(assumed or {}) - set(n05.ASSUMED)
    if unknown:
        raise ValueError(f'unknown assumed values {sorted(unknown)}; known: {sorted(n05.ASSUMED)}')
    prep = prepare(par, n_span, n_width, ply_elements, element, n_over, assumed)
    mesh, lay = prep['mesh'], prep['layout']
    loads = build_loads(mesh, prep['F'])
    tag = variant_tag(n_span, n_width, ply_elements, element)
    mesh_file = run / 'mesh' / f'{CASE}_{tag}.inp'
    d = yaml.safe_load((root / 'inputs' / f'{CASE}.yaml').read_text())
    configure(d, mesh_file, element, loads, run / 'results', rtol, krylov_maxiter)
    total, want = common.nodal_loads(d, mesh).sum(axis=0), prep['F'].sum(axis=0)
    if not np.linalg.norm(total - want) <= 1e-12 * np.linalg.norm(want):
        raise ValueError(f'deck load resultant {total.tolist()} N differs from {want.tolist()} N')
    if validate is not None:
        validate(d)
    run.mkdir(parents=True, exist_ok=False)
    mesh_n05.write_inp(mesh_file, mesh, f'N05 quarter strip {tag}')
    (run / 'resolved.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    np.savez(run / n05.FILL_RECORD, C_voigt=prep['C'], ply=prep['plies'])
    mech = d['solver']['mechanical']
    solver = {k: mech.get(k) for k in ('linear_solver', 'preconditioner', 'rtol', 'atol', 'maxiter',
                                       'nk_eta_choice', 'nk_eta_constant', 'nk_krylov_maxiter')}
    info = dict(case=CASE, n_span=n_span, n_width=n_width, n_over=lay.n_over, ply_elements=list(ply_elements),
                element=element, backend=backend, solver_kind=solver_kind, line_load_N_m=prep['q'],
                nodes=int(len(mesh.coords)), elements=int(len(mesh.conn)), load_entries=len(loads),
                geometry=prep['geo'], material=prep['mat'],
                material_source='E1, E2, G12, G13, G23, nu12, nu23 transcribed from vendor pages (STRIP, STRIPA); '
                                'nu13 and E3 assumed (vvlib/n05.py ASSUMED)',
                geometry_source='span, ply thicknesses and order transcribed from vendor pages (STRIP, STRIPA); '
                                'overhang, width and x_D assumed (vvlib/n05.py ASSUMED)',
                assumed=dict(n05.ASSUMED, **(assumed or {})), loads=prep['summary'], solver=solver,
                mesh_file=str(mesh_file), versions=_versions())
    (run / n05.RUN_RECORD).write_text(json.dumps(info, indent=2) + '\n')
    return d, prep, info


def _versions():
    from importlib import metadata
    out = {'python': sys.version.split()[0]}
    for name in ('nw-tifem', 'nw-ticonstit', 'nw-tisolvers', 'nw-engine', 'taichi', 'numpy', 'scipy'):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    try:
        from taichi._lib import core
        out['taichi_commit'] = core.get_commit_hash()
    except Exception:  # no Taichi, or an engine without the call
        out['taichi_commit'] = None
    return out


def run_direct(run, d, prep):
    """Solve the discrete problem with SciPy and write it as step 0 at the deck's total time."""
    mesh = io.read_inp(d['mesh']['file'], io.brick_type(d['mesh']['file']))
    w = fem.solver_rule(mesh.nodes_per_element)[1]
    u, sig = n05.direct_solve(mesh, prep['C'], common.nodal_loads(d, mesh), d, prep['xi'], w)
    t = float(d['solver']['time']['total'])
    comps = resolve()['stress_components']
    io.write_npz_step(Path(run) / 'results', 0, t, t, {'displacement': u, 'stress': fem.tensor_to_voigt(sig, comps)})


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('--span', type=int, required=True, help='elements between A and C (even)')
    P.add_argument('--width', type=int, default=2, help='elements over the half width (default 2)')
    P.add_argument('--ply', type=int, required=True, help='element layers per ply (case: 1, 2, 4, 8)')
    P.add_argument('--scaled-plies', action='store_true',
                   help='layers in proportion to the ply thickness (the 0.4 mm ply gets 4 times --ply)')
    P.add_argument('--overhang', type=int, default=None, help='elements over the overhang (default: span spacing)')
    P.add_argument('--element', choices=['hex8', 'hex20'], default='hex8')
    P.add_argument('--rtol', type=float, default=None, help='Newton relative tolerance (default: deck)')
    P.add_argument('--krylov-maxiter', type=int, default=None, help='CG iterations per solve (default: deck)')
    P.add_argument('--backend', choices=['cpu', 'cuda'], default='cpu')
    P.add_argument('--assume', action='append', default=[], metavar='KEY=VALUE',
                   help='override an assumed value of vvlib/n05.py ASSUMED (overhang_m, width_m, x_D_m, nu13, '
                        'E3_Pa) for a sensitivity run; repeatable')
    P.add_argument('--direct', action='store_true', help='solve the same discrete problem with SciPy, not TiFEM')
    P.add_argument('--dry-run', action='store_true', help='write and validate the run folder, do not run')
    P.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    a = P.parse_args(argv)
    if a.span < 2 or a.span % 2 or a.width < 1 or a.ply < 1:
        P.error('--span must be even and at least 2; --width and --ply at least 1')
    try:
        assumed = {k: float(v) for k, v in (item.split('=', 1) for item in a.assume)}
    except ValueError:
        P.error('--assume takes KEY=VALUE with a number')
    plies = mesh_n05.ply_counts(a.ply, n05.GEOMETRY['ply_thickness_m'], a.scaled_plies)

    validate = None
    if not a.direct:
        from tifem.Sim_managers.config.loader import ConfigLoader
        validate = ConfigLoader.from_dict
    root = a.root.resolve()
    t0 = time.time()
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run = root / 'runs' / CASE / (('direct' if a.direct else a.backend) + '-' + stamp)
    d, prep, info = write_run(root, run, a.span, a.width, plies, a.element, 'scipy' if a.direct else a.backend,
                              a.rtol, a.krylov_maxiter, a.overhang, validate, 'scipy-direct' if a.direct else 'tifem',
                              assumed)
    mech, solver = d['solver']['mechanical'], info['solver']
    print('Run path', run, flush=True)
    print(f"{info['nodes']} nodes, {info['elements']} {a.element} (plies {plies}), {info['load_entries']} load "
          f"entries; {'SciPy direct' if a.direct else mech['linear_solver'] + ' + ' + mech['preconditioner']}, "
          f"rtol {float(mech['rtol']):g}", flush=True)
    if a.dry_run:
        return 0

    status, code, message, t_run, fill = 'completed', 0, 'step solved', None, None
    try:
        if a.direct:
            t_run = time.time()
            run_direct(run, d, prep)
        else:
            import taichi as ti
            from tifem.Sim_managers.config.loader import ConfigLoader
            from tifem.Sim_managers.unified_manager import UnifiedSimManager
            ti.init(arch=getattr(ti, a.backend), default_fp=ti.f64, enable_fallback=False)
            manager = UnifiedSimManager(config=ConfigLoader.load(run / 'resolved.yaml'))
            problem = check_solver_mesh(manager, prep['mesh'])
            if problem:
                raise RuntimeError(problem + '; the field fill cannot be mapped')
            diff, n_fills = fill_field(manager, prep['C'])
            fill = dict(readback_rel_diff=diff, n_fills=n_fills)
            if not diff <= 1e-12:
                raise RuntimeError(f'stiffness field read back differs by {diff:.3g}')
            t_run = time.time()
            manager.run()
    except BaseException as e:  # noqa: B036 (an interrupt also gets a status file)
        name = type(e).__name__
        if isinstance(e, KeyboardInterrupt):
            status, code, message = 'interrupted', 130, 'interrupted'
        elif isinstance(e, RuntimeError) and str(e).startswith('Implicit step failed'):
            status, code, message = 'step_failed', 2, str(e)
        else:
            status, code, message = 'error', 1, f'{name}: {e}'
            traceback.print_exc()
    finally:
        wall = time.time() - t0
        doc = dict(status=status, exit_code=code, message=message, field_fill=fill, wall_s=wall,
                   solve_s=(time.time() - t_run) if t_run is not None else None, solver=solver,
                   solver_kind=info['solver_kind'])
        (run / 'run_status.json').write_text(json.dumps(doc, indent=2) + '\n')
        print(f'status {status}: {message}; {wall:.1f} s', flush=True, file=sys.stderr if code else sys.stdout)
    return code


if __name__ == '__main__':
    sys.exit(main())
