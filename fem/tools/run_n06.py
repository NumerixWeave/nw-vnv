"""Run N06, the wrapped thick cylinder of NAFEMS R0031 test 2, for one study variant.

The variant is the number of elements across the liner and across the wrap, the number over the
quarter circle, the element (hex8 fully integrated, hex20 with the solver's 2x2x2 rule) and the load
case (pressure alone, or with --heated the uniform rise delta_T = 130 K of the case).

The driver
- builds the mesh (tools/mesh_n06.py) and the nodal loads: the bore pressure as consistent forces
  and, with --heated, the forces of the thermal strain at the solver's Gauss points
  (vvlib.n06.thermal_forces); nodes with equal force vectors share one load entry;
- writes inputs/N06.yaml with the mesh, the loads, the top-plane displacement delta = 1e-3 h of
  step 2 and the output folder as runs/N06/<backend>-<utc stamp>/resolved.yaml;
- builds the solver, checks that its node coordinates and connectivity are the mesh rows, fills the
  per-(element, Gauss point) stiffness field (liner stiffness, or the wrap stiffness rotated to the
  polar angle of the point; vvlib.n06.gauss_fields), reads it back, and runs the two load steps.

Files in the run folder: mesh/N06_<variant>.inp, resolved.yaml, results/ (npz, float64),
n06.json (variant, geometry, material data with the assumed constants, load totals, versions),
field_fill.npz (the filled stiffness C_voigt (E, Q, 6, 6) in Pa, Pattern-1, and the thermal strain
eps_star (E, Q, 3, 3), both at the Gauss points in solver order), run_status.json. Exit code 0 when
both steps converge, 2 when a step fails, 1 for other errors.

Score with: python tools/evaluate.py N06 <run folder>

Examples:
  python tools/run_n06.py --radial 2 --angular 8                      # pressure, coarsest HEX8
  python tools/run_n06.py --radial 8 --angular 32 --element hex20 --heated --backend cuda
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
import mesh_n06  # noqa: E402
from vvlib import common, fem, n06  # noqa: E402
from vvlib.conventions import gauss_xi, resolve  # noqa: E402

CASE = 'N06'
AXIAL_STRAIN_PROBE = 1.0e-3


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


def configure(d, mesh_file, element, height, loads, out_dir, rtol=None, krylov_maxiter=None):
    """Apply the variant to the deck dict `d` in place and return it. hex20 drops mesh.integration
    (the solver then uses the 2x2x2 rule)."""
    d['mesh']['file'] = str(mesh_file)
    d['mesh']['element_type'] = element
    if element == 'hex20':
        d['mesh'].pop('integration', None)
    top = next(b for b in d['boundary_conditions']['dirichlet'] if b['region'] == 'top')
    top['value'] = dict(type='tabular', table=[[0.0, 0.0], [1.0, 0.0], [2.0, AXIAL_STRAIN_PROBE * height]])
    d['boundary_conditions']['loads'] = loads
    d['output'].update(directory=str(out_dir), format='npz', frequency=1)
    mech = d['solver']['mechanical']
    if rtol is not None:
        mech['rtol'] = float(rtol)
    if krylov_maxiter is not None:
        mech['nk_krylov_maxiter'] = int(krylov_maxiter)
    return d


def prepare(par, n_liner, n_wrap, n_theta, element, heated, height):
    """Mesh, layers, Gauss point fields, nodal forces and load summary of one variant."""
    radii = [float(v) for v in par['radii_m']]
    p = float(par['pressure_Pa'])
    dT = float(par['delta_T_K'][1]) if heated else 0.0
    mat = n06.material(par)
    mesh = mesh_n06.build(n_liner, n_wrap, n_theta, element, height, radii)
    layers = n06.element_layers(mesh, radii[1])
    xi = gauss_xi(resolve(), element)
    w = fem.solver_rule(mesh.nodes_per_element)[1]
    x, C, eps = n06.gauss_fields(mesh, layers, xi, mat, dT)
    Fp, area = mesh_n06.pressure_forces(mesh, n_liner, n_wrap, p)
    Ft = n06.thermal_forces(mesh, xi, w, C, eps) if heated else np.zeros_like(Fp)
    expected = np.array([p * radii[0] * height, p * radii[0] * height, 0.0])
    total = (Fp + Ft).sum(axis=0)
    if not np.linalg.norm(total - expected) <= 1e-10 * np.linalg.norm(expected):
        raise ValueError(f'load resultant {total.tolist()} N differs from p a h = {expected.tolist()} N')
    summary = dict(pressure_resultant_N=Fp.sum(axis=0).tolist(), thermal_resultant_N=Ft.sum(axis=0).tolist(),
                   thermal_force_max_N=float(np.abs(Ft).max()), pressure_force_max_N=float(np.abs(Fp).max()),
                   bore_area_m2=area)
    return dict(mesh=mesh, layers=layers, x=x, C=C, eps=eps, F=Fp + Ft, mat=mat, dT=dT, radii=radii, p=p,
                summary=summary)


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
    Returns the largest relative difference of the read-back field."""
    from tifem.Sim_managers.elastic_field import elastic_field_law
    law = elastic_field_law(manager)
    if (law.n_elem, law.n_gp) != C.shape[:2]:
        raise RuntimeError(f'stiffness field shape ({law.n_elem}, {law.n_gp}) is not {C.shape[:2]}')
    law.set_C_voigt(C)
    back = law.get_C_voigt()
    return float(np.abs(back - C).max() / np.abs(C).max()), int(law.n_fills)


def write_run(root, run, n_liner, n_wrap, n_theta, element, heated, height=mesh_n06.HEIGHT_M, backend='cpu',
              rtol=None, krylov_maxiter=None, validate=None):
    """Write the run folder `run` of one variant (mesh, resolved.yaml, n06.json, field_fill.npz) from
    the case and deck under `root`. `validate(deck dict)` is called before anything is written (the
    solver's ConfigLoader.from_dict in a run). Returns the deck, the prepare() dict and the record."""
    import yaml
    root, run = Path(root), Path(run)
    par = yaml.safe_load((root / 'cases' / f'{CASE}.yaml').read_text())['parameters']
    prep = prepare(par, n_liner, n_wrap, n_theta, element, heated, height)
    mesh = prep['mesh']
    loads = build_loads(mesh, prep['F'])
    tag = f'{n_liner}+{n_wrap}x{n_theta}_{element}' + ('_heated' if heated else '')
    mesh_file = run / 'mesh' / f'{CASE}_{tag}.inp'
    d = yaml.safe_load((root / 'inputs' / f'{CASE}.yaml').read_text())
    configure(d, mesh_file, element, height, loads, run / 'results', rtol, krylov_maxiter)
    total, want = common.nodal_loads(d, mesh).sum(axis=0), prep['F'].sum(axis=0)
    if not np.linalg.norm(total - want) <= 1e-10 * np.linalg.norm(want):
        raise ValueError(f'deck load resultant {total.tolist()} N differs from {want.tolist()} N')
    if validate is not None:
        validate(d)
    run.mkdir(parents=True, exist_ok=False)
    mesh_n06.write_inp(mesh_file, mesh, f'N06 quarter cylinder {tag}')
    (run / 'resolved.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    np.savez(run / n06.FILL_RECORD, C_voigt=prep['C'], eps_star=prep['eps'], gp_x=prep['x'], layer=prep['layers'])
    mech = d['solver']['mechanical']
    solver = {k: mech.get(k) for k in ('linear_solver', 'preconditioner', 'rtol', 'atol', 'maxiter',
                                       'nk_eta_choice', 'nk_eta_constant', 'nk_krylov_maxiter')}
    info = dict(case=CASE, n_liner=n_liner, n_wrap=n_wrap, n_theta=n_theta, element=element,
                heated=bool(heated), delta_T_K=prep['dT'], pressure_Pa=prep['p'], radii_m=prep['radii'],
                height_m=height, top_uz_step2_m=AXIAL_STRAIN_PROBE * height, backend=backend,
                nodes=int(len(mesh.coords)), elements=int(len(mesh.conn)), load_entries=len(loads),
                liner_elements=int(np.sum(prep['layers'] == 0)), wrap_elements=int(np.sum(prep['layers'] == 1)),
                material=prep['mat'], material_source='transcribed from vendor pages (WRAP, WRAPA); '
                'wrap_nu23, wrap_G12_Pa (= G13) assumed, wrap_G23_Pa = E2 / (2 (1 + nu23))',
                assumed=n06.ASSUMED, loads=prep['summary'], solver=solver, mesh_file=str(mesh_file),
                versions=_versions())
    (run / n06.RUN_RECORD).write_text(json.dumps(info, indent=2) + '\n')
    return d, prep, info


def _versions():
    from importlib import metadata
    out = {'python': sys.version.split()[0]}
    for name in ('nw-tifem', 'nw-ticonstit', 'nw-tisolvers', 'nw-engine', 'taichi', 'numpy'):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    try:
        from taichi._lib import core
        out['taichi_commit'] = core.get_commit_hash()
    except Exception:  # an engine without the call
        out['taichi_commit'] = None
    return out


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('--radial', type=int, default=None, help='elements across each layer (case: 2, 4, 8, 16)')
    P.add_argument('--radial-liner', type=int, default=None, help='elements across the liner (default --radial)')
    P.add_argument('--radial-wrap', type=int, default=None, help='elements across the wrap (default --radial)')
    P.add_argument('--angular', type=int, default=16, help='elements over the quarter circle (default 16)')
    P.add_argument('--element', choices=['hex8', 'hex20'], default='hex8')
    P.add_argument('--heated', action='store_true', help='add the uniform temperature rise of the case (130 K)')
    P.add_argument('--height', type=float, default=mesh_n06.HEIGHT_M, help='axial height in m (default 1e-3)')
    P.add_argument('--rtol', type=float, default=None, help='Newton relative tolerance (default: deck)')
    P.add_argument('--krylov-maxiter', type=int, default=None, help='CG iterations per solve (default: deck)')
    P.add_argument('--backend', choices=['cpu', 'cuda'], default='cpu')
    P.add_argument('--dry-run', action='store_true', help='write and validate the run folder, do not run')
    P.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    a = P.parse_args(argv)
    n_liner = a.radial_liner or a.radial
    n_wrap = a.radial_wrap or a.radial
    if not n_liner or not n_wrap:
        P.error('give --radial, or both --radial-liner and --radial-wrap')
    if min(n_liner, n_wrap, a.angular) < 1 or not a.height > 0:
        P.error('element counts must be positive integers and the height positive')

    from tifem.Sim_managers.config.loader import ConfigLoader

    root = a.root.resolve()
    t0 = time.time()
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run = root / 'runs' / CASE / (a.backend + '-' + stamp)
    d, prep, info = write_run(root, run, n_liner, n_wrap, a.angular, a.element, a.heated, a.height, a.backend,
                              a.rtol, a.krylov_maxiter, validate=ConfigLoader.from_dict)
    mesh, mech, solver = prep['mesh'], d['solver']['mechanical'], info['solver']
    loads = d['boundary_conditions']['loads']
    print('Run path', run, flush=True)
    print(f"{info['nodes']} nodes, {info['elements']} {a.element} ({info['liner_elements']} liner, "
          f"{info['wrap_elements']} wrap), {len(loads)} load entries, dT = {prep['dT']:g} K; "
          f"{mech['linear_solver']} + {mech['preconditioner']}, rtol {float(mech['rtol']):g}", flush=True)
    if a.dry_run:
        return 0

    import taichi as ti
    from tifem.Sim_managers.unified_manager import UnifiedSimManager
    ti.init(arch=getattr(ti, a.backend), default_fp=ti.f64, enable_fallback=False)
    status, code, message, t_run, fill = 'completed', 0, 'both steps solved', None, None
    try:
        manager = UnifiedSimManager(config=ConfigLoader.load(run / 'resolved.yaml'))
        problem = check_solver_mesh(manager, mesh)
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
                   solve_s=(time.time() - t_run) if t_run is not None else None, solver=solver)
        (run / 'run_status.json').write_text(json.dumps(doc, indent=2) + '\n')
        print(f'status {status}: {message}; {wall:.1f} s', flush=True, file=sys.stderr if code else sys.stdout)
    return code


if __name__ == '__main__':
    sys.exit(main())
