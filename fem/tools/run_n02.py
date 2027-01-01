"""Run N02 (NAFEMS LE11, thermal stress under a prescribed temperature field) for one variant.

Variants (vvlib.n02): le11 (the scored case), free_uniform (the solid on its symmetry planes,
uniform rise), free_linear (the patch cube on 3-2-1 supports, linear rise) and clamped (the patch
cube with every node fixed, case field). The study arm is the refinement level of the solid
(tools/mesh_n02.py) or the elements per side of the cube, the element (hex8 fully integrated, or
hex20 with the solver's 2x2x2 rule) and the formulation (small_strain, as the case asks, or
total_lagrangian).

Temperature field. The case field T = T_sf + sqrt(x^2 + y^2) + z (m, K; T_sf = stress_free_K of
the case) is a vendor transcription of LE11 and is used as the case records it. TiFEM reads no
spatially varying temperature from a deck, so the driver puts it into the solver's own fields:
the deck enables the thermal PDE with one temperature condition on the node set 'all', and after
the manager is built the driver writes each node's prescribed value
- into the value array of that condition (the 'temperature' constraint of the boundary-condition
  context), again before every solver step through an updater added to the solver's
  time-dependent boundary updaters, and
- into the nodal temperature and its old-step copy, so the first mechanical pass of the step
  already reads it.
With every node held, the thermal solve of each stagger pass leaves the field as written, and the
mechanics (physics.mechanics.eigenstrains: [thermal]) interpolates it to each integration point.
The written values are read back and compared before the run.

Run folder runs/N02/<backend>-<utc stamp>/: mesh/ (the .inp), resolved.yaml, results/ (npz,
float64), run_info.json (variant, mesh, geometry with its source and status, axis of
revolution, field, versions, how the run ended, wall time). Exit code 0 when the run completed.

Examples (cheapest first):
  python tools/run_n02.py --variant clamped --n 2
  python tools/run_n02.py --variant le11 --level 1 --element hex8
  python tools/run_n02.py --variant le11 --level 4 --element hex20 --backend cuda
"""
import argparse
import datetime
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mesh_n02  # noqa: E402
from vvlib import n02  # noqa: E402

CASE = 'N02'


class PrescribedTemperature:
    """Time-dependent boundary updater that holds every node of the temperature constraint at its
    prescribed value. Called by the strategy before each step; the values do not change in time."""

    def __init__(self, constraint, values):
        self.constraint = constraint
        self.values = np.ascontiguousarray(values, dtype=np.float64)
        mask = constraint.mask.to_numpy().astype(bool)
        if mask.shape != self.values.shape or not mask.all():
            raise RuntimeError('the temperature condition of the deck does not hold every node')

    def __call__(self, t):
        self.constraint.xD.from_numpy(self.values)
        return t


def check_order(position, coords):
    """Problem text when the solver's node coordinates differ from the mesh rows, else ''."""
    pos = np.asarray(position, dtype=float)
    if pos.shape != coords.shape:
        return f'solver holds {pos.shape[0]} nodes, the mesh {len(coords)}'
    worst = float(np.abs(pos - coords).max())
    if worst > 1e-12 * float(np.abs(coords).max()):
        return f'solver node coordinates differ from the mesh rows by up to {worst:.3g} m'
    return ''


def size_aware_atol(d, n_nodes, ref_nodes=None):
    """Scale solver.mechanical.atol (N) by sqrt(n_nodes / ref_nodes); return the new value.

    The residual is a vector over all nodes, so at a fixed per-node error its 2-norm grows as the
    square root of the node count. The deck atol was set on the coarse meshes; on the HEX20 level 8
    solid (about 790k unknowns) it is out of reach in f64 and the mechanical solve fails. The
    reference is the HEX20 level 1 solid of the default geometry."""
    if ref_nodes is None:
        ref_nodes = len(mesh_n02.build_solid(1, 'hex20', mesh_n02.GEOMETRY_LE11).coords)
    mech = d['solver']['mechanical']
    mech['atol'] = float(mech['atol']) * math.sqrt(max(n_nodes, ref_nodes) / ref_nodes)
    return mech['atol']


def configure(d, mesh_file, element, variant, formulation='small_strain', linear_solver=None, preconditioner=None,
              rtol=None, krylov_maxiter=None):
    """Apply the variant and solver options to the deck dict `d` in place; return it. hex20 drops
    mesh.integration (the solver then uses the 2x2x2 rule); preconditioner hp_multigrid adds an
    empty options block (solver defaults). The displacement conditions are those of the variant;
    the temperature condition of the deck is kept."""
    d['mesh']['file'] = str(mesh_file)
    d['mesh']['element_type'] = element
    if element == 'hex20':
        d['mesh'].pop('integration', None)
    d['physics']['mechanics']['formulation'] = formulation
    temp = [b for b in d['boundary_conditions']['dirichlet'] if b['field'] == 'temperature']
    if len(temp) != 1 or temp[0]['region'] != 'all':
        raise ValueError('the deck needs exactly one temperature condition, on the node set all')
    d['boundary_conditions']['dirichlet'] = n02.dirichlet(variant) + temp
    mech = d['solver']['mechanical']
    for key, value in (('linear_solver', linear_solver), ('preconditioner', preconditioner)):
        if value is not None:
            mech[key] = value
    if mech.get('linear_solver') == 'direct':
        # The direct solve is experimental and takes no preconditioner.
        mech['preconditioner'] = 'none'
        d['allow_experimental'] = True
    if mech.get('preconditioner') == 'hp_multigrid':
        mech.setdefault('hp_multigrid', {})
    else:
        mech.pop('hp_multigrid', None)
    if rtol is not None:
        mech['rtol'] = float(rtol)
    if krylov_maxiter is not None:
        mech['nk_krylov_maxiter'] = int(krylov_maxiter)
    return d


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


def inject(manager, values):
    """Write the prescribed nodal temperature into the solver (module docstring) and return
    (updater, largest read-back difference in K)."""
    constraint = manager.components.bc_context.get_constraints('temperature')
    if constraint is None:
        raise RuntimeError('the solver holds no temperature constraint')
    updater = PrescribedTemperature(constraint, values)
    updater(0.0)
    manager.components.time_bcs.append(updater)
    fields = [manager.Temperature] + ([manager.Temperature0] if hasattr(manager, 'Temperature0') else [])
    for f in fields:
        f.from_numpy(updater.values)
    sim = manager.components.fe_operators['mechanical'].sim
    readback = [constraint.xD.to_numpy()] + [f.to_numpy() for f in fields] + [sim.Temperature.to_numpy()]
    return updater, max(float(np.abs(r.reshape(values.shape) - values).max()) for r in readback)


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('--variant', choices=n02.VARIANTS, default='le11')
    P.add_argument('--level', type=int, default=1, help='refinement level of the solid (case: 1, 2, 4, 8)')
    P.add_argument('--n', type=int, default=2, help='elements per side of the patch cube (even)')
    P.add_argument('--element', choices=['hex8', 'hex20'], default='hex8')
    P.add_argument('--formulation', choices=['small_strain', 'total_lagrangian'], default='small_strain')
    P.add_argument('--geometry', type=Path, default=None,
                   help='geometry JSON of the solid (default: the ESRD transcription, mesh_n02.GEOMETRY_LE11)')
    P.add_argument('--linear-solver', choices=['cg', 'minres', 'gmres', 'direct'], default=None,
                   help='direct: sparse LU (cuDSS on CUDA), preconditioner none, allow_experimental (DEV-037)')
    P.add_argument('--preconditioner', choices=['diagonal', 'block_jacobi', 'hp_multigrid'], default=None)
    P.add_argument('--rtol', type=float, default=None, help='Newton relative tolerance (default: deck)')
    P.add_argument('--krylov-maxiter', type=int, default=None, help='Krylov iterations per solve (default: deck)')
    P.add_argument('--size-aware-tol', action='store_true',
                   help='scale the deck atol by sqrt(unknowns / unknowns of the HEX20 level 1 solid)')
    P.add_argument('--backend', choices=['cpu', 'cuda'], default='cpu')
    P.add_argument('--dry-run', action='store_true', help='write and validate the run folder, do not run')
    P.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    a = P.parse_args(argv)
    if a.level < 1 or a.n < 2 or a.n % 2:
        P.error('level must be a positive integer and n an even integer of at least 2')

    import yaml
    from tifem.Sim_managers.config.loader import ConfigLoader

    root = a.root.resolve()
    spec = yaml.safe_load((root / 'cases' / f'{CASE}.yaml').read_text())
    n02.check_case_formula(spec)
    T_sf = float(spec['parameters']['stress_free_K'])
    d = yaml.safe_load((root / 'inputs' / f'{CASE}.yaml').read_text())
    body = n02.BODY[a.variant]
    if body == 'solid':
        geometry = mesh_n02.load_geometry(a.geometry)
        mesh = mesh_n02.build_solid(a.level, a.element, geometry)
        tag = f'{a.variant}_L{a.level}_{a.element}'
        heading = f'N02 solid of revolution level {a.level} {a.element}'
    else:
        geometry = None
        mesh = mesh_n02.build_cube(a.n, a.element)
        tag = f'{a.variant}_n{a.n}_{a.element}'
        heading = f'N02 patch cube n {a.n} {a.element}'
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run = root / 'runs' / CASE / (a.backend + '-' + stamp)
    mesh_file = run / 'mesh' / f'{CASE}_{tag}.inp'
    configure(d, mesh_file, a.element, a.variant, a.formulation, a.linear_solver, a.preconditioner, a.rtol,
              a.krylov_maxiter)
    if a.size_aware_tol:
        size_aware_atol(d, len(mesh.coords))
    d['output'].update(directory=str(run / 'results'), format='npz', frequency=1)
    ConfigLoader.from_dict(d)
    values = n02.prescribed_temperature(a.variant, mesh.coords, T_sf)
    run.mkdir(parents=True, exist_ok=False)
    mesh_n02.write_inp(mesh_file, mesh, heading)
    (run / 'resolved.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    mech = d['solver']['mechanical']
    info = dict(case=CASE, variant=a.variant, body=body, level=a.level if body == 'solid' else None,
                cube_n=a.n if body == 'cube' else None, element=a.element, formulation=a.formulation,
                backend=a.backend, geometry=geometry, axis='z', field=n02.FIELD_OF[a.variant].__name__,
                case_formula=n02.CASE_FORMULA if a.variant in ('le11', 'clamped') else None,
                field_source=('cases/N02.yaml delta_T_K, vendor transcription of LE11'
                              if a.variant in ('le11', 'clamped') else 'tools/vvlib/n02.py'),
                stress_free_K=T_sf, prescribed_min_K=float(values.min()), prescribed_max_K=float(values.max()),
                nodes=int(len(mesh.coords)), elements=int(len(mesh.conn)), dofs=3 * int(len(mesh.coords)),
                mesh_file=str(mesh_file),
                solver={k: mech.get(k) for k in ('linear_solver', 'preconditioner', 'rtol', 'atol', 'maxiter',
                                                 'nk_krylov_maxiter', 'stagger_tol')},
                versions=_versions())
    (run / 'run_info.json').write_text(json.dumps(info, indent=2) + '\n')
    print('Run path', run, flush=True)
    print(f"{a.variant}: {info['nodes']} nodes, {info['elements']} {a.element}, {a.formulation}; "
          f"prescribed T {values.min():.6g} to {values.max():.6g} K", flush=True)
    if a.dry_run:
        return 0

    import taichi as ti
    from tifem.Sim_managers.unified_manager import UnifiedSimManager
    ti.init(arch=getattr(ti, a.backend), default_fp=ti.f64, enable_fallback=False)
    t0 = time.time()
    t_run = None
    status, code, message = 'completed', 0, 'run completed'
    try:
        manager = UnifiedSimManager(config=ConfigLoader.load(run / 'resolved.yaml'))
        problem = check_order(manager.position.to_numpy(), mesh.coords)
        if problem:
            raise RuntimeError(problem + '; the nodal temperature cannot be mapped')
        _, diff = inject(manager, values)
        if diff != 0.0:
            raise RuntimeError(f'the solver fields read back the prescribed temperature with an error of {diff:g} K')
        info.update(strategy=type(manager.strategy).__name__, temperature_readback_K=diff)
        t_run = time.time()
        manager.run()
    except BaseException as e:  # noqa: B036 (an interrupt also gets a status)
        status, code = ('interrupted', 130) if isinstance(e, KeyboardInterrupt) else ('error', 1)
        message = f'{type(e).__name__}: {e}'
        if code == 1:
            traceback.print_exc()
    finally:
        wall = time.time() - t0
        info.update(status=status, exit_code=code, message=message, wall_s=wall,
                    setup_s=(t_run - t0) if t_run is not None else wall,
                    solve_s=(time.time() - t_run) if t_run is not None else None)
        (run / 'run_info.json').write_text(json.dumps(info, indent=2) + '\n')
        print(f'status {status}: {message}; {wall:.0f} s', flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main())
