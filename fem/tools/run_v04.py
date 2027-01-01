"""V04 driver: quarter notched round bar pulled quasi-statically to 6e-5 m, one study variant per
call. No acceptance decision is made here.

Variants: --increments 30|60|120 load steps over the same pseudo-time (total 30, ramp to the end
displacement at t = 30); --material gtn (classical GTN) or j2 (same Voce matrix, no damage);
--route rate_tangent (deck default, Demo 04b: newton_sbar corrector) or implicit (Aravas return,
corrector dropped) for the GTN branch; --element hex8 (C3D8 mesh) or hex20 (C3D20 mesh written by
tools/mesh_v04.py hex20, eight Gauss points); mesh from --mesh PATH, or --mesh-factor F generated
with tools/mesh_v04.py (C3D8; needs --nw-root and gmsh), or the deck's mesh.file under the package
root. A mesh that does not fit --element is refused.

The run folder runs/V04/<backend>-<utc stamp>/ holds resolved.yaml (mesh.file absolute),
variant.json, results/ (npz, float64), probes.csv and run_status.json. Fields are written at
loop steps 0 and n-1 (times dt and total) unless --frequency is given. probes.csv has one row per
accepted load step (cut-back substeps included), recorded just before the state is archived:
time, mean u_z of loaded_end and fixed_end, the z reactions of loaded_end and fixed_end (sum of
the internal force over the set, from the residual r = f_int - f_ext re-evaluated at the
converged displacement), the largest residual over free degrees of freedom, the largest void
fraction and PEEQ over all Gauss points, the Newton status and iterations, and the external work.
Quarter model, SI units.

solver_iterations.csv is the solver's own per-Newton-iteration record (debug.solver_iteration_csv):
Krylov iterations, exit flag and residuals of every inner solve and the Newton residual, for every
attempt, rejected ones and cut-back substeps included. --krylov-maxiter replaces
solver.mechanical.nk_krylov_maxiter, --rtol and --atol the Newton tolerances; the values used, and
the NumerixWeave and engine commits when they can be read, are recorded in variant.json and
run_status.json. tools/diag_v04.py compares runs side by side.

Examples:
  python tools/run_v04.py --mesh runs/V04/meshes/round_bar_quarter_f1.inp --increments 30
  python tools/run_v04.py --mesh-factor 0.5 --nw-root ~/NumerixWeave --increments 60
  python tools/run_v04.py --mesh runs/V04/meshes/round_bar_quarter_f1.inp --material j2
  python tools/run_v04.py --mesh runs/V04/meshes/round_bar_quarter_f1.inp --route implicit
  python tools/run_v04.py --mesh runs/V04/meshes/round_bar_quarter_f1_hex20.inp --element hex20
  python tools/run_v04.py --mesh runs/V04/meshes/round_bar_quarter_f1.inp --krylov-maxiter 3000 --rtol 1e-8
"""
import argparse
import copy
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from vvlib.v04 import ELEMENT_NODES, append_probe, drive, element_mismatch, prescribed, read_hex_inp

ROOT = Path(__file__).resolve().parents[1]
INCREMENTS = (30, 60, 120)
_AXIS = {'x': 0, 'y': 1, 'z': 2}


def apply_variant(deck, increments, material='gtn', route='rate_tangent', frequency=None, cutback=True,
                  element='hex8', krylov_maxiter=None, rtol=None, atol=None):
    """Copy of the deck for one variant. The pseudo-time total and the ramp are kept; n_steps and
    dt change. Output is npz, written at loop steps 0 and n-1 unless `frequency` is given. With
    hex20 the deck has no mesh.integration; the solver then uses the 2x2x2 rule. krylov_maxiter,
    rtol and atol, when given, replace solver.mechanical nk_krylov_maxiter, rtol and atol."""
    if element not in ELEMENT_NODES:
        raise ValueError(f'unknown element type {element!r}')
    d = copy.deepcopy(deck)
    d['mesh']['element_type'] = element
    if element == 'hex20':
        d['mesh'].pop('integration', None)
    t = d['solver']['time']
    total = float(t['total'])
    if abs(float(drive(d)['value']['t_end']) - total) > 1e-12 * total:
        raise ValueError('the loaded_end ramp must end at solver.time.total')
    n = int(increments)
    if n < 1:
        raise ValueError('increments must be positive')
    t['n_steps'] = n
    t['dt'] = total / n
    if not cutback:
        t['cutback'] = {'enabled': False}
    mat = d['materials'][0]
    if material == 'j2':
        mat.pop('GTN', None)
        d['physics']['damage'] = {'enabled': False, 'model': 'none'}
        d['output']['fields'] = [f for f in d['output']['fields'] if f not in ('volfrc', 'triaxiality')]
    elif material == 'gtn':
        if route == 'implicit':
            mat['GTN']['update_flag'] = 'implicit'
            mat['GTN'].pop('corrector', None)
        elif route == 'rate_tangent':
            mat['GTN']['update_flag'] = 'rate_tangent'
            mat['GTN']['corrector'] = 'newton_sbar'
        else:
            raise ValueError(f'unknown route {route!r}')
    else:
        raise ValueError(f'unknown material branch {material!r}')
    mech = d['solver']['mechanical']
    if krylov_maxiter is not None:
        if int(krylov_maxiter) < 1:
            raise ValueError('krylov_maxiter must be positive')
        mech['nk_krylov_maxiter'] = int(krylov_maxiter)
    for key, value in (('rtol', rtol), ('atol', atol)):
        if value is not None:
            if not float(value) > 0:
                raise ValueError(f'{key} must be positive')
            mech[key] = float(value)
    d['output']['format'] = 'npz'
    d['output']['frequency'] = int(frequency) if frequency else max(1, n - 1)
    return d


SOLVER_KEYS = ('type', 'linear_solver', 'preconditioner', 'rtol', 'atol', 'maxiter', 'line_search',
               'nk_eta_choice', 'nk_eta_constant', 'nk_krylov_maxiter')


def solver_settings(deck):
    """The solver.mechanical settings recorded with a run."""
    mech = deck['solver']['mechanical']
    return {k: mech.get(k) for k in SOLVER_KEYS}


def numerixweave_commit():
    """git HEAD of the source checkout tifem is imported from, or None (also for an installed
    package under site-packages, whose enclosing repository need not be its source)."""
    try:
        import importlib.util
        spec = importlib.util.find_spec('tifem')  # located, not imported
        where = Path(spec.origin).resolve().parent
        if 'site-packages' in where.parts:
            return None
        out = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=where, capture_output=True, text=True, timeout=10)
    except Exception:
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def engine_commit():
    """Commit the engine (taichi) build reports, or None."""
    try:
        import taichi
        return str(taichi._lib.core.get_commit_hash()) or None
    except Exception:
        return None


def place(deck, mesh_file, run):
    """Point the deck at the absolute mesh path and write the solver output into <run>/results."""
    deck['mesh']['file'] = str(Path(mesh_file).resolve())
    deck['output']['directory'] = str((Path(run) / 'results').resolve())
    return deck


def order_problems(position, icon, mesh, scale):
    """Differences between the solver's node coordinates (N, 3, m) and connectivity (E, 8 or 20)
    and the mesh read in ascending node and element labels (coordinates times `scale`). The
    connectivity must be identical, the node order within the elements included."""
    out = []
    want = mesh.coords * scale
    pos = np.asarray(position, dtype=float)
    if pos.shape != want.shape or not np.abs(pos - want).max() <= 1e-9 * np.ptp(want, axis=0).max():
        out.append('solver node coordinates differ from the mesh read in ascending node labels; '
                   'node sets cannot be mapped')
    if icon is None:
        out.append('the solver has no global connectivity ICON; element order cannot be checked')
    elif not np.array_equal(np.asarray(icon), mesh.conn):
        out.append('solver connectivity differs from the mesh read in ascending element labels, node order '
                   'included; Gauss point fields cannot be mapped to elements')
    return out


def constrained_mask(deck, mesh):
    """Boolean (N, 3): degrees of freedom held by a displacement Dirichlet condition."""
    mask = np.zeros((len(mesh.coords), 3), dtype=bool)
    for bc in deck['boundary_conditions']['dirichlet']:
        if bc['field'] == 'displacement':
            for c in bc.get('components', ['x', 'y', 'z']):
                mask[mesh.nsets[bc['region']], _AXIS[c]] = True
    return mask


class Probe:
    """Per accepted load step quantities, appended to probes.csv. Installed on the strategy's
    _archive_state, so it runs at the converged state before the archive."""

    def __init__(self, manager, deck, mesh, path):
        self.mgr = manager
        self.strategy = manager.strategy
        self.path = Path(path)
        self.loaded = mesh.nsets['loaded_end']
        self.fixed = mesh.nsets['fixed_end']
        self.free = ~constrained_mask(deck, mesh)
        self.drive = drive(deck)['value']
        self.count = 0
        self.work = 0.0
        self.last = (0.0, 0.0)

    def _read(self, sim, name):
        fields = getattr(sim, 'fields', None)
        if fields is not None and hasattr(fields, 'to_original_numpy') and fields.has_field(name):
            return np.asarray(fields.to_original_numpy(name), dtype=float)
        f = getattr(sim, name, None)
        return None if f is None else np.asarray(f.to_numpy(), dtype=float)

    def internal_force(self, sim, mech):
        """f_int (N, 3) at the current displacement; sim.Force is restored afterwards."""
        saved = sim.Force.to_numpy()
        try:
            sim.dt = 1.0
            # Same call as the strategy's residual, without the Dirichlet projection.
            mech.assemble_residual(sim.Displacement, sim, sim.Force)
            return self._read(sim, 'Force').reshape(-1, 3)
        finally:
            sim.Force.from_numpy(saved)

    def record(self):
        st = self.strategy
        sim, mech = st._sim, st._mech_op
        t = float(st._step_end_time())
        f = self.internal_force(sim, mech)
        u = self._read(sim, 'Displacement').reshape(-1, 3)
        r_loaded = float(f[self.loaded, 2].sum())
        r_fixed = float(f[self.fixed, 2].sum())
        u_end = float(u[self.loaded, 2].mean())
        self.work += 0.5 * (self.last[1] + r_loaded) * (u_end - self.last[0])
        self.last = (u_end, r_loaded)
        vf = self._read(sim, 'VolFrc')
        pq = self._read(sim, 'PEEQ')
        diag = getattr(st, '_last_newton_diagnostics', {}) or {}
        self.count += 1
        append_probe(self.path, dict(
            probe=self.count, step=int(st._step_count), time_s=t, dt_s=float(st._dt), u_end_m=u_end,
            u_end_target_m=prescribed(self.drive, t), u_fixed_m=float(u[self.fixed, 2].mean()),
            reaction_loaded_z_N=r_loaded, reaction_fixed_z_N=r_fixed,
            free_residual_max_N=float(np.abs(f[self.free]).max()) if self.free.any() else 0.0,
            max_void_fraction=None if vf is None else float(np.max(vf)),
            max_peeq=None if pq is None else float(np.max(pq)),
            newton_status=diag.get('status', ''), newton_iterations=diag.get('iters'),
            external_work_J=self.work, kinetic_energy_J=None))

    def install(self):
        original = self.strategy._archive_state

        def archive_with_probe():
            self.record()
            original()

        self.strategy._archive_state = archive_with_probe


def _versions():
    from importlib import metadata
    out = {'python': sys.version.split()[0]}
    for name in ('tifem', 'ticonstit', 'tisolvers', 'taichi', 'numpy', 'meshio'):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def resolve_mesh(a, deck, root):
    """Absolute mesh path for the arguments, generating a sized mesh when asked."""
    if a.mesh is not None:
        return a.mesh.resolve(strict=True)
    if a.mesh_factor is not None:
        import mesh_v04
        path = mesh_v04.MESH_DIR / mesh_v04.default_name(a.mesh_factor)
        if not path.exists():
            if a.nw_root is None:
                raise SystemExit(f'{path} not found; give --nw-root to generate it (needs gmsh) or --mesh PATH')
            digest, note = mesh_v04.generate(a.nw_root, a.mesh_factor, path)
            print(f'generated {path} sha256 {digest} {note}', flush=True)
        return path.resolve()
    path = (root / deck['mesh']['file']).resolve()
    if not path.exists():
        raise SystemExit(f'{path} not found; give --mesh PATH or --mesh-factor F --nw-root PATH '
                         f'(see tools/mesh_v04.py)')
    return path


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('--backend', choices=['cpu', 'cuda'], default='cpu')
    P.add_argument('--increments', type=int, choices=INCREMENTS, default=30)
    P.add_argument('--material', choices=['gtn', 'j2'], default='gtn')
    P.add_argument('--route', choices=['rate_tangent', 'implicit'], default='rate_tangent',
                   help='GTN stress update (ignored for j2)')
    P.add_argument('--element', choices=list(ELEMENT_NODES), default='hex8',
                   help='element type; hex20 needs a C3D20 mesh (tools/mesh_v04.py hex20)')
    m = P.add_mutually_exclusive_group()
    m.add_argument('--mesh', type=Path, default=None, help='mesh file (mm) generated elsewhere')
    m.add_argument('--mesh-factor', type=float, default=None, help='element size factor for tools/mesh_v04.py')
    P.add_argument('--nw-root', type=Path, default=None, help='NumerixWeave checkout for mesh generation')
    P.add_argument('--frequency', type=int, default=None, help='output every N loop steps (default n-1)')
    P.add_argument('--no-cutback', action='store_true', help='stop at a failed step instead of cutting it back')
    P.add_argument('--krylov-maxiter', type=int, default=None,
                   help='Krylov iterations per inner solve (default: deck nk_krylov_maxiter)')
    P.add_argument('--rtol', type=float, default=None, help='Newton relative tolerance (default: deck)')
    P.add_argument('--atol', type=float, default=None, help='Newton absolute tolerance in N (default: deck)')
    P.add_argument('--dry-run', action='store_true', help='write and validate the run folder, do not run')
    P.add_argument('--root', type=Path, default=ROOT)
    a = P.parse_args(argv)

    from mesh_v04 import check, sha256
    root = a.root.resolve()
    base = yaml.safe_load((root / 'inputs' / 'V04.yaml').read_text())
    mesh_file = resolve_mesh(a, base, root)
    mesh = read_hex_inp(mesh_file)
    mismatch = element_mismatch(a.element, mesh)
    if mismatch:
        hint = (f'convert it with tools/mesh_v04.py hex20 --source {mesh_file} --out OUT and give --mesh OUT'
                if a.element == 'hex20' else 'give --element hex20 or a C3D8 mesh')
        raise SystemExit(f'mesh {mesh_file}: {mismatch}; {hint}')
    summary, problems = check(mesh_file)
    if problems:
        raise SystemExit(f'mesh {mesh_file}: ' + '; '.join(problems))
    try:
        d = apply_variant(base, a.increments, a.material, a.route, a.frequency, not a.no_cutback, a.element,
                          a.krylov_maxiter, a.rtol, a.atol)
    except ValueError as e:
        P.error(str(e))
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run = root / 'runs' / 'V04' / (a.backend + '-' + stamp)
    place(d, mesh_file, run)
    diag_csv = run / 'solver_iterations.csv'
    d.setdefault('debug', {})['solver_iteration_csv'] = str(diag_csv)

    from tifem.Sim_managers.config.loader import ConfigLoader
    ConfigLoader.from_dict(d)
    run.mkdir(parents=True, exist_ok=False)
    (run / 'resolved.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    variant = dict(increments=a.increments, material=a.material, route=a.route if a.material == 'gtn' else 'j2',
                   element=a.element, mesh_file=str(mesh_file), mesh_sha256=sha256(mesh_file), mesh_factor=a.mesh_factor,
                   mesh_nodes=summary['nodes'], mesh_elements=summary['elements'], mesh_nsets=summary['nsets'],
                   cutback=not a.no_cutback, frequency=d['output']['frequency'], backend=a.backend,
                   solver=solver_settings(d), solver_iterations_csv=str(diag_csv),
                   numerixweave_commit=numerixweave_commit(), versions=_versions())
    print('Run path', run, flush=True)
    if a.dry_run:
        (run / 'variant.json').write_text(json.dumps(variant, indent=2) + '\n')
        return 0

    import taichi as ti
    from tifem.Sim_managers.unified_manager import UnifiedSimManager
    ti.init(arch=getattr(ti, a.backend), default_fp=ti.f64, enable_fallback=False)
    variant['engine_commit'] = engine_commit()
    mgr = UnifiedSimManager(config=ConfigLoader.load(run / 'resolved.yaml'))
    icon = getattr(mgr, 'ICON', None)
    icon = None if icon is None else icon.to_numpy()
    problems = order_problems(mgr.position.to_numpy(), icon, mesh, float(d['mesh'].get('scale_factor', 1.0)))
    if problems:
        raise SystemExit('; '.join(problems))
    variant.update(connectivity='identical, node order included', strategy=type(mgr.strategy).__name__,
                   mechanical_operator=type(mgr.components.fe_operators['mechanical']).__name__)
    (run / 'variant.json').write_text(json.dumps(variant, indent=2) + '\n')
    probe = Probe(mgr, d, mesh, run / 'probes.csv')
    probe.install()
    status = dict(completed=False, error=None, solver=variant['solver'],
                  solver_iterations_csv=variant['solver_iterations_csv'],
                  numerixweave_commit=variant['numerixweave_commit'], engine_commit=variant['engine_commit'])
    t0 = time.monotonic()
    try:
        mgr.run()
        status['completed'] = True
    except Exception as e:
        status['error'] = f'{type(e).__name__}: {e}'
        raise
    finally:
        status.update(wall_s=time.monotonic() - t0, probe_rows=probe.count)
        (run / 'run_status.json').write_text(json.dumps(status, indent=2) + '\n')
        print('run_status', json.dumps(status), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
