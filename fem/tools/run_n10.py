"""Run N10, the 45-degree curved cantilever under a growing out-of-plane end load (NAFEMS 3DNLG-5),
as a solid, for one study variant.

The variant is the mesh (tools/mesh_n10.py: elements along the arc, elements across each side of
the section, hex20 with the solver's 2x2x2 rule or hex8 fully integrated), the material (svk, the
deck's Elastic card, which is St. Venant-Kirchhoff under total Lagrangian; or neo_hookean with the
same small-strain moduli, to bound the constitutive part of the solid-against-beam difference) and
the number of equal load steps. The driver writes the mesh, the run folder
runs/N10/<backend>-<utc stamp>/ (resolved.yaml, mesh/, results/ in npz, run_info.json), runs the
solver and records what the solver does not write.

End load: the deck's load entries are replaced by one traction entry per tip-face node carrying
P_max w_a e_z, w_a the consistent weights of a uniform traction over the face (mesh_n10.tip_weights),
so the resultant is P_max e_z through the face centroid and its moment about the centroid is zero.
The load is dead: its direction stays +z and its material points are fixed. The solver applies
nodal loads at their full value; before each solver step the driver's updater, added to the
solver's time-dependent boundary updaters, scales the nodal load values by t / total, with t the
end time of the attempted step, a cut-back sub-step included.

--linear-check replaces P_max by a small load (default 3 N, 0.1 % of 3000) and takes 2 steps; the
first step is then compared with the Castigliano deflection (vvlib/n10.py).

probes.csv, one row per load step at the converged state (step -1 is the unloaded start):
  time_s, load_factor, pz_N               load time, t / total, applied Pz (N)
  tip_{x,y,z}_mm, tip_u{x,y,z}_mm         tip face centroid, current position and displacement
  tip_node_uz_mm                          u_z of the tip_centroid node (empty when there is none)
  reaction_{x,y,z}_N, reaction_m{x,y,z}_Nmm
                                          resultant force and moment about the root centroid
                                          (the origin) of the internal forces at the root nodes
  load_m{x,y,z}_Nmm                       moment of the applied nodal loads about the origin
  force_balance_rel, moment_balance_rel   |R + P| / P and |M_R + M_P| / (P R alpha)
  residual_free_N                         2-norm of the internal minus external force over the
                                          free degrees of freedom
  converged, iterations, newton_residual, substeps, cuts
fd_check.csv: finite-difference tangent check at the load steps of --fd-steps, done at the
converged state before the solver commits it; same method and columns as V02 (vvlib/v02.py), with
the load factor in the theta_rad column.
run_status.json: how the run ended; exit code 0 for completed and stopped_after, 2 for a step the
solver could not solve, 1 for other errors.

Units: mm, N, N mm; time is the load pseudo-time (total 1).

Examples (cheapest first):
  python tools/run_n10.py --arc 8 --sec 1 --steps 4 --stop-after 2
  python tools/run_n10.py --arc 16 --sec 2 --linear-check
  python tools/run_n10.py --arc 32 --sec 2 --steps 40 --backend cuda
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
import mesh_n10  # noqa: E402
from run_v02 import StopAfter, _versions, check_order, classify_stop  # noqa: E402
from vvlib import n10, v02  # noqa: E402

CASE = 'N10'
COLUMNS = n10.PROBE_COLUMNS
LINEAR_CHECK_P = 3.0
MATERIALS = ('svk', 'neo_hookean')


def load_sets(mesh, weights):
    """{name: rows} of one node set per loaded tip node (weight not zero), named tipload_<label>."""
    rows = np.flatnonzero(weights != 0.0)
    return {f'tipload_{int(mesh.node_ids[r])}': np.array([r]) for r in rows}


def configure(d, mesh_file, element, material, p_max, weights, mesh, n_steps, linear_solver='deck',
              preconditioner='deck', rtol=None, krylov_maxiter=None, max_cuts=None, load_predictor='deck'):
    """Apply the study variant and solver options to the deck dict `d` in place; return it.

    Loads: one traction entry per loaded tip node (load_sets), value P_max w_a e_z / sum w. Material
    neo_hookean replaces the Elastic card by a HyperElastic card with mu = E / (2 (1 + nu)) and
    kappa = E / (3 (1 - 2 nu)). hex20 drops mesh.integration; hex8 sets it to full."""
    d['mesh']['file'] = str(mesh_file)
    d['mesh']['element_type'] = element
    if element == 'hex20':
        d['mesh'].pop('integration', None)
    else:
        d['mesh']['integration'] = 'full'
    card = d['materials'][0]
    if material == 'neo_hookean':
        el = card.pop('Elastic')
        E, nu = float(el['E']), float(el['nu'])
        card['type'] = 'HyperElastic'
        card['Physical'] = {'rho': float(el.get('rho', 1e-9))}
        card['HyperElastic'] = {'model': 'neo_hookean', 'mu': E / (2 * (1 + nu)), 'kappa': E / (3 * (1 - 2 * nu))}
    total_w = float(weights.sum())
    d['boundary_conditions']['loads'] = [
        {'type': 'traction', 'region': name, 'value': [0.0, 0.0, float(p_max * weights[r[0]] / total_w)]}
        for name, r in load_sets(mesh, weights).items()]
    t = d['solver']['time']
    t['n_steps'] = int(n_steps)
    t['dt'] = float(t['total']) / int(n_steps)
    mech = d['solver']['mechanical']
    if linear_solver != 'deck':
        mech['linear_solver'] = linear_solver
        if linear_solver != 'direct' and mech.get('preconditioner') == 'none' and preconditioner == 'deck':
            mech['preconditioner'] = 'diagonal'
    if preconditioner != 'deck':
        mech['preconditioner'] = preconditioner
    if mech.get('preconditioner') == 'hp_multigrid':
        mech.setdefault('hp_multigrid', {})
    else:
        mech.pop('hp_multigrid', None)
    if material == 'neo_hookean' and mech.get('linear_solver') == 'direct':
        raise ValueError("the direct solver takes Elastic cards only; give neo_hookean an iterative solver, "
                         "e.g. --linear-solver gmres --preconditioner block_jacobi")
    if rtol is not None:
        mech['rtol'] = float(rtol)
    if krylov_maxiter is not None:
        mech['nk_krylov_maxiter'] = int(krylov_maxiter)
    if load_predictor != 'deck':
        mech['load_predictor'] = load_predictor
    if max_cuts is not None:
        cut = t.setdefault('cutback', {})
        cut['enabled'] = int(max_cuts) > 0
        if int(max_cuts) > 0:
            cut['max_cuts'] = int(max_cuts)
        else:
            cut.pop('max_cuts', None)
            cut.pop('factor', None)
    return d


def fd_times(spec, n_steps, total=1.0):
    """Load times of the finite-difference probes: 'none', 'auto' (first, middle and last step) or
    comma-separated 1-based step numbers."""
    n = int(n_steps)
    if spec == 'none':
        steps = []
    elif spec == 'auto':
        steps = [1, max(1, n // 2), n]
    else:
        steps = [int(s) for s in spec.split(',') if s.strip()]
    bad = [s for s in steps if not 1 <= s <= n]
    if bad:
        raise ValueError(f'--fd-steps {bad} outside 1..{n}')
    return sorted({s * float(total) / n for s in steps})


class ScaledEndLoad:
    """Time-dependent updater of the end load: writes load_factor(t) times the full nodal values
    into the solver's nodal load vector. The values depend on t only, so a rolled-back step needs
    nothing restored."""

    def __init__(self, load, total):
        self.load = load
        self.base = load.vals.to_numpy().copy()
        self.total = float(total)
        self.factor = None

    def __call__(self, t):
        f = n10.load_factor(t, self.total)
        if f != self.factor:
            self.load.vals.from_numpy(np.ascontiguousarray(self.base * f))
            self.factor = f
        return f


def find_nodal_load(manager):
    """The solver's single nodal load vector (the object holding idx and vals)."""
    loads = [ld for ld in (manager.components.bc_context.loads or []) if hasattr(ld, 'vals') and hasattr(ld, 'idx')]
    if len(loads) != 1:
        raise RuntimeError(f'expected one nodal load vector, found {len(loads)}')
    return loads[0]


class Probe:
    """Per-step quantities at the converged state and the finite-difference check (module
    docstring). Installed on the strategy's _archive_state, which runs once a step is accepted and
    before its state is committed."""

    def __init__(self, manager, mesh, weights, info, path, fd_path, fd_at, eps, end_load, seed=0):
        import taichi as ti
        st = manager.strategy
        self.st = st
        self.op = manager.components.fe_operators['mechanical']
        self.sim = self.op.sim
        self.constraint = manager.components.bc_context.constraints
        n = int(len(mesh.coords))
        self.scratch = ti.Vector.field(3, dtype=ti.f64, shape=n)
        self.vfield = ti.Vector.field(3, dtype=ti.f64, shape=n)
        self.X = mesh.coords
        self.w = weights
        self.loaded = weights != 0.0
        self.root = mesh.nsets['root']
        tc = mesh.nsets.get('tip_centroid', ())
        self.tip_node = int(tc[0]) if len(tc) else None
        self.p_max = float(info['p_max_N'])
        self.lever = n10.RADIUS_MM * n10.ANGLE_RAD
        self.total = float(info['total_time'])
        self.end_load = end_load
        self.held = self.constraint.mask.to_numpy().astype(bool)
        self.fd_at, self.eps, self.seed = list(fd_at), list(eps), int(seed)
        self.fd_done = 0
        self.pending = None
        self.accepted = self.unconverged = 0
        self.last_step, self.last_time = -1, 0.0
        self.file = open(path, 'w', newline='')
        self.file.write(','.join(COLUMNS) + '\n')
        self._row(dict(step=-1, time_s=0.0, load_factor=0.0, pz_N=0.0, converged=True, iterations=0, substeps=0,
                       cuts=0, tip_node_uz_mm=0.0 if self.tip_node is not None else ''))
        self.fd_file = open(fd_path, 'w', newline='')
        self.fd_file.write(','.join(v02.FD_COLUMNS) + '\n')
        self.fd_file.flush()

    def _row(self, values):
        cells = []
        for c in COLUMNS:
            v = values.get(c, 0.0)
            cells.append(repr(float(v)) if isinstance(v, (float, np.floating)) else str(v))
        self.file.write(','.join(cells) + '\n')
        self.file.flush()

    def residual(self, u=None):
        """Internal minus external force (N, 3) at displacement u (the current one when None);
        sim.Force is kept."""
        sim = self.sim
        saved = sim.Force.to_numpy()
        try:
            if u is not None:
                sim.Displacement.from_numpy(np.ascontiguousarray(u))
            sim.dt = 1.0
            self.op.assemble_residual(sim.Displacement, sim, self.scratch)
            return self.scratch.to_numpy()
        finally:
            sim.Force.from_numpy(saved)

    def state(self, t):
        """Probe columns of the current (converged) state at load time t."""
        u = self.sim.Displacement.to_numpy()
        r = self.residual()
        x = self.X + u
        lam = n10.load_factor(t, self.total)
        P = lam * self.p_max
        f_load = np.zeros_like(x)
        f_load[:, 2] = P * self.w / self.w.sum()
        tip = n10.tip_centroid(x, self.w)
        utip = n10.tip_centroid(u, self.w)
        # At the root r = f_int (no load there): the force the clamp applies to the body.
        R_f, R_m = n10.resultants(x[self.root], r[self.root])
        P_f, P_m = n10.resultants(x[self.loaded], f_load[self.loaded])
        scale = abs(P) if P else 1.0
        return dict(time_s=float(t), load_factor=lam, pz_N=P, tip_x_mm=tip[0], tip_y_mm=tip[1], tip_z_mm=tip[2],
                    tip_ux_mm=utip[0], tip_uy_mm=utip[1], tip_uz_mm=utip[2],
                    tip_node_uz_mm=float(u[self.tip_node, 2]) if self.tip_node is not None else '',
                    reaction_x_N=R_f[0], reaction_y_N=R_f[1], reaction_z_N=R_f[2], reaction_mx_Nmm=R_m[0],
                    reaction_my_Nmm=R_m[1], reaction_mz_Nmm=R_m[2], load_mx_Nmm=P_m[0], load_my_Nmm=P_m[1],
                    load_mz_Nmm=P_m[2], force_balance_rel=float(np.linalg.norm(R_f + P_f)) / scale,
                    moment_balance_rel=float(np.linalg.norm(R_m + P_m)) / (scale * self.lever),
                    residual_free_N=float(np.linalg.norm(r[~self.held])))

    def fd_check(self, t, lam):
        """Finite-difference sweep at the current state; writes rows to fd_check.csv."""
        sim, op = self.sim, self.op
        u0 = sim.Displacement.to_numpy()
        free = ~self.held
        seed = self.seed + self.fd_done
        v = v02.fd_direction(free, seed)
        scale = float(np.abs(u0).max())
        try:
            sim.dt = 1.0
            op.update_operator(state=None, policy={'force': True})
            self.vfield.from_numpy(v)
            op.apply_A(self.vfield, sim, self.scratch)
            kv = self.scratch.to_numpy()
            rows = v02.fd_sweep(self.residual, u0, v, kv, self.eps, free, scale)
        finally:
            sim.Displacement.from_numpy(u0)
            self.residual()
            sim.dt = 1.0
            op.update_operator(state=None, policy={'force': True})
        self.fd_done += 1
        step = int(self.st._step_count)
        for r in rows:
            r.update(probe=self.fd_done, step=step, time_s=float(t), theta_rad=float(lam), scale_m=scale, seed=seed)
            # Columns the elastic check does not produce (the V02 plastic branch flags) stay empty.
            self.fd_file.write(','.join(repr(float(r[c])) if isinstance(r.get(c), float) else str(r.get(c, ''))
                                        for c in v02.FD_COLUMNS) + '\n')
        self.fd_file.flush()
        best = min(r['rel_error'] for r in rows)
        print(f'fd check at t = {t:g} (load factor {lam:g}): smallest relative K v error {best:.3e}', flush=True)

    def on_accept(self):
        t = float(self.st._step_end_time())
        values = self.state(t)
        if any(abs(t - s) <= 1e-9 * max(1.0, s) for s in self.fd_at):
            self.fd_check(t, values['load_factor'])
        self.pending = values

    def record(self, step, result):
        """Write the row of load step `step` from the last accepted sub-step."""
        values = self.pending if self.pending is not None else self.state(float(result.time))
        self.pending = None
        meta = getattr(result, 'metadata', None) or {}
        cut = meta.get('cutback', {}) if isinstance(meta, dict) else {}
        converged = bool(result.converged)
        self.accepted += 1
        self.unconverged += not converged
        self.last_step, self.last_time = int(step), float(result.time)
        values.update(step=int(step), converged=converged, iterations=int(result.iterations),
                      newton_residual=float(result.residual_norm), substeps=int(cut.get('substeps', 1)),
                      cuts=int(cut.get('cuts', 0)))
        self._row(values)
        print(f"step {step}: Pz {values['pz_N']:.6g} N, tip u = ({values['tip_ux_mm']:.5g}, "
              f"{values['tip_uy_mm']:.5g}, {values['tip_uz_mm']:.5g}) mm, {int(result.iterations)} Newton "
              f"iterations{'' if converged else ', NOT converged'}", flush=True)

    def install(self, stop_after=None, n_steps=None):
        st = self.st
        archive, advance = st._archive_state, st._advance_execution_step

        def archive_with_probe():
            self.on_accept()
            archive()

        def advance_and_record(step):
            if stop_after is not None and step >= stop_after:
                raise StopAfter(f'stopped as requested after {stop_after} of {n_steps} increments')
            result = advance(step)
            self.record(step, result)
            return result

        st._archive_state = archive_with_probe
        st._advance_execution_step = advance_and_record

    def close(self):
        self.file.close()
        self.fd_file.close()


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('--arc', type=int, default=16, help='elements along the arc (case: 16, 32, 64)')
    P.add_argument('--sec', type=int, default=2, help='elements across each side of the section')
    P.add_argument('--element', choices=list(mesh_n10.ELEMENTS), default='hex20')
    P.add_argument('--material', choices=MATERIALS, default='svk')
    P.add_argument('--steps', type=int, default=20, help='equal load steps (case: 20, 40, 80)')
    P.add_argument('--p-max', type=float, default=None, help='final end load in N (default: 3000)')
    P.add_argument('--linear-check', action='store_true',
                   help=f'small-load run: Pz max {LINEAR_CHECK_P:g} N in 2 steps unless --p-max / --steps are given')
    P.add_argument('--linear-solver', choices=['deck', 'direct', 'cg', 'minres', 'gmres'], default='deck')
    P.add_argument('--preconditioner', choices=['deck', 'none', 'diagonal', 'block_jacobi', 'hp_multigrid'],
                   default='deck')
    P.add_argument('--load-predictor', choices=['deck', 'tangent', 'none'], default='deck')
    P.add_argument('--rtol', type=float, default=None, help='Newton relative tolerance (default: deck)')
    P.add_argument('--krylov-maxiter', type=int, default=None, help='Krylov iterations per solve (default: deck)')
    P.add_argument('--max-cuts', type=int, default=None, help='cut-backs per step, 0 = none (default: deck)')
    P.add_argument('--fd-steps', default='none',
                   help="load steps of the finite-difference check: 'none', 'auto' or e.g. '1,10,20'")
    P.add_argument('--fd-seed', type=int, default=0, help='seed of the random probe directions')
    P.add_argument('--stop-after', type=int, default=None, help='stop after this many increments (partial run)')
    P.add_argument('--output-frequency', type=int, default=None,
                   help='write every n-th step (default: first and last step only)')
    P.add_argument('--backend', choices=['cpu', 'cuda'], default='cpu')
    P.add_argument('--dry-run', action='store_true', help='write and validate the run folder, do not run')
    P.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    a = P.parse_args(argv)
    steps_given = '--steps' in (argv if argv is not None else sys.argv[1:])
    n_steps = 2 if a.linear_check and not steps_given else a.steps
    p_max = a.p_max if a.p_max is not None else (LINEAR_CHECK_P if a.linear_check else n10.P_MAX)
    if a.arc < 1 or a.sec < 1 or n_steps < 1 or not p_max > 0:
        P.error('arc, sec and steps must be positive integers and p-max positive')
    if a.max_cuts is not None and a.max_cuts < 0:
        P.error('--max-cuts must be 0 or more')
    if a.stop_after is not None and not 1 <= a.stop_after < n_steps:
        P.error(f'--stop-after must be between 1 and {n_steps - 1}')
    try:
        fd_at = fd_times(a.fd_steps, n_steps)
    except ValueError as e:
        P.error(str(e))

    import yaml
    from tifem.Sim_managers.config.loader import ConfigLoader

    root = a.root.resolve()
    spec = yaml.safe_load((root / 'cases' / f'{CASE}.yaml').read_text())
    eps = [float(e) for e in spec['parameters'].get('epsilon_relative', [1e-3, 1e-4, 1e-5, 1e-6, 1e-7])]
    d = yaml.safe_load((root / 'inputs' / f'{CASE}.yaml').read_text())
    mesh = mesh_n10.build(a.arc, a.sec, a.element)
    weights = mesh_n10.tip_weights(mesh)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run = root / 'runs' / CASE / (a.backend + '-' + stamp)
    mesh_file = run / 'mesh' / f'{CASE}_a{a.arc}_s{a.sec}_{a.element}.inp'
    try:
        configure(d, mesh_file, a.element, a.material, p_max, weights, mesh, n_steps, a.linear_solver,
                  a.preconditioner, a.rtol, a.krylov_maxiter, a.max_cuts, a.load_predictor)
    except ValueError as e:
        P.error(str(e))
    freq = a.output_frequency if a.output_frequency else max(1, n_steps - 1)
    d['output'].update(directory=str(run / 'results'), format='npz', frequency=int(freq))
    diag_csv = run / 'solver_iterations.csv'
    d.setdefault('debug', {})['solver_iteration_csv'] = str(diag_csv)
    ConfigLoader.from_dict(d)
    run.mkdir(parents=True, exist_ok=False)
    mesh_n10.write_inp(mesh_file, mesh, f'N10 curved cantilever arc {a.arc} section {a.sec} {a.element}',
                       extra_nsets=load_sets(mesh, weights))
    (run / 'resolved.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    mech = d['solver']['mechanical']
    solver = {k: mech.get(k) for k in ('linear_solver', 'preconditioner', 'rtol', 'atol', 'maxiter', 'line_search',
                                       'nk_eta_choice', 'nk_krylov_maxiter', 'load_predictor')}
    info = dict(case=CASE, n_arc=a.arc, n_sec=a.sec, element=a.element, material=a.material,
                radius_mm=n10.RADIUS_MM, angle_rad=n10.ANGLE_RAD, side_mm=n10.SIDE_MM, p_max_N=p_max,
                linear_check=bool(a.linear_check), n_steps=n_steps, total_time=float(d['solver']['time']['total']),
                stop_after=a.stop_after, backend=a.backend, nodes=int(len(mesh.coords)),
                elements=int(len(mesh.conn)), dofs=3 * int(len(mesh.coords)),
                loaded_nodes=int(np.count_nonzero(weights)), tip_area_mm2=float(weights.sum()), fd_times=fd_at,
                fd_eps_relative=eps, fd_seed=a.fd_seed, solver=solver, cutback=d['solver']['time'].get('cutback'),
                mesh_file=str(mesh_file), versions=_versions())
    (run / 'run_info.json').write_text(json.dumps(info, indent=2) + '\n')
    print('Run path', run, flush=True)
    print(f"{info['nodes']} nodes, {info['elements']} {a.element}, {a.material}, Pz max {p_max:g} N in {n_steps} "
          f"steps; {mech['linear_solver']} + {mech['preconditioner']}, rtol {float(mech['rtol']):g}", flush=True)
    if a.dry_run:
        return 0

    import taichi as ti
    from tifem.Sim_managers.unified_manager import UnifiedSimManager
    ti.init(arch=getattr(ti, a.backend), default_fp=ti.f64, enable_fallback=False)
    t0 = time.time()
    t_run = None
    probe = None
    status, code, message = 'completed', 0, f'all {n_steps} increments accepted'
    try:
        manager = UnifiedSimManager(config=ConfigLoader.load(run / 'resolved.yaml'))
        problem = check_order(manager.position.to_numpy(), mesh)
        if problem:
            raise RuntimeError(problem + '; node sets cannot be mapped')
        end_load = ScaledEndLoad(find_nodal_load(manager), info['total_time'])
        end_load(0.0)
        manager.components.time_bcs.append(end_load)
        probe = Probe(manager, mesh, weights, info, run / 'probes.csv', run / 'fd_check.csv', fd_at, eps, end_load,
                      a.fd_seed)
        probe.install(a.stop_after, n_steps)
        info.update(strategy=type(manager.strategy).__name__, mechanical_operator=type(probe.op).__name__)
        (run / 'run_info.json').write_text(json.dumps(info, indent=2) + '\n')
        t_run = time.time()
        manager.run()
    except BaseException as e:  # noqa: B036 (an interrupt also gets a status file)
        status, code, message = classify_stop(e)
        if status == 'error':
            traceback.print_exc()
    finally:
        accepted = probe.accepted if probe is not None else 0
        if probe is not None:
            probe.close()
        wall = time.time() - t0
        doc = dict(status=status, exit_code=code, message=message, accepted_increments=accepted, n_steps=n_steps,
                   stop_after=a.stop_after, last_step=probe.last_step if probe is not None else -1,
                   last_time_s=probe.last_time if probe is not None else 0.0,
                   unconverged_kept=probe.unconverged if probe is not None else 0,
                   fd_probes=probe.fd_done if probe is not None else 0, wall_s=wall,
                   setup_s=(t_run - t0) if t_run is not None else wall,
                   s_per_increment=(time.time() - t_run) / accepted if accepted and t_run is not None else None,
                   solver=solver, solver_iterations_csv=str(diag_csv))
        (run / 'run_status.json').write_text(json.dumps(doc, indent=2) + '\n')
        if code:
            print(f'N10 run stopped ({status}) after {accepted} accepted increments: {message}', file=sys.stderr,
                  flush=True)
        else:
            print(f'status {status}: {message}; {accepted} increments in {wall:.0f} s', flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main())
