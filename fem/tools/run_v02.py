"""Run V02, finite torsion of a solid cylinder at fixed length, for one study variant.

Two branches share this driver. --branch neo_hookean (deck inputs/V02.yaml): the nearly
incompressible neo-Hookean solid; the variant adds the bulk modulus as kappa / mu.
--branch plastic (deck inputs/V02_plastic.yaml): the J2 power-law card of NumerixWeave demo 10 on
the corotational TL route; the variant adds the TL tangent (--tangent symmetric, exact or
consistent; the deck's GMRES and multigrid preconditioner are kept for all three unless changed on
the command line, so the tangents are compared with the same Krylov method and preconditioning).
Both take the refinement level of tools/mesh_v02.py, the element (hex8, fully
integrated, or hex20 with the solver's 2x2x2 rule) and the number of load steps per leg of the
theta path 0 -> 1 -> 0 -> -1 rad (one unit of load time per leg); on the plastic branch the
second leg reverses the twist and the third yields the bar in reverse. The driver writes the
mesh, the run folder runs/V02/<backend>-<utc stamp>/ (resolved.yaml, mesh/, results/ in npz,
run_info.json), runs the solver and records what the solver does not write.

Rotated end: the deck holds x, y and z of every node of rotated_end. Before each solver step the
driver's updater, added to the solver's time-dependent boundary updaters, writes
u = (Rot(theta(t_end)) - I) X into the held x and y values of those nodes (u_z stays 0), with
theta(t_end) of the end of the attempted step, a cut-back sub-step included. The prescribed values
are exact rotations at every step end, to round-off; nothing is interpolated between nodes or
times.

probes.csv, one row per load step at the converged state (step -1 is the unloaded start):
  time_s, leg, theta_rad, twist_per_m  load time, leg of the path, angle, theta / L
  torque_Nm, axial_N                   resultants of the reactions on rotated_end with the
                                       current lever arms (vvlib.v02.end_resultants)
  torque_fixed_Nm, axial_fixed_N       the same on fixed_end
  torque_ref_Nm, axial_ref_N           neo-Hookean: pi mu R^4 k / 2 and -pi mu R^4 k^2 / 4;
                                       plastic: the small-strain elastic-plastic torque of the
                                       path (vvlib.v02.small_strain_torque_path) and 0
  bc_error_m                           largest |u - (Rot(theta) - I) X| on rotated_end
  residual_free_N, reaction_norm_N     2-norm of the internal force over the free and over the
                                       held degrees of freedom
  radial_mid_rel                       mean (r - R) / R of the side nodes at z = L / 2
  converged, iterations, newton_residual, substeps, cuts
                                       the solver's step result and cut-back counts
  peeq_max                             largest equivalent plastic strain (0 without plasticity)
fd_check.csv: the finite-difference tangent check (vvlib.v02.fd_sweep) at the load steps chosen
with --fd-steps, done at the converged state before the solver commits it. K v comes from the
mechanical operator the Newton solve uses (update_operator at the state, then apply_A, the
tangent action of its Krylov solves); the residual from the same operator's assemble_residual.
Every probe sets the displacement from the stored state; the residual reads the committed
start-of-step state (Displacement0, Stress0, PEEQ0), which no probe writes. The state, the
residual and the tangent are restored afterwards; state_restored is 1 when the residual at the
stored state and the committed fields are bitwise the same after the sweep as before it.
branch_flips counts the Gauss points that are plastic at one probe of a pair and elastic at the
other (a centred difference across a yield transition).
run_status.json: how the run ended (completed, stopped_after, cutback_budget_exhausted,
step_failed, interrupted, error), accepted increments, wall and per-increment time. Exit code 0
for completed and stopped_after, 2 for a step the solver could not solve, 1 for other errors.

Solver options: --linear-solver, --preconditioner, --rtol, --krylov-maxiter and --load-predictor
replace the deck's keys of solver.mechanical (--preconditioner diagonal --linear-solver gmres
--mechanical-option line_search=armijo on the plastic branch gives the solver block of the first
plastic runs). --mechanical-option KEY=VALUE (repeatable) sets any other key of solver.mechanical; a dotted key reaches a nested block (hp_multigrid.<option>, which
needs the hp_multigrid preconditioner). Values are read as int, float, true / false or text. The
solver's ConfigLoader checks the result before the run folder is written, so a key or value the
solver does not accept stops the run there.
run_info.json records the whole solver.mechanical block and its sha256 (vvlib.v02.solver_digest);
tools/compare_v02.py warns when runs that differ in the tangent differ in it too. The tangent flag
touches physics.mechanics.tl_tangent only. tools/solver_v02.py reads solver_iterations.csv and
tells whether the Newton iterations are limited by the inner solves.

Units: m, N, N m, Pa; time is the load pseudo-time.

Examples (cheapest first):
  python tools/run_v02.py --level 1 --kappa-ratio 100 --steps-per-leg 20
  python tools/run_v02.py --level 2 --kappa-ratio 1000 --steps-per-leg 40 --backend cuda
  python tools/run_v02.py --level 2 --element hex20 --kappa-ratio 10000 --preconditioner hp_multigrid
  python tools/run_v02.py --branch plastic --level 1 --steps-per-leg 20 --tangent consistent
  python tools/run_v02.py --branch plastic --level 1 --steps-per-leg 20 --preconditioner diagonal --linear-solver gmres \
      --mechanical-option line_search=armijo
  python tools/run_v02.py --branch plastic --level 1 --mechanical-option hp_multigrid.<option>=<value>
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
import mesh_v02  # noqa: E402
from vvlib import v02  # noqa: E402

CASE = 'V02'
COLUMNS = v02.PROBE_COLUMNS


class StopAfter(Exception):
    """Ends a run after the requested number of load increments."""


def classify_stop(exc):
    """(status, exit code, message) for the exception that ended the run."""
    name = type(exc).__name__
    if isinstance(exc, StopAfter):
        return 'stopped_after', 0, str(exc)
    if name == 'CutbackBudgetExhausted':
        return 'cutback_budget_exhausted', 2, str(exc)
    if isinstance(exc, RuntimeError) and str(exc).startswith('Implicit step failed'):
        return 'step_failed', 2, str(exc)
    if isinstance(exc, KeyboardInterrupt):
        return 'interrupted', 130, 'interrupted'
    return 'error', 1, f'{name}: {exc}'


# Keys of solver.mechanical that have their own driver flag; --mechanical-option refuses them.
FLAG_KEYS = {'linear_solver': '--linear-solver', 'preconditioner': '--preconditioner', 'rtol': '--rtol',
             'nk_krylov_maxiter': '--krylov-maxiter', 'load_predictor': '--load-predictor'}


def _scalar(text):
    """int, float, bool (true / false) or the stripped text, in that order of trial."""
    s = text.strip()
    for kind in (int, float):
        try:
            return kind(s)
        except ValueError:
            pass
    low = s.lower()
    if low in ('true', 'false'):
        return low == 'true'
    return s


def parse_option(text):
    """(dotted key, value) of a --mechanical-option KEY=VALUE. ValueError for a malformed option or
    for a key that has its own flag (FLAG_KEYS)."""
    key, sep, raw = str(text).partition('=')
    key = key.strip()
    if not sep or not key or not raw.strip() or any(not p.strip() for p in key.split('.')):
        raise ValueError(f'{text!r} is not KEY=VALUE')
    top = key.split('.')[0]
    if top in FLAG_KEYS:
        raise ValueError(f'set {top} with {FLAG_KEYS[top]}')
    return key, _scalar(raw)


def _option_arg(text):
    try:
        return parse_option(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _set_option(block, key, value):
    """Set the dotted `key` in the dict `block`, creating nested blocks on the way."""
    *parents, leaf = key.split('.')
    node = block
    for p in parents:
        child = node.setdefault(p, {})
        if not isinstance(child, dict):
            raise ValueError(f'{key}: {p} is not a block')
        node = child
    node[leaf] = value


def configure(d, mesh_file, element, kappa_ratio, steps_per_leg, legs, linear_solver='deck',
              preconditioner='deck', rtol=None, krylov_maxiter=None, max_cuts=None, load_predictor='deck',
              tangent='deck', mechanical_options=()):
    """Apply the study variant and solver options to the deck dict `d` in place; return it.

    On a HyperElastic card the shear modulus stays at the deck value and kappa = kappa_ratio mu
    (kappa_ratio None keeps the deck's kappa); a deck without one refuses a kappa_ratio
    (ValueError). The load time is `legs` units with steps_per_leg steps each. hex20 drops
    mesh.integration (the solver then uses the 2x2x2 rule). preconditioner hp_multigrid adds an
    empty options block (solver defaults) unless options are given. tangent sets
    physics.mechanics.tl_tangent and nothing else. mechanical_options is a sequence of (dotted key,
    value) pairs (parse_option) set in solver.mechanical after the flags; hp_multigrid.* options
    without the hp_multigrid preconditioner raise ValueError, and another preconditioner drops
    the deck's hp_multigrid block."""
    d['mesh']['file'] = str(mesh_file)
    d['mesh']['element_type'] = element
    if element == 'hex20':
        d['mesh'].pop('integration', None)
    cards = [m for m in d['materials'] if m.get('HyperElastic')]
    if kappa_ratio is not None:
        if not cards:
            raise ValueError('kappa_ratio applies to a HyperElastic card only')
        card = cards[0]['HyperElastic']
        card['kappa'] = float(kappa_ratio) * float(card['mu'])
    if tangent != 'deck':
        d['physics']['mechanics']['tl_tangent'] = tangent
    t = d['solver']['time']
    n = int(steps_per_leg) * int(legs)
    t['total'] = float(legs) * v02.LEG_TIME
    t['n_steps'] = n
    t['dt'] = t['total'] / n
    mech = d['solver']['mechanical']
    if linear_solver != 'deck':
        mech['linear_solver'] = linear_solver
    if preconditioner != 'deck':
        mech['preconditioner'] = preconditioner
    if rtol is not None:
        mech['rtol'] = float(rtol)
    if krylov_maxiter is not None:
        mech['nk_krylov_maxiter'] = int(krylov_maxiter)
    if load_predictor != 'deck':
        mech['load_predictor'] = load_predictor
    multigrid_options = False
    for key, value in mechanical_options:
        top = key.split('.')[0]
        if top in FLAG_KEYS:
            raise ValueError(f'set {top} with {FLAG_KEYS[top]}')
        _set_option(mech, key, value)
        multigrid_options |= top == 'hp_multigrid'
    if mech.get('preconditioner') == 'hp_multigrid':
        mech.setdefault('hp_multigrid', {})
    elif multigrid_options:
        raise ValueError('hp_multigrid options need --preconditioner hp_multigrid')
    else:
        mech.pop('hp_multigrid', None)
    if max_cuts is not None:
        cut = t.setdefault('cutback', {})
        cut['enabled'] = int(max_cuts) > 0
        if int(max_cuts) > 0:
            cut['max_cuts'] = int(max_cuts)
        else:
            cut.pop('max_cuts', None)
            cut.pop('factor', None)
    return d


def fd_times(spec, steps_per_leg, legs):
    """Load times of the finite-difference probes for --fd-steps `spec`: 'none', 'auto' (first
    step, end of leg 1, middle of leg 2, end of the last leg) or comma-separated 1-based load
    step numbers (step n ends at n / steps_per_leg)."""
    n = int(steps_per_leg) * int(legs)
    if spec == 'none':
        steps = []
    elif spec == 'auto':
        steps = [1, steps_per_leg, steps_per_leg + steps_per_leg // 2, n]
    else:
        steps = [int(s) for s in spec.split(',') if s.strip()]
    bad = [s for s in steps if not 1 <= s <= n]
    if bad:
        raise ValueError(f'--fd-steps {bad} outside 1..{n}')
    return sorted({s * v02.LEG_TIME / steps_per_leg for s in steps})


def check_order(position, mesh):
    """Problem text when the solver's node coordinates differ from the mesh rows, else ''."""
    pos = np.asarray(position, dtype=float)
    if pos.shape != mesh.coords.shape:
        return f'solver holds {pos.shape[0]} nodes, the mesh {len(mesh.coords)}'
    worst = float(np.abs(pos - mesh.coords).max())
    if worst > 1e-12 * float(np.ptp(mesh.coords, axis=0).max()):
        return f'solver node coordinates differ from the mesh rows by up to {worst:.3g} m'
    return ''


class RotatingEnd:
    """Time-dependent boundary updater for the rotated end.

    Called by the strategy with the end time of each attempted step; writes the x and y values of
    u = (Rot(theta(t)) - I) X into the displacement constraint at the nodes `rows` (reference
    coordinates X, m). The deck must hold those components. The values sit in `_vals_field`, the
    attribute the strategy saves and restores with a rolled-back step."""

    def __init__(self, constraint, rows, X, path):
        import taichi as ti
        from tifem.Sim_managers.factories._bc_kernels import write_dirichlet_pairs
        self._write = write_dirichlet_pairs
        self.constraint = constraint
        self.rows = np.asarray(rows, dtype=np.int64)
        self.X = np.asarray(X, dtype=float)
        self.path = tuple(float(v) for v in path)
        mask = constraint.mask.to_numpy().astype(bool)
        if not mask[self.rows][:, :2].all():
            raise RuntimeError('the deck does not hold x and y on every node of rotated_end')
        n = 2 * len(self.rows)
        self._n = n
        self._node_idx = ti.field(ti.i32, shape=(n,))
        self._comp_idx = ti.field(ti.i32, shape=(n,))
        self._vals_field = ti.field(ti.f64, shape=(n,))
        self._node_idx.from_numpy(np.repeat(self.rows, 2).astype(np.int32))
        self._comp_idx.from_numpy(np.tile(np.array([0, 1], dtype=np.int32), len(self.rows)))
        self.theta = 0.0

    def values(self, t):
        """(theta, (n, 2) prescribed x and y displacement) at load time t."""
        theta = v02.theta_path(t, self.path)
        return theta, v02.rotation_displacement(self.X, theta)[:, :2]

    def __call__(self, t):
        theta, u = self.values(t)
        self._vals_field.from_numpy(u.reshape(-1))
        self._write(self.constraint.xD, self._node_idx, self._comp_idx, self._vals_field, self._n)
        self.theta = theta
        return theta


class Probe:
    """Per-step quantities at the converged state and the finite-difference check (module
    docstring). Installed on the strategy's _archive_state, which runs once a step is accepted
    and before its state is committed."""

    def __init__(self, manager, mesh, info, path, fd_path, fd_at, eps, seed=0):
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
        self.rot = mesh.nsets['rotated_end']
        self.fix = mesh.nsets['fixed_end']
        self.mid = mesh.nsets['mid_side']
        self.R, self.L = info['radius_m'], info['length_m']
        self.path = tuple(info['theta_path_rad'])
        self.legs = len(self.path) - 1
        self.branch = info.get('branch', 'neo_hookean')
        self.mu = info.get('mu_Pa')
        self.mat = info.get('material')
        self._ref_grid = {}
        if self.branch == 'plastic':
            # Small-strain reference at every load step end, in one pass over the path.
            spl, n = int(info['steps_per_leg']), int(info['n_steps'])
            grid = [(s + 1) * v02.LEG_TIME / spl for s in range(n)]
            self._ref_grid = dict(zip((round(t, 12) for t in grid),
                                      v02.small_strain_torque_path(grid, self.path, self.R, self.L, **self.mat)))
        self.has_peeq = hasattr(self.sim, 'PEEQ') and hasattr(self.sim, 'PEEQ0')
        self.held = self.constraint.mask.to_numpy().astype(bool)
        self.fd_at, self.eps, self.seed = list(fd_at), list(eps), int(seed)
        self.fd_done = 0
        self.fd_path = fd_path
        self.pending = None
        self.accepted = self.unconverged = 0
        self.last_step, self.last_time = -1, 0.0
        self.file = open(path, 'w', newline='')
        self._row(dict(step=-1, time_s=0.0, leg=0, theta_rad=0.0, twist_per_m=0.0, converged=True, iterations=0,
                       substeps=0, cuts=0), header=True)
        self.fd_file = open(fd_path, 'w', newline='')
        self.fd_file.write(','.join(v02.FD_COLUMNS) + '\n')
        self.fd_file.flush()

    def _row(self, values, header=False):
        if header:
            self.file.write(','.join(COLUMNS) + '\n')
        cells = []
        for c in COLUMNS:
            v = values.get(c, 0.0)
            cells.append(repr(float(v)) if isinstance(v, (float, np.floating)) else str(v))
        self.file.write(','.join(cells) + '\n')
        self.file.flush()

    def residual(self, u=None):
        """Internal force (N, 3) at displacement u (the current one when None); sim.Force is kept."""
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

    def references(self, t, k):
        """(torque, axial force) references of the branch at load time t, twist k."""
        if self.branch != 'plastic':
            return v02.reference_torque(self.mu, self.R, k), v02.reference_axial(self.mu, self.R, k)
        T = self._ref_grid.get(round(t, 12))
        if T is None:
            T = v02.small_strain_torque_path([t], self.path, self.R, self.L, **self.mat)[0]
        return T, 0.0

    def plastic_mask(self):
        """Gauss points that flowed in the last residual evaluation (PEEQ above the committed PEEQ0)."""
        return self.sim.PEEQ.to_numpy() > self.sim.PEEQ0.to_numpy()

    def committed(self):
        """Copies of the committed start-of-step fields the residual reads."""
        names = [n for n in ('Displacement0', 'Stress0', 'PEEQ0', 'El_Temp0') if hasattr(self.sim, n)]
        return {n: getattr(self.sim, n).to_numpy() for n in names}

    def state(self, t):
        """Probe columns of the current (converged) state at load time t."""
        u = self.sim.Displacement.to_numpy()
        f = self.residual()
        x = self.X + u
        theta = v02.theta_path(t, self.path)
        k = theta / self.L
        T, N = v02.end_resultants(x[self.rot], f[self.rot])
        Tf, Nf = v02.end_resultants(x[self.fix], f[self.fix])
        bc = float(np.abs(u[self.rot] - v02.rotation_displacement(self.X[self.rot], theta)).max())
        r = np.hypot(x[self.mid, 0], x[self.mid, 1])
        T_ref, N_ref = self.references(t, k)
        peeq = float(self.sim.PEEQ.to_numpy().max()) if self.has_peeq else 0.0
        return dict(time_s=float(t), leg=v02.leg_of(t, self.legs), theta_rad=theta, twist_per_m=k, torque_Nm=T,
                    axial_N=N, torque_fixed_Nm=Tf, axial_fixed_N=Nf, torque_ref_Nm=T_ref, axial_ref_N=N_ref,
                    bc_error_m=bc, residual_free_N=float(np.linalg.norm(f[~self.held])),
                    reaction_norm_N=float(np.linalg.norm(f[self.held])),
                    radial_mid_rel=float(np.mean(r / self.R - 1.0)), peeq_max=peeq)

    def fd_check(self, t, theta):
        """Finite-difference sweep at the current state; writes rows to fd_check.csv."""
        sim, op = self.sim, self.op
        u0 = sim.Displacement.to_numpy()
        free = ~self.held
        seed = self.seed + self.fd_done
        v = v02.fd_direction(free, seed)
        scale = float(np.abs(u0).max())
        before = self.committed()
        r_before = self.residual(u0)
        branch = self.plastic_mask if self.has_peeq else None
        try:
            sim.dt = 1.0
            op.update_operator(state=None, policy={'force': True})
            self.vfield.from_numpy(v)
            op.apply_A(self.vfield, sim, self.scratch)
            kv = self.scratch.to_numpy()
            rows = v02.fd_sweep(self.residual, u0, v, kv, self.eps, free, scale, branch)
        finally:
            sim.Displacement.from_numpy(u0)
            r_after = self.residual()
            sim.dt = 1.0
            op.update_operator(state=None, policy={'force': True})
        after = self.committed()
        restored = int(np.array_equal(r_before, r_after) and before.keys() == after.keys()
                       and all(np.array_equal(before[n], after[n]) for n in before))
        for r in rows:
            r['state_restored'] = restored
        self.fd_done += 1
        step = int(self.st._step_count)
        for r in rows:
            r.update(probe=self.fd_done, step=step, time_s=float(t), theta_rad=float(theta), scale_m=scale, seed=seed)
            self.fd_file.write(','.join(repr(float(r[c])) if isinstance(r[c], float) else str(r[c])
                                        for c in v02.FD_COLUMNS) + '\n')
        self.fd_file.flush()
        smooth = [r['rel_error'] for r in rows if r['branch_flips'] == 0]
        best = min(smooth) if smooth else float('nan')
        flips = sum(r['branch_flips'] > 0 for r in rows)
        print(f'fd check at t = {t:g} (theta {theta:g} rad): smallest relative K v error {best:.3e}'
              + (f' ({flips} steps across a yield transition left out)' if flips else '')
              + ('' if restored else '; committed state NOT restored'), flush=True)

    def on_accept(self):
        t = float(self.st._step_end_time())
        values = self.state(t)
        if any(abs(t - s) <= 1e-9 * max(1.0, s) for s in self.fd_at):
            self.fd_check(t, values['theta_rad'])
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
    P.add_argument('--branch', choices=sorted(v02.BRANCHES), default='neo_hookean',
                   help='neo_hookean (inputs/V02.yaml) or plastic (inputs/V02_plastic.yaml)')
    P.add_argument('--level', type=int, default=1, help='mesh refinement level (tools/mesh_v02.py)')
    P.add_argument('--element', choices=['hex8', 'hex20'], default='hex8')
    P.add_argument('--kappa-ratio', type=float, default=None,
                   help='kappa / mu, neo-Hookean branch only (case: 100, 1000, 10000; default 1000)')
    P.add_argument('--tangent', choices=('deck',) + v02.TANGENTS, default='deck',
                   help='physics.mechanics.tl_tangent (plastic deck: consistent)')
    P.add_argument('--steps-per-leg', type=int, default=40, help='load steps per leg (case: 20, 40, 80)')
    P.add_argument('--linear-solver', choices=['deck', 'cg', 'minres', 'gmres', 'fgmres', 'gmres_fused'],
                   default='deck')
    P.add_argument('--preconditioner', choices=['deck', 'diagonal', 'block_jacobi', 'hp_multigrid'],
                   default='deck')
    P.add_argument('--load-predictor', choices=['deck', 'tangent', 'none'], default='deck')
    P.add_argument('--rtol', type=float, default=None, help='Newton relative tolerance (default: deck)')
    P.add_argument('--krylov-maxiter', type=int, default=None, help='Krylov iterations per solve (default: deck)')
    P.add_argument('--mechanical-option', type=_option_arg, action='append', default=[], metavar='KEY=VALUE',
                   help='set another key of solver.mechanical (repeatable; dotted keys for nested blocks)')
    P.add_argument('--max-cuts', type=int, default=None, help='cut-backs per step, 0 = none (default: deck)')
    P.add_argument('--fd-steps', default='auto',
                   help="load steps of the finite-difference check: 'auto', 'none' or e.g. '1,40,120'")
    P.add_argument('--fd-seed', type=int, default=0, help='seed of the random probe directions')
    P.add_argument('--stop-after', type=int, default=None,
                   help='stop after this many increments (partial run, for timing)')
    P.add_argument('--output-frequency', type=int, default=None,
                   help='write every n-th step (default: first and last step only)')
    P.add_argument('--print-diagnostics', action='store_true',
                   help="print the solver's per-iteration diagnostics (debug.print_solver_diagnostics)")
    P.add_argument('--backend', choices=['cpu', 'cuda'], default='cpu')
    P.add_argument('--dry-run', action='store_true', help='write and validate the run folder, do not run')
    P.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    a = P.parse_args(argv)
    if a.branch == 'neo_hookean' and a.kappa_ratio is None:
        a.kappa_ratio = 1000.0
    if a.branch == 'plastic' and a.kappa_ratio is not None:
        P.error('--kappa-ratio applies to the neo-Hookean branch only')
    if a.level < 1 or a.steps_per_leg < 1 or (a.kappa_ratio is not None and not a.kappa_ratio > 0):
        P.error('level and steps-per-leg must be positive integers and kappa-ratio positive')
    if a.max_cuts is not None and a.max_cuts < 0:
        P.error('--max-cuts must be 0 or more')

    import yaml
    from tifem.Sim_managers.config.loader import ConfigLoader

    root = a.root.resolve()
    spec = yaml.safe_load((root / 'cases' / f'{CASE}.yaml').read_text())
    par = spec['parameters']
    R, L = float(par['radius_m']), float(par['length_m'])
    path = [float(v) for v in par['theta_rad']]
    legs = len(path) - 1
    n_steps = legs * a.steps_per_leg
    if a.stop_after is not None and not 1 <= a.stop_after < n_steps:
        P.error(f'--stop-after must be between 1 and {n_steps - 1}')
    try:
        fd_at = fd_times(a.fd_steps, a.steps_per_leg, legs)
    except ValueError as e:
        P.error(str(e))
    deck_name = v02.BRANCHES[a.branch]
    d = yaml.safe_load((root / 'inputs' / f'{deck_name}.yaml').read_text())
    mesh = mesh_v02.build(a.level, a.element, R, L)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run = root / 'runs' / CASE / (a.backend + '-' + stamp)
    mesh_file = run / 'mesh' / f'{deck_name}_L{a.level}_{a.element}.inp'
    try:
        configure(d, mesh_file, a.element, a.kappa_ratio, a.steps_per_leg, legs, a.linear_solver,
                  a.preconditioner, a.rtol, a.krylov_maxiter, a.max_cuts, a.load_predictor, a.tangent,
                  a.mechanical_option)
    except ValueError as e:
        P.error(str(e))
    freq = a.output_frequency if a.output_frequency else max(1, n_steps - 1)
    d['output'].update(directory=str(run / 'results'), format='npz', frequency=int(freq))
    diag_csv = run / 'solver_iterations.csv'
    d.setdefault('debug', {})['solver_iteration_csv'] = str(diag_csv)
    if a.print_diagnostics:
        d['debug']['print_solver_diagnostics'] = True
    ConfigLoader.from_dict(d)
    run.mkdir(parents=True, exist_ok=False)
    mesh_v02.write_inp(mesh_file, mesh, f'V02 solid cylinder level {a.level} {a.element}')
    (run / 'resolved.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    mech = d['solver']['mechanical']
    solver = {k: mech.get(k) for k in ('linear_solver', 'preconditioner', 'rtol', 'atol', 'maxiter', 'line_search',
                                       'nk_eta_choice', 'nk_eta_constant', 'nk_krylov_maxiter', 'nk_krylov_restart',
                                       'load_predictor')}
    tangent = v02.tangent_of(d)
    if a.branch == 'neo_hookean':
        card = next(m for m in d['materials'] if m.get('HyperElastic'))['HyperElastic']
        mat = dict(mu_Pa=float(card['mu']), kappa_Pa=float(card['kappa']), kappa_over_mu=a.kappa_ratio)
    else:
        mat = dict(material=v02.plastic_material(d))
    info = dict(case=CASE, branch=a.branch, deck=f'inputs/{deck_name}.yaml', tangent=tangent, level=a.level,
                element=a.element, radius_m=R, length_m=L, **mat, steps_per_leg=a.steps_per_leg,
                n_steps=n_steps, theta_path_rad=path, stop_after=a.stop_after, backend=a.backend,
                nodes=int(len(mesh.coords)), elements=int(len(mesh.conn)), dofs=3 * int(len(mesh.coords)),
                fd_times=fd_at, fd_eps_relative=[float(e) for e in par['epsilon_relative']], fd_seed=a.fd_seed,
                solver=solver, mechanical_solver=mech, mechanical_solver_sha256=v02.solver_digest(mech),
                cutback=d['solver']['time'].get('cutback'), mesh_file=str(mesh_file), versions=_versions())
    (run / 'run_info.json').write_text(json.dumps(info, indent=2) + '\n')
    print('Run path', run, flush=True)
    material = f'kappa/mu {a.kappa_ratio:g}' if a.branch == 'neo_hookean' else 'Demo 10 power-law J2'
    restart = mech.get('nk_krylov_restart')
    print(f"{info['nodes']} nodes, {info['elements']} {a.element}, {material}, tl_tangent {tangent}, {n_steps} steps; "
          f"{mech['linear_solver']} + {mech['preconditioner']}, rtol {float(mech['rtol']):g}, Krylov cap "
          f"{mech.get('nk_krylov_maxiter')}" + (f', restart {restart}' if restart is not None else '')
          + f"; solver settings {info['mechanical_solver_sha256'][:12]}", flush=True)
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
        constraint = manager.components.bc_context.constraints
        rows = mesh.nsets['rotated_end']
        manager.components.time_bcs.append(RotatingEnd(constraint, rows, mesh.coords[rows], path))
        probe = Probe(manager, mesh, info, run / 'probes.csv', run / 'fd_check.csv', fd_at, info['fd_eps_relative'],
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
            print(f'V02 run stopped ({status}) after {accepted} accepted increments: {message}', file=sys.stderr,
                  flush=True)
        else:
            print(f'status {status}: {message}; {accepted} increments in {wall:.0f} s', flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main())
