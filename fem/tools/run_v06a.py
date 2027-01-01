"""Run V06a, the mode I double cantilever beam with a cohesive interface, for one study variant.

The variant is the element size dx along x, the number of load increments and the interface
penalty stiffness K (K_n = K_s = K, Pa/m). The driver writes the mesh with mesh_v06a, the run
folder runs/V06a/<backend>-<utc stamp>/ (resolved.yaml, mesh/, results/ in npz, run_info.json),
runs the solver and records after every accepted load step what the solver does not write:

probes.csv, one row per load step; step -1 is the unloaded start, step n is written to
results/step_<n> when the output frequency selects it. The path integrals (W_ext_J, W_coh_J and
the per-point work) are advanced at every accepted solver step, including the sub-steps of a
cut-back; a row holds the state at the end of its load step. Quantities of the modelled half width:
  time_s, opening_m            pseudo-time; mean u_z on upper_line minus mean u_z on lower_line
  P_upper_N, P_lower_N         z internal force summed over upper_line, lower_line (reactions)
  Rx_upper_N, Rx_lower_N       x internal force summed over the same lines
  residual_free_N              2-norm of the internal force over the free DOFs
  W_ext_J                      trapezoidal sum of internal force times displacement increment
                               over the constrained DOFs (external work)
  E_bulk_J                     1/2 u . f_bulk, elastic energy of the arms (linear, small strain)
  E_coh_J                      1/2 u . f_coh, energy held by the interface; exact when unloading
                               of the law is secant to the origin
  W_coh_J                      trapezoidal sum of f_coh . du (work done on the interface)
  D_local_J                    sum over cohesive points of (trapezoidal integral of traction
                               times relative separation, minus 1/2 traction . separation)
  D_full_J                     the same quantity summed over fully separated points only
  A_full_m2                    reference area of the fully separated points (damage >= 1 - 1e-9;
                               with secant damage of the bilinear law a looser threshold such as
                               0.999 would count points still carrying traction)
  A_eq_m2                      sum of area times (dmax - d0) / (df - d0), clipped to [0, 1], with
                               dmax the solver's max_delta, d0 = sigma_n / K_n, df = 2 G_Ic / sigma_n
  damage_model_err             largest |damage - df (dmax - d0) / (dmax (df - d0))|; small when
                               max_delta and damage follow the linear-softening law in pure mode I
  damage_max                   largest damage
  a_m, a_row_min_m             crack length: x of the last fully damaged point (a0 when there is
                               none), over all points and the smallest over the width rows
  x_damage_tip_m               largest x of a point with damage > 0 (NaN when none)
  pz_elements, pz_elements_row_min
                               (x_damage_tip - a) / dx, over all points and the smallest per row;
                               a width row without damage counts as 0
  converged, iterations, newton_residual, substeps, cuts
                               the solver's step result; converged is False when any accepted
                               sub-step of the load step was unconverged; substeps and cuts from
                               its cut-back
The crack-front quantities are NaN when the damage holds NaN.
cohesive_final.npz: reference position (x, y), area, damage, max_delta, the per-point work
integral and held energy of every cohesive point at the last recorded step.
solver_iterations.csv: the solver's own per-Newton-iteration record (Krylov iterations and
residuals), failed attempts included.
failed_attempts/: for every solver attempt that failed (and was then rolled back), attempt_<n>.npz
with the cohesive point separations of the displacement the solver left behind, the committed
history and the history the law stages at that displacement, and one row in failed_attempts.csv
with the number of points on each branch of the mode I law and near each branch boundary
(see branch_counts).
run_status.json: how the run ended (completed, stopped_after, cutback_budget_exhausted,
step_failed, interrupted, error), the number of accepted increments and of failed attempts, and
the solver settings.
The exit code is 0 for completed and stopped_after, 2 for a step the solver could not solve
within the cut-back budget, 1 for other errors.

Solver options: the Krylov cap is the deck's nk_krylov_maxiter scaled by 5e-4 / dx (the
iteration count of diagonal-preconditioned CG on the arms grows like 1 / dx); --krylov-maxiter,
--rtol, --linear-solver, --line-search and --max-cuts override the deck. --stop-after N runs only the first N
increments of the n-steps ramp (same increment size) to measure the cost per step; such a
run is partial and the extractor refuses it unless allow_partial is set.

Units: m, N, J, Pa; time is the load pseudo-time. The per-point quantities need the nodal
(Newton-Cotes) cohesive rule, where the top-face nodal force of a cohesive element is the
traction times the point area; with another rule D_local_J and D_full_J are NaN.

Examples (cheapest first):
  python tools/run_v06a.py --dx 5e-4 --n-steps 400 --stop-after 3
  python tools/run_v06a.py --dx 5e-4 --n-steps 400
  python tools/run_v06a.py --dx 5e-4 --n-steps 800
  python tools/run_v06a.py --dx 2.5e-4 --n-steps 400
"""
import argparse
import csv
import datetime
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mesh_v06a  # noqa: E402

CASE = 'V06a'
DAMAGE_FULL = 1.0 - 1e-9  # fully separated: zero traction up to round-off
COLUMNS = ('step', 'time_s', 'opening_m', 'P_upper_N', 'P_lower_N', 'Rx_upper_N', 'Rx_lower_N',
           'residual_free_N', 'W_ext_J', 'E_bulk_J', 'E_coh_J', 'W_coh_J', 'D_local_J', 'D_full_J',
           'A_full_m2', 'A_eq_m2', 'damage_model_err', 'damage_max', 'a_m', 'a_row_min_m',
           'x_damage_tip_m', 'pz_elements', 'pz_elements_row_min', 'converged', 'iterations',
           'newton_residual', 'substeps', 'cuts')
DX_DECK = 5e-4  # element size (m) the deck's nk_krylov_maxiter is set for
BRANCHES = ('penetration', 'elastic', 'softening', 'unloading', 'separated')
BOUNDARIES = ('near_onset', 'near_history', 'near_full', 'near_closure')
FAILED_COLUMNS = ('attempt', 'step', 't_end_s', 'dt_s', 'iterations', 'residual_N') + BRANCHES + BOUNDARIES
KINK_BAND = 1e-3  # relative distance to a branch boundary counted as "near"
FIRST_STEP_HINT = (
    'No load increment was accepted. In solver_iterations.csv, linear_iters at the Krylov cap in '
    'every Newton iteration means the inner solve did not converge: raise --krylov-maxiter or try '
    '--linear-solver minres. Converged inner solves with nk_norm stalling just above the tolerance '
    'mean rtol is below what the solve reaches: try --rtol 1e-6.')


class StopAfter(Exception):
    """Ends a run after the requested number of load increments."""


def scaled_krylov_maxiter(deck_value, dx, override=None):
    """Krylov cap for element size dx (m): the deck value at dx = 5e-4 m times 5e-4 / dx, never
    below the deck value; `override` replaces it."""
    if override is not None:
        return int(override)
    return int(math.ceil(int(deck_value) * max(1.0, DX_DECK / float(dx)) - 1e-6))


def configure(d, dx, n_steps, K=None, linear_solver='deck', krylov_maxiter=None, rtol=None, max_cuts=None,
              line_search='deck'):
    """Apply the study variant and the solver options to the deck dict `d` in place; return it.

    n_steps sets dt = total / n_steps; K sets K_n = K_s (Pa/m); max_cuts 0 turns cut-back off,
    so a failed step stops the run at once. GMRES gets the largest restart length the solver
    accepts (100). direct, an experimental solver option, takes no preconditioner. line_search
    'armijo' or 'none' replaces the deck's Newton line search."""
    t = d['solver']['time']
    t['n_steps'] = int(n_steps)
    t['dt'] = float(t['total']) / int(n_steps)
    card = next(m['Cohesive'] for m in d['materials'] if m.get('Cohesive'))
    if K is not None:
        card['K_n'] = card['K_s'] = float(K)
    mech = d['solver']['mechanical']
    if linear_solver != 'deck':
        mech['linear_solver'] = linear_solver
    if mech.get('linear_solver', 'cg') in ('gmres', 'gmres_fused', 'fgmres'):
        mech['nk_krylov_restart'] = 100
    if mech.get('linear_solver') == 'direct':
        mech['preconditioner'] = 'none'
        d['allow_experimental'] = True
    mech['nk_krylov_maxiter'] = scaled_krylov_maxiter(mech.get('nk_krylov_maxiter', 100), dx, krylov_maxiter)
    if rtol is not None:
        mech['rtol'] = float(rtol)
    if line_search != 'deck':
        mech['line_search'] = line_search
    if max_cuts is not None:
        cut = t.setdefault('cutback', {})
        cut['enabled'] = int(max_cuts) > 0
        if int(max_cuts) > 0:
            cut['max_cuts'] = int(max_cuts)
    return d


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


def constrained_mask(n_nodes, deck, nsets):
    """(N, 3) boolean mask of the DOFs held by the deck's displacement conditions."""
    axis = {'x': 0, 'y': 1, 'z': 2}
    mask = np.zeros((n_nodes, 3), dtype=bool)
    for bc in deck['boundary_conditions']['dirichlet']:
        if bc['field'] != 'displacement':
            continue
        rows = nsets[bc['region']]
        for c in bc.get('components') or ['x', 'y', 'z']:
            mask[rows, axis[c]] = True
    return mask


def front(x, damage, full, mask, a0):
    """Crack length (x of the last fully separated point, a0 when there is none) and damage tip
    (largest x with damage > 0, NaN when there is none) among the points in `mask`."""
    a = float(x[full & mask].max()) if np.any(full & mask) else float(a0)
    hot = (damage > 0.0) & mask
    tip = float(x[hot].max()) if np.any(hot) else float('nan')
    return a, tip


def cohesive_state(x, rows, area, damage, max_delta, work, held, d0, df, dx, a0):
    """Probe columns of the cohesive points. Arrays are (elements, points): reference x (m), area
    (m^2), damage, max_delta (m), work = trapezoidal integral of traction . d(separation) and
    held = 1/2 traction . separation (J, NaN when unknown). `rows` are boolean masks of the width
    rows; d0 = sigma_n / K_n and df = 2 G_Ic / sigma_n (m) of the bilinear law; dx in m."""
    full = damage >= DAMAGE_FULL
    lam = np.clip((max_delta - d0) / (df - d0), 0.0, 1.0)
    md = np.maximum(max_delta, 1e-300)
    d_pred = np.where(max_delta > d0, df * (md - d0) / (md * (df - d0)), 0.0)
    everything = np.ones(full.shape, dtype=bool)
    a, tip = front(x, damage, full, everything, a0)
    per_row = [front(x, damage, full, r, a0) for r in rows]
    # A width row with no damaged point has an active zone of zero elements.
    pz_rows = [(t - aa) / dx if np.isfinite(t) else 0.0 for aa, t in per_row]
    out = dict(D_local_J=float((work - held).sum()), D_full_J=float((work - held)[full].sum()),
               A_full_m2=float(area[full].sum()), A_eq_m2=float((area * lam).sum()),
               damage_model_err=float(np.abs(damage - np.clip(d_pred, 0.0, 1.0)).max()),
               damage_max=float(damage.max()), a_m=a, a_row_min_m=min(r[0] for r in per_row),
               x_damage_tip_m=tip, pz_elements=(tip - a) / dx if np.isfinite(tip) else 0.0,
               pz_elements_row_min=min(pz_rows))
    if not np.all(np.isfinite(damage)):
        for k in ('a_m', 'a_row_min_m', 'x_damage_tip_m', 'pz_elements', 'pz_elements_row_min'):
            out[k] = float('nan')
    return out


def branch_counts(delta_n, max_delta, d0, df, band=KINK_BAND):
    """Number of cohesive points on each branch of the bilinear mode I law and near each branch
    boundary, from the normal opening delta_n (m) of an iterate and the committed max_delta (m).

    Branches (a partition of the points with finite values): penetration delta_n < 0; separated
    delta_n >= df; softening max(d0, max_delta) < delta_n < df (loading past onset and history);
    unloading 0 <= delta_n <= max_delta with max_delta > d0; elastic 0 <= delta_n <= d0 with
    max_delta <= d0. Boundaries, within `band` relative: onset |delta_n - d0| <= band d0; history
    |delta_n - max_delta| <= band max_delta for max_delta > d0; full separation |delta_n - df| <=
    band df; closure |delta_n| <= band d0 for max_delta > d0. Shear is ignored: this is the mode I
    picture, the raw separations are in the attempt file."""
    dn = np.asarray(delta_n, dtype=float)
    md = np.asarray(max_delta, dtype=float)
    damaged = md > d0
    sep = dn >= df
    soft = (dn > np.maximum(d0, md)) & (dn < df)
    unload = (dn >= 0.0) & (dn <= md) & damaged & ~sep
    elastic = (dn >= 0.0) & (dn <= d0) & (md <= d0)
    out = dict(penetration=int((dn < 0.0).sum()), elastic=int(elastic.sum()), softening=int(soft.sum()),
               unloading=int(unload.sum()), separated=int(sep.sum()))
    out.update(near_onset=int((np.abs(dn - d0) <= band * d0).sum()),
               near_history=int((damaged & (np.abs(dn - md) <= band * md)).sum()),
               near_full=int((np.abs(dn - df) <= band * df).sum()),
               near_closure=int((damaged & (np.abs(dn) <= band * d0)).sum()))
    return out


class Probe:
    """Per-step quantities from the converged state of the solver (see the module docstring)."""

    def __init__(self, sim, op, coh, mesh, deck, path):
        import taichi as ti
        self.sim, self.op, self.coh = sim, op, coh
        n = int(sim.Nnodes)
        self.f_int = ti.Vector.field(3, dtype=ti.f64, shape=n)
        self.f_coh = ti.Vector.field(3, dtype=ti.f64, shape=n)
        self.upper, self.lower = mesh['nsets']['upper_line'], mesh['nsets']['lower_line']
        self.cmask = constrained_mask(n, deck, mesh['nsets'])
        self.dx = float(mesh['dx'])
        card = next(m['Cohesive'] for m in deck['materials'] if m.get('Cohesive'))
        self.d0 = float(card['sigma_n']) / float(card['K_n'])
        self.df = 2.0 * float(card['G_Ic']) / float(card['sigma_n'])

        X = sim.position.to_numpy()
        self.conn = coh.connectivity.to_numpy()
        nf = int(coh.nface)
        self.nf = nf
        N, dN, w = coh.N_qp.to_numpy(), coh.dN_qp.to_numpy(), coh.gp_w.to_numpy()
        self.N = N
        self.failed = 0  # failed solver attempts written to failed_attempts/
        xm =0.5 * (X[self.conn[:, :nf]] + X[self.conn[:, nf:]])
        self.xg = np.einsum('gk,cki->cgi', N, xm)
        g1 = np.einsum('gk,cki->cgi', dN[..., 0], xm)
        g2 = np.einsum('gk,cki->cgi', dN[..., 1], xm)
        self.area = w[None, :] * np.linalg.norm(np.cross(g1, g2), axis=-1)
        self.nodal_rule = N.shape[0] == nf and np.allclose(N, np.eye(nf))
        ys = np.round(self.xg[..., 1] / max(float(np.ptp(X[:, 1])), 1e-30), 9)
        self.rows = [ys == v for v in np.unique(ys)]
        self.a0 = float(self.xg[..., 0].min())

        self.U = np.zeros((n, 3))
        self.f = np.zeros((n, 3))
        self.fc = np.zeros((n, 3))
        self.F = np.zeros(self.xg.shape)
        self.sep = np.zeros(self.xg.shape)
        # Per-point work is defined only with the nodal rule; NaN otherwise.
        self.W_gp = np.zeros(self.area.shape) if self.nodal_rule else np.full(self.area.shape, np.nan)
        self.held_gp = np.zeros(self.area.shape) if self.nodal_rule else np.full(self.area.shape, np.nan)
        self.W_ext = self.W_coh = 0.0
        self.damage = np.zeros(self.area.shape)
        self.max_delta = np.zeros(self.area.shape)
        self.pending = self.sub_unconverged = 0  # accepted sub-steps since the last row
        self.accepted = self.unconverged = 0
        self.last_step, self.last_time = -1, 0.0
        self.file = open(path, 'w', newline='')
        self.writer = csv.writer(self.file)
        self.writer.writerow(COLUMNS)
        self._write(dict(step=-1, time_s=0.0, opening_m=0.0, converged=True, iterations=0, substeps=0, cuts=0,
                         a_m=self.a0, a_row_min_m=self.a0, x_damage_tip_m=float('nan')))

    def _write(self, values):
        row = []
        for c in COLUMNS:
            v = values.get(c, 0.0)
            row.append(repr(float(v)) if isinstance(v, (float, np.floating)) else str(v))
        self.writer.writerow(row)
        self.file.flush()

    def accumulate(self, result):
        """Read the state after an accepted solver step (a load step or one of its cut-back
        sub-steps) and advance the path integrals to it."""
        sim, coh, nf = self.sim, self.coh, self.nf
        U = sim.Displacement.to_numpy()
        self.op.assemble_residual(sim.Displacement, sim, self.f_int)
        f = self.f_int.to_numpy()
        self.f_coh.fill(0.0)
        # commit=False: stages trial history only; the strategy re-evaluates before committing.
        coh.Calc_Inner_Force_Cohesive(sim.position, sim.Displacement, self.f_coh, 0.0, commit=False)
        fc = self.f_coh.to_numpy()
        self.damage = coh.damage.to_numpy()
        self.max_delta = coh.max_delta.to_numpy()

        dU = U - self.U
        self.W_ext += 0.5 * float(((self.f + f) * dU)[self.cmask].sum())
        self.W_coh += 0.5 * float(((self.fc + fc) * dU).sum())
        sep = U[self.conn[:, nf:]] - U[self.conn[:, :nf]]
        if self.nodal_rule:
            F = coh.f_elem.to_numpy()[:, nf:, :]
            self.W_gp += 0.5 * ((self.F + F) * (sep - self.sep)).sum(-1)
            self.held_gp = 0.5 * (F * sep).sum(-1)
            self.F = F
        self.U, self.f, self.fc, self.sep = U, f, fc, sep
        self.pending += 1
        self.sub_unconverged += not bool(result.converged)

    def record(self, step, result):
        """Write the row of load step `step` from the state of its last accepted sub-step."""
        if self.pending == 0:
            self.accumulate(result)
        U, f, fc = self.U, self.f, self.fc
        st = cohesive_state(self.xg[..., 0], self.rows, self.area, self.damage, self.max_delta, self.W_gp,
                            self.held_gp, self.d0, self.df, self.dx, self.a0)
        converged = bool(result.converged) and self.sub_unconverged == 0
        self.pending = self.sub_unconverged = 0
        meta = getattr(result, 'metadata', None) or {}
        cut = meta.get('cutback', {}) if isinstance(meta, dict) else {}
        self.accepted += 1
        self.unconverged += not converged
        self.last_step, self.last_time = int(step), float(result.time)
        self._write(dict(
            step=int(step), time_s=float(result.time),
            opening_m=float(U[self.upper, 2].mean() - U[self.lower, 2].mean()),
            P_upper_N=float(f[self.upper, 2].sum()), P_lower_N=float(f[self.lower, 2].sum()),
            Rx_upper_N=float(f[self.upper, 0].sum()), Rx_lower_N=float(f[self.lower, 0].sum()),
            residual_free_N=float(np.linalg.norm(f[~self.cmask])),
            W_ext_J=self.W_ext, E_bulk_J=0.5 * float(((f - fc) * U).sum()), E_coh_J=0.5 * float((fc * U).sum()),
            W_coh_J=self.W_coh, converged=converged, iterations=int(result.iterations),
            newton_residual=float(result.residual_norm), substeps=int(cut.get('substeps', 1)),
            cuts=int(cut.get('cuts', 0)), **st))

    def dump_failed(self, result, dt, folder):
        """Write the cohesive state of a failed solver attempt before the solver rolls it back.

        Reads the displacement the solver left in sim.Displacement (its last iterate), stages the
        law's trial history at it (commit=False; the next residual or the commit at an accepted
        step re-evaluates it) and writes <folder>/attempt_<n>.npz: point x, y, area, separation
        (C, points, 3) in global axes (the interface normal is +z), committed max_delta and
        damage, trial max_delta and damage, d0 and df. Appends the branch counts of the normal
        opening to <folder>/failed_attempts.csv. dt is the attempted increment (s)."""
        sim, coh, nf = self.sim, self.coh, self.nf
        U = sim.Displacement.to_numpy()
        self.f_coh.fill(0.0)
        coh.Calc_Inner_Force_Cohesive(sim.position, sim.Displacement, self.f_coh, 0.0, commit=False)
        sep = U[self.conn[:, nf:]] - U[self.conn[:, :nf]]
        delta = np.einsum('gk,cki->cgi', self.N, sep)
        max_delta, damage = coh.max_delta.to_numpy(), coh.damage.to_numpy()
        counts = branch_counts(delta[..., 2], max_delta, self.d0, self.df)
        self.failed += 1
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / f'attempt_{self.failed:03d}.npz', step=int(result.step), t_end=float(result.time),
                 dt=float(dt), residual=float(result.residual_norm), iterations=int(result.iterations),
                 x=self.xg[..., 0], y=self.xg[..., 1], area=self.area, delta=delta, max_delta=max_delta,
                 damage=damage, max_delta_trial=coh.max_delta_new.to_numpy(),
                 damage_trial=coh.damage_new.to_numpy(), d0=self.d0, df=self.df)
        row = dict(attempt=self.failed, step=int(result.step), t_end_s=float(result.time), dt_s=float(dt),
                   iterations=int(result.iterations), residual_N=float(result.residual_norm), **counts)
        table = folder / 'failed_attempts.csv'
        new = not table.exists()
        with open(table, 'a', newline='') as f:
            w = csv.writer(f)
            if new:
                w.writerow(FAILED_COLUMNS)
            w.writerow([repr(row[c]) if isinstance(row[c], float) else str(row[c]) for c in FAILED_COLUMNS])
        return counts

    def close(self, path):
        self.file.close()
        np.savez(path, x=self.xg[..., 0], y=self.xg[..., 1], area=self.area, damage=self.damage,
                 max_delta=self.max_delta, work=self.W_gp, held=self.held_gp)


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('--dx', type=float, default=5e-4, help='element size along x in m')
    P.add_argument('--n-steps', type=int, default=400, help='number of load increments')
    P.add_argument('--K', type=float, default=None, help='interface penalty K_n = K_s in Pa/m (default: deck)')
    P.add_argument('--nz', type=int, default=2, help='elements through each arm thickness (even)')
    P.add_argument('--ny', type=int, default=2, help='elements across the half width')
    P.add_argument('--linear-solver', choices=['deck', 'cg', 'minres', 'gmres', 'direct'], default='deck',
                   help='override solver.mechanical.linear_solver (direct: sparse factorisation, no preconditioner)')
    P.add_argument('--line-search', choices=['deck', 'armijo', 'none'], default='deck',
                   help='override solver.mechanical.line_search (none: full Newton steps)')
    P.add_argument('--krylov-maxiter', type=int, default=None,
                   help='Krylov iterations per solve (default: deck value times 5e-4 / dx)')
    P.add_argument('--rtol', type=float, default=None, help='Newton relative tolerance (default: deck)')
    P.add_argument('--max-cuts', type=int, default=None,
                   help='cut-backs allowed per step, 0 = none (default: deck)')
    P.add_argument('--stop-after', type=int, default=None,
                   help='stop after this many increments of the n-steps ramp (partial run, for timing)')
    P.add_argument('--output-frequency', type=int, default=1, help='write every n-th step (npz)')
    P.add_argument('--backend', choices=['cpu', 'cuda'], default='cpu')
    P.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    a = P.parse_args(argv)
    if a.stop_after is not None and not 1 <= a.stop_after < a.n_steps:
        P.error('--stop-after must be between 1 and n-steps - 1')
    if a.max_cuts is not None and a.max_cuts < 0:
        P.error('--max-cuts must be 0 or more')

    import taichi as ti
    import yaml
    from tifem.Sim_managers.config.loader import ConfigLoader
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    root = a.root.resolve()
    d = yaml.safe_load((root / 'inputs' / f'{CASE}.yaml').read_text())
    dims = yaml.safe_load((root / 'cases' / f'{CASE}.yaml').read_text())['parameters']['proposed_dimensions_m']
    mesh = mesh_v06a.build(a.dx, a.nz, a.ny, L=dims['span_or_length'], h=dims['arm_thickness'],
                           b=dims['width'], a0=dims['initial_crack'])
    if d['mesh'].get('cohesive_block') != mesh_v06a.COHESIVE_BLOCK:
        raise ValueError(f"deck mesh.cohesive_block must be {mesh_v06a.COHESIVE_BLOCK}")
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run = root / 'runs' / CASE / (a.backend + '-' + stamp)
    mesh_file = run / 'mesh' / f'{CASE}_dx{a.dx:g}_nz{a.nz}_ny{a.ny}.inp'
    d['mesh']['file'] = str(mesh_file)
    configure(d, a.dx, a.n_steps, K=a.K, linear_solver=a.linear_solver, krylov_maxiter=a.krylov_maxiter,
              rtol=a.rtol, max_cuts=a.max_cuts, line_search=a.line_search)
    card = next(m['Cohesive'] for m in d['materials'] if m.get('Cohesive'))
    mech = d['solver']['mechanical']
    d['output'].update(directory=str(run / 'results'), format='npz', frequency=int(a.output_frequency))
    if 'displacement' not in d['output']['fields']:
        d['output']['fields'] = ['displacement'] + list(d['output']['fields'])
    diag_csv = run / 'solver_iterations.csv'
    d.setdefault('debug', {})['solver_iteration_csv'] = str(diag_csv)
    ConfigLoader.from_dict(d)
    ti.init(arch=getattr(ti, a.backend), default_fp=ti.f64, enable_fallback=False)
    run.mkdir(exist_ok=False, parents=True)
    mesh_v06a.write_inp(mesh_file, mesh)
    (run / 'resolved.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    sizes = mesh_v06a.sizes(a.dx, a.nz, a.ny, L=mesh['L'], a0=mesh['a0'])
    solver = {k: mech.get(k) for k in ('linear_solver', 'preconditioner', 'rtol', 'atol', 'maxiter',
                                         'line_search', 'nk_eta_choice', 'nk_eta_constant', 'nk_krylov_maxiter')}
    cutback = d['solver']['time'].get('cutback')
    info = dict(case=CASE, dx_m=a.dx, n_steps=a.n_steps, stop_after=a.stop_after, K_Pa_m=float(card['K_n']),
                linear_solver=mech['linear_solver'], line_search=mech.get('line_search'),
                nk_krylov_maxiter=mech['nk_krylov_maxiter'],
                rtol=mech['rtol'], cutback=cutback, backend=a.backend,
                L_m=mesh['L'], h_m=mesh['h'], b_m=mesh['b'], a0_m=mesh['a0'], modelled_width_m=mesh['b'] / 2,
                full_width_factor=2.0, damage_full=DAMAGE_FULL, mesh_file=str(mesh_file), **sizes)
    (run / 'run_info.json').write_text(json.dumps(info, indent=2) + '\n')
    print('Run path', run, flush=True)
    print(f"{sizes['nodes']} nodes, {sizes['hex8']} HEX8, {sizes['cohesive']} cohesive elements, "
          f"{a.n_steps} steps; {mech['linear_solver']} + {mech['preconditioner']}, "
          f"line search {mech.get('line_search')}, "
          f"Krylov cap {mech['nk_krylov_maxiter']}, rtol {float(mech['rtol']):g}, cut-back {cutback}", flush=True)

    t0 = time.time()
    t_run = None  # start of the step loop; setup and kernel compilation come before it
    probe = None
    status, code, message = 'completed', 0, f'all {a.n_steps} increments accepted'
    try:
        manager = UnifiedSimManager(config=ConfigLoader.load(run / 'resolved.yaml'))
        op = manager.components.fe_operators['mechanical']
        sim = op.sim
        coh = getattr(sim, 'cohesive_element', None)
        if coh is None:
            raise RuntimeError('the solver built no cohesive element')
        expect = np.concatenate([mesh['coh_bottom'], mesh['coh_top']], axis=1)
        if not np.array_equal(coh.connectivity.to_numpy(), expect):
            raise RuntimeError('cohesive connectivity read by the solver differs from the written mesh')
        probe = Probe(sim, op, coh, mesh, d, run / 'probes.csv')
        strategy = manager.strategy
        advance = strategy._advance_execution_step
        solve_step = strategy._step

        def step_and_accumulate():
            # Every solver step, including cut-back sub-steps. A failed one is rolled back by the
            # caller after this returns, so its last iterate is still in sim.Displacement here.
            result = solve_step()
            if not getattr(result, 'solver_failed', False):
                probe.accumulate(result)
                return result
            try:
                counts = probe.dump_failed(result, getattr(strategy, '_dt', float('nan')), run / 'failed_attempts')
                print(f'failed attempt {probe.failed} at step {result.step}: ' +
                      ', '.join(f'{k} {v}' for k, v in counts.items()), flush=True)
            except Exception as e:  # a diagnostic must not end the run
                print(f'warning: could not write the failed-attempt state: {type(e).__name__}: {e}',
                      file=sys.stderr, flush=True)
            return result

        def advance_and_probe(step):
            # Raised before the step is advanced, so every recorded step is also written.
            if a.stop_after is not None and step >= a.stop_after:
                raise StopAfter(f'stopped as requested after {a.stop_after} of {a.n_steps} increments')
            result = advance(step)
            probe.record(step, result)
            return result

        strategy._step = step_and_accumulate
        strategy._advance_execution_step = advance_and_probe
        t_run = time.time()
        manager.run()
    except BaseException as e:  # noqa: B036 (an interrupt also gets a status file)
        status, code, message = classify_stop(e)
        if status == 'error':
            traceback.print_exc()
    finally:
        accepted = probe.accepted if probe is not None else 0
        if probe is not None:
            probe.close(run / 'cohesive_final.npz')
        wall = time.time() - t0
        info.update(status=status, wall_s=wall,
                    nodal_cohesive_rule=bool(probe.nodal_rule) if probe is not None else None)
        (run / 'run_info.json').write_text(json.dumps(info, indent=2) + '\n')
        doc = dict(status=status, exit_code=code, message=message, accepted_increments=accepted,
                   n_steps=a.n_steps, stop_after=a.stop_after,
                   last_step=probe.last_step if probe is not None else -1,
                   last_time_s=probe.last_time if probe is not None else 0.0,
                   unconverged_kept=probe.unconverged if probe is not None else 0,
                   failed_attempts=probe.failed if probe is not None else 0,
                   wall_s=wall, setup_s=(t_run - t0) if t_run is not None else wall,
                   s_per_increment=(time.time() - t_run) / accepted if accepted and t_run is not None else None,
                   solver=solver, cutback=cutback, solver_iterations_csv=str(diag_csv))
        if code == 2 and accepted == 0:
            doc['hint'] = FIRST_STEP_HINT
        (run / 'run_status.json').write_text(json.dumps(doc, indent=2) + '\n')
        if code:
            print(f'V06a run stopped ({status}) after {accepted} accepted increments: {message}',
                  file=sys.stderr, flush=True)
            if 'hint' in doc:
                print(doc['hint'], file=sys.stderr, flush=True)
            print(f"details: {run / 'run_status.json'}", file=sys.stderr, flush=True)
        else:
            print(f'status {status}: {message}; {accepted} increments in {wall:.0f} s', flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main())
