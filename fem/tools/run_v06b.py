"""Run V06b, the end-notched flexure (mode II) specimen with a cohesive interface, for one study
variant. tools/run_v06c.py drives the mixed-mode bending specimen with the same machinery.

The variant is the element size dx along x, the number of load increments and the interface
penalty stiffness K (K_n = K_s = K, Pa/m). The driver writes the mesh with mesh_v06b, the run
folder runs/V06b/<backend>-<utc stamp>/ (resolved.yaml, mesh/, results/ in npz, run_info.json),
runs the solver and records after every accepted load step what the solver does not write.

probes.csv, one row per load step; step -1 is the unloaded start, step n is written to
results/step_<n> when the output frequency selects it. The path integrals are advanced at every
accepted solver step, including the sub-steps of a cut-back; a row holds the state at the end of
its load step. Quantities of the modelled half width. Specimen columns of V06b:
  deflection_m                 minus the mean u_z on load_line (midspan, upper face), downward
  P_N                          minus the z internal force summed over load_line (the midspan load)
  R_left_N, R_right_N          z internal force summed over support_left, support_right
  Rx_left_N                    x internal force summed over support_left
Columns shared with V06c:
  residual_free_N              2-norm of the internal force over the free DOFs
  W_ext_J                      trapezoidal sum of internal force times displacement increment
                               over the constrained DOFs (external work)
  E_bulk_J                     1/2 u . f_bulk, elastic energy of the solid elements
  E_coh_J                      1/2 u . f_coh, energy held by every cohesive face (contact included)
  W_coh_J                      trapezoidal sum of f_coh . du (work done on the cohesive faces)
  D_local_J                    over the intact interface points: trapezoidal integral of traction
                               times relative separation minus 1/2 traction . separation
  D_full_J, D_I_full_J, D_II_full_J
                               the same over the fully separated points (damage >= 1 - 1e-9),
                               total and split into its normal and tangential parts in the local
                               frame of each point (normal of the current mid-surface)
  A_full_m2                    reference area of the fully separated points
  Gc_full_J                    sum over the fully separated points of area times the
                               Benzeggagh-Kenane toughness at the point's own energy mix
                               m = D_II / (D_I + D_II), from the deck's G_Ic, G_IIc and bk_eta
  mix_full, mix_min_full, mix_max_full
                               D_II_full / D_full, and the smallest and largest point mix
  D_precrack_J                 the dissipation quantity of the pre-cracked notch faces (contact
                               only, so zero up to the trapezoidal error)
  contact_force_N              compressive normal force summed over the notch faces
  gap_min_m                    smallest normal opening over the notch faces (negative: the
                               penalty overlap in contact)
  damage_max                   largest damage of the intact interface
  a_m, a_row_min_m             crack length: x of the last fully damaged intact point (a0 when
                               there is none), over all points and the smallest over the width rows
  x_damage_tip_m               largest x of an intact point with damage > 0 (NaN when none)
  pz_elements, pz_elements_row_min
                               (x_damage_tip - a) / dx, over all points and the smallest per row;
                               a width row without damage counts as 0
  converged, iterations, newton_residual, substeps, cuts
                               the solver's step result; converged is False when any accepted
                               sub-step of the load step was unconverged
The crack-front quantities are NaN when the damage holds NaN.
cohesive_final.npz: reference position (x, y), area, damage, the per-point work and held energy,
total and normal part, of every intact interface point at the last recorded step.
solver_iterations.csv: the solver's own per-Newton-iteration record.
failed_attempts/: for every solver attempt that failed (and was rolled back), attempt_<n>.npz
with the local normal and shear opening and the committed and staged damage of every cohesive
point, and one row in failed_attempts.csv with point counts (see attempt_counts).
run_status.json: how the run ended (completed, stopped_after, cutback_budget_exhausted,
step_failed, interrupted, error). Exit code 0 for completed and stopped_after, 2 for a step the
solver could not solve within the cut-back budget, 1 for other errors.

Solver options as tools/run_v06a.py: the Krylov cap is the deck's nk_krylov_maxiter scaled by
5e-4 / dx; --krylov-maxiter, --rtol, --linear-solver, --line-search and --max-cuts override the
deck; --stop-after N runs only the first N increments of the n-steps ramp (a partial run that
the extractor refuses unless allow_partial is set). --end sets the final midspan deflection.

Start increments: the notch faces start closed at zero gap, and over most of the notch the
unloaded specimen keeps them at a gap of nanometres, so the first Newton iterations switch many
faces between open and in contact. The residual-based backtracking search then stalls on the
kinks of the contact law. The first --start-steps increments (default 1) are therefore solved
with full Newton steps and at most --start-maxiter iterations (default 60); later increments use
the deck's line search and iteration cap, from a state whose contact set is settled.

Load path: --load-path ramp (default) keeps the deck's linear ramp. --load-path refined writes a
tabular path through a knee instead: the driven deflection reaches --knee times the
beam-theory deflection at the critical load (a0) at --knee-time of the total load time, then
runs on to the final value over the rest. With the default 0.8 at 0.3 the steps before the knee
are coarser and those of crack growth finer than on the ramp, and the crack grows more slowly
in load time. The Duvaut-Lions viscosity (Cohesive.eta_visc, a relaxation time in load time)
then lags the damage less, so it adds less dissipation, and Newton meets fewer newly softening
points per step. The time grid stays uniform (deck dt).
--eta-visc replaces Cohesive.eta_visc. Two runs that differ only in it give the dissipation
extrapolated to zero viscosity (tools/compare_v06b.py --viscosity).

Units: m, N, J, Pa; time is the load pseudo-time. The per-point quantities need the nodal
(Newton-Cotes) cohesive rule; with another rule they are NaN.

Examples (cheapest first):
  python tools/run_v06b.py --dx 5e-4 --n-steps 400 --stop-after 3
  python tools/run_v06b.py --dx 5e-4 --n-steps 400
  python tools/run_v06b.py --dx 5e-4 --n-steps 400 --load-path refined
  python tools/run_v06b.py --dx 2.5e-4 --n-steps 400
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
import mesh_v06b  # noqa: E402
from vvlib import flexure  # noqa: E402
from run_v06a import FIRST_STEP_HINT, StopAfter, classify_stop, configure, constrained_mask  # noqa: E402,F401

CASE = 'V06b'
DAMAGE_FULL = 1.0 - 1e-9  # fully separated: zero traction up to round-off
KNEE = 0.8  # refined path: knee deflection over the beam-theory deflection at the critical load
KNEE_TIME = 0.3  # refined path: knee time over the total load time
SHARED = ('residual_free_N', 'W_ext_J', 'E_bulk_J', 'E_coh_J', 'W_coh_J', 'D_local_J', 'D_full_J', 'D_I_full_J',
          'D_II_full_J', 'A_full_m2', 'Gc_full_J', 'mix_full', 'mix_min_full', 'mix_max_full', 'D_precrack_J',
          'contact_force_N', 'gap_min_m', 'damage_max', 'a_m', 'a_row_min_m', 'x_damage_tip_m', 'pz_elements',
          'pz_elements_row_min', 'converged', 'iterations', 'newton_residual', 'substeps', 'cuts')
ENF_COLUMNS = ('deflection_m', 'P_N', 'R_left_N', 'R_right_N', 'Rx_left_N')
COLUMNS = ('step', 'time_s') + ENF_COLUMNS + SHARED
FAILED_COLUMNS = ('attempt', 'step', 't_end_s', 'dt_s', 'iterations', 'residual_N', 'damaged', 'separated',
                  'loading', 'contact')


def bk(m, GIc, GIIc, eta):
    """Benzeggagh-Kenane toughness (J/m^2) at mode fraction m (array)."""
    return GIc + (GIIc - GIc) * np.clip(m, 0.0, 1.0) ** eta


def frames(xm, dN):
    """Unit normals (C, Q, 3) of the cohesive mid-surface at the points: xm (C, nf, 3) face-node
    mid-surface positions, dN (Q, nf, 2) the face shape-function derivatives."""
    g1 = np.einsum('gk,cki->cgi', dN[..., 0], xm)
    g2 = np.einsum('gk,cki->cgi', dN[..., 1], xm)
    n = np.cross(g1, g2)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-300)


def interface_state(x, rows, area, damage, work, held, work_n, held_n, dx, a0, law):
    """Probe columns of the intact interface points. Arrays are (elements, points): reference x
    (m), area (m^2), damage, work = trapezoidal integral of traction . d(separation) and held =
    1/2 traction . separation (J), and their normal parts work_n, held_n. `rows` are boolean
    masks of the width rows; `law` = (G_Ic, G_IIc, bk_eta)."""
    full = damage >= DAMAGE_FULL
    D, DI = work - held, work_n - held_n
    DII = D - DI
    with np.errstate(invalid='ignore', divide='ignore'):
        mix = np.where(D > 0, DII / D, np.nan)
    gc = bk(np.nan_to_num(mix, nan=0.0), *law)
    mix_f = mix[full]
    out = dict(D_local_J=float(D.sum()), D_full_J=float(D[full].sum()), D_I_full_J=float(DI[full].sum()),
               D_II_full_J=float(DII[full].sum()), A_full_m2=float(area[full].sum()),
               Gc_full_J=float((area * gc)[full].sum()),
               mix_full=float(DII[full].sum() / D[full].sum()) if full.any() and D[full].sum() > 0 else float('nan'),
               mix_min_full=float(np.nanmin(mix_f)) if np.isfinite(mix_f).any() else float('nan'),
               mix_max_full=float(np.nanmax(mix_f)) if np.isfinite(mix_f).any() else float('nan'),
               damage_max=float(damage.max()))
    a = float(x[full].max()) if full.any() else float(a0)
    tip = float(x[damage > 0].max()) if np.any(damage > 0) else float('nan')
    per_row = []
    for r in rows:
        ar = float(x[full & r].max()) if np.any(full & r) else float(a0)
        tr = float(x[(damage > 0) & r].max()) if np.any((damage > 0) & r) else float('nan')
        per_row.append((ar, tr))
    pz_rows = [(t - aa) / dx if np.isfinite(t) else 0.0 for aa, t in per_row]
    out.update(a_m=a, a_row_min_m=min(r[0] for r in per_row), x_damage_tip_m=tip,
               pz_elements=(tip - a) / dx if np.isfinite(tip) else 0.0, pz_elements_row_min=min(pz_rows))
    if not np.all(np.isfinite(damage)):
        for k in ('a_m', 'a_row_min_m', 'x_damage_tip_m', 'pz_elements', 'pz_elements_row_min'):
            out[k] = float('nan')
    return out


def attempt_counts(delta_n, damage, damage_trial):
    """Point counts of a failed attempt: damaged (committed damage > 0), separated (committed
    damage at full separation), loading (staged damage above the committed one) and contact
    (negative normal opening)."""
    return dict(damaged=int((damage > 0).sum()), separated=int((damage >= DAMAGE_FULL).sum()),
                loading=int((damage_trial > damage).sum()), contact=int((delta_n < 0).sum()))


def enf_channels(U, f, fc, F_elem, nsets, probe):
    """Specimen columns of V06b from the displacement U, internal force f and the cohesive
    element forces (see the module docstring)."""
    load, left, right = nsets['load_line'], nsets['support_left'], nsets['support_right']
    return dict(deflection_m=-float(U[load, 2].mean()), P_N=-float(f[load, 2].sum()),
                R_left_N=float(f[left, 2].sum()), R_right_N=float(f[right, 2].sum()),
                Rx_left_N=float(f[left, 0].sum()))


class Probe:
    """Per-step quantities from the converged state of the solver (see the module docstring).

    The cohesive rows are, in the solver's order, the intact interface (n_intact rows), the
    pre-cracked notch faces (n_crack rows) and the fixture contact faces (the rest)."""

    def __init__(self, sim, op, coh, mesh, deck, path, columns, channels, info=None):
        import taichi as ti
        self.sim, self.op, self.coh = sim, op, coh
        self.columns, self.channels, self.info = columns, channels, info or {}
        n = int(sim.Nnodes)
        self.f_int = ti.Vector.field(3, dtype=ti.f64, shape=n)
        self.f_coh = ti.Vector.field(3, dtype=ti.f64, shape=n)
        self.nsets = mesh['nsets']
        self.cmask = constrained_mask(n, deck, mesh['nsets'])
        self.dx = float(mesh['dx'])
        card = next(m['Cohesive'] for m in deck['materials'] if m.get('Cohesive'))
        self.law = (float(card['G_Ic']), float(card['G_IIc']), float(card.get('bk_eta', 1.0)))
        self.n_int = len(mesh['coh_bottom'])
        self.n_crack = int(mesh['n_crack_faces'])

        self.X = sim.position.to_numpy()
        self.conn = coh.connectivity.to_numpy()
        nf = int(coh.nface)
        self.nf = nf
        N, dN, w = coh.N_qp.to_numpy(), coh.dN_qp.to_numpy(), coh.gp_w.to_numpy()
        self.N, self.dN = N, dN
        self.failed = 0
        xm = 0.5 * (self.X[self.conn[:, :nf]] + self.X[self.conn[:, nf:]])
        self.xg = np.einsum('gk,cki->cgi', N, xm)
        g1 = np.einsum('gk,cki->cgi', dN[..., 0], xm)
        g2 = np.einsum('gk,cki->cgi', dN[..., 1], xm)
        self.area = w[None, :] * np.linalg.norm(np.cross(g1, g2), axis=-1)
        self.nodal_rule = N.shape[0] == nf and np.allclose(N, np.eye(nf))
        xi = self.xg[:self.n_int]
        ys = np.round(xi[..., 1] / max(float(np.ptp(self.X[:, 1])), 1e-30), 9)
        self.rows = [ys == v for v in np.unique(ys)]
        self.a0 = float(xi[..., 0].min())

        shape = self.area.shape
        self.U = np.zeros((n, 3))
        self.f = np.zeros((n, 3))
        self.fc = np.zeros((n, 3))
        self.F = np.zeros(self.xg.shape)
        self.sep = np.zeros(self.xg.shape)
        self.nrm = frames(xm, dN) if self.nodal_rule else np.zeros(self.xg.shape)
        start = 0.0 if self.nodal_rule else float('nan')
        self.W_gp, self.held_gp = np.full(shape, start), np.full(shape, start)
        self.Wn_gp, self.heldn_gp = np.full(shape, start), np.full(shape, start)
        self.W_ext = self.W_coh = 0.0
        self.damage = np.zeros(shape)
        self.F_elem = np.zeros((len(self.conn), 2 * nf, 3))
        self.pending = self.sub_unconverged = 0
        self.accepted = self.unconverged = 0
        self.last_step, self.last_time = -1, 0.0
        self.file = open(path, 'w', newline='')
        self.writer = csv.writer(self.file)
        self.writer.writerow(self.columns)
        nan = float('nan')
        self._write(dict(step=-1, time_s=0.0, converged=True, iterations=0, substeps=0, cuts=0, a_m=self.a0,
                         a_row_min_m=self.a0, x_damage_tip_m=nan, mix_full=nan, mix_min_full=nan, mix_max_full=nan))

    def _write(self, values):
        row = []
        for c in self.columns:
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
        dU = U - self.U
        self.W_ext += 0.5 * float(((self.f + f) * dU)[self.cmask].sum())
        self.W_coh += 0.5 * float(((self.fc + fc) * dU).sum())
        sep = U[self.conn[:, nf:]] - U[self.conn[:, :nf]]
        self.F_elem = coh.f_elem.to_numpy()
        if self.nodal_rule:
            F = self.F_elem[:, nf:, :]
            Xc = self.X + U
            nrm = frames(0.5 * (Xc[self.conn[:, :nf]] + Xc[self.conn[:, nf:]]), self.dN)
            nbar = self.nrm + nrm
            nbar /= np.maximum(np.linalg.norm(nbar, axis=-1, keepdims=True), 1e-300)
            self.W_gp += 0.5 * ((self.F + F) * (sep - self.sep)).sum(-1)
            self.Wn_gp += 0.5 * ((self.F + F) * nbar).sum(-1) * ((sep - self.sep) * nbar).sum(-1)
            self.held_gp = 0.5 * (F * sep).sum(-1)
            self.heldn_gp = 0.5 * (F * nrm).sum(-1) * (sep * nrm).sum(-1)
            self.F, self.nrm = F, nrm
        self.U, self.f, self.fc, self.sep = U, f, fc, sep
        self.pending += 1
        self.sub_unconverged += not bool(result.converged)

    def record(self, step, result):
        """Write the row of load step `step` from the state of its last accepted sub-step."""
        if self.pending == 0:
            self.accumulate(result)
        U, f, fc = self.U, self.f, self.fc
        i, c = slice(0, self.n_int), slice(self.n_int, self.n_int + self.n_crack)
        st = interface_state(self.xg[i, :, 0], self.rows, self.area[i], self.damage[i], self.W_gp[i],
                             self.held_gp[i], self.Wn_gp[i], self.heldn_gp[i], self.dx, self.a0, self.law)
        Fn = (self.F[c] * self.nrm[c]).sum(-1) if self.nodal_rule else np.full(self.area[c].shape, np.nan)
        gap = (self.sep[c] * self.nrm[c]).sum(-1) if self.nodal_rule else np.full(self.area[c].shape, np.nan)
        converged = bool(result.converged) and self.sub_unconverged == 0
        self.pending = self.sub_unconverged = 0
        meta = getattr(result, 'metadata', None) or {}
        cut = meta.get('cutback', {}) if isinstance(meta, dict) else {}
        self.accepted += 1
        self.unconverged += not converged
        self.last_step, self.last_time = int(step), float(result.time)
        vals = dict(
            step=int(step), time_s=float(result.time), residual_free_N=float(np.linalg.norm(f[~self.cmask])),
            W_ext_J=self.W_ext, E_bulk_J=0.5 * float(((f - fc) * U).sum()), E_coh_J=0.5 * float((fc * U).sum()),
            W_coh_J=self.W_coh, D_precrack_J=float((self.W_gp[c] - self.held_gp[c]).sum()),
            contact_force_N=float(-np.minimum(Fn, 0.0).sum()), gap_min_m=float(gap.min()) if gap.size else 0.0,
            converged=converged, iterations=int(result.iterations), newton_residual=float(result.residual_norm),
            substeps=int(cut.get('substeps', 1)), cuts=int(cut.get('cuts', 0)), **st)
        vals.update(self.channels(U, f, fc, self.F_elem, self.nsets, self))
        self._write(vals)

    def dump_failed(self, result, dt, folder):
        """Write the cohesive state of a failed solver attempt before the solver rolls it back:
        <folder>/attempt_<n>.npz (point x, y, area, local normal opening and shear magnitude, the
        committed and the staged damage) and one row of attempt_counts in failed_attempts.csv."""
        sim, coh, nf = self.sim, self.coh, self.nf
        U = sim.Displacement.to_numpy()
        self.f_coh.fill(0.0)
        coh.Calc_Inner_Force_Cohesive(sim.position, sim.Displacement, self.f_coh, 0.0, commit=False)
        sep = np.einsum('gk,cki->cgi', self.N, U[self.conn[:, nf:]] - U[self.conn[:, :nf]])
        Xc = self.X + U
        nrm = frames(0.5 * (Xc[self.conn[:, :nf]] + Xc[self.conn[:, nf:]]), self.dN) if self.nodal_rule else \
            np.broadcast_to([0.0, 0.0, 1.0], sep.shape)
        dn = (sep * nrm).sum(-1)
        ds = np.linalg.norm(sep - dn[..., None] * nrm, axis=-1)
        damage, trial = coh.damage.to_numpy(), coh.damage_new.to_numpy()
        counts = attempt_counts(dn, damage, trial)
        self.failed += 1
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / f'attempt_{self.failed:03d}.npz', step=int(result.step), t_end=float(result.time),
                 dt=float(dt), residual=float(result.residual_norm), iterations=int(result.iterations),
                 x=self.xg[..., 0], y=self.xg[..., 1], area=self.area, delta_n=dn, delta_s=ds, damage=damage,
                 damage_trial=trial, n_intact=self.n_int, n_crack=self.n_crack)
        row = dict(attempt=self.failed, step=int(result.step), t_end_s=float(result.time), dt_s=float(dt),
                   iterations=int(result.iterations), residual_N=float(result.residual_norm), **counts)
        table = folder / 'failed_attempts.csv'
        new = not table.exists()
        with open(table, 'a', newline='') as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(FAILED_COLUMNS)
            w.writerow([repr(row[k]) if isinstance(row[k], float) else str(row[k]) for k in FAILED_COLUMNS])
        return counts

    def close(self, path):
        self.file.close()
        i = slice(0, self.n_int)
        np.savez(path, x=self.xg[i, :, 0], y=self.xg[i, :, 1], area=self.area[i], damage=self.damage[i],
                 work=self.W_gp[i], held=self.held_gp[i], work_n=self.Wn_gp[i], held_n=self.heldn_gp[i])


def add_solver_options(P):
    """Command-line options shared by the V06b and V06c drivers."""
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
    P.add_argument('--max-cuts', type=int, default=None, help='cut-backs allowed per step, 0 = none (default: deck)')
    P.add_argument('--stop-after', type=int, default=None,
                   help='stop after this many increments of the n-steps ramp (partial run, for timing)')
    P.add_argument('--output-frequency', type=int, default=1, help='write every n-th step (npz)')
    P.add_argument('--backend', choices=['cpu', 'cuda'], default='cpu')
    P.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    P.add_argument('--start-steps', type=int, default=1,
                   help='load increments solved with full Newton steps and --start-maxiter iterations')
    P.add_argument('--start-maxiter', type=int, default=60, help='Newton iteration cap of the start increments')
    P.add_argument('--load-path', choices=['ramp', 'refined'], default='ramp',
                   help='driven deflection over load time: the deck ramp, or the tabular path through the knee')
    P.add_argument('--knee', type=float, default=KNEE,
                   help='refined path: knee deflection over the beam-theory deflection at the critical load')
    P.add_argument('--knee-time', type=float, default=KNEE_TIME,
                   help='refined path: knee time as a fraction of the total load time')
    P.add_argument('--eta-visc', type=float, default=None,
                   help='Cohesive.eta_visc in load time (default: deck)')


def check_options(P, a):
    if a.stop_after is not None and not 1 <= a.stop_after < a.n_steps:
        P.error('--stop-after must be between 1 and n-steps - 1')
    if a.max_cuts is not None and a.max_cuts < 0:
        P.error('--max-cuts must be 0 or more')
    if a.start_steps < 0 or a.start_maxiter < 1:
        P.error('--start-steps must be 0 or more and --start-maxiter at least 1')
    if not a.knee > 0 or not 0 < a.knee_time < 1:
        P.error('--knee must be positive and --knee-time between 0 and 1')
    if a.eta_visc is not None and not a.eta_visc >= 0:
        P.error('--eta-visc must be 0 or more')


def set_eta_visc(d, eta):
    """Set Cohesive.eta_visc (load time) of deck `d` when eta is not None; return the value in force."""
    card = next(m['Cohesive'] for m in d['materials'] if m.get('Cohesive'))
    if eta is not None:
        card['eta_visc'] = float(eta)
    return float(card.get('eta_visc', 0.0))


def driven(d, region):
    """The displacement condition on `region` in deck `d` whose value is a dict (ramp or table)."""
    return next(b for b in d['boundary_conditions']['dirichlet']
                if b['region'] == region and isinstance(b.get('value'), dict))


def set_ramp_end(d, region, end):
    """Set the end value (m) of the ramped z condition on `region` in deck `d`; return the old one."""
    bc = driven(d, region)
    if bc['value'].get('type') != 'ramp':
        raise ValueError(f'the condition on {region} is not a ramp')
    old = float(bc['value']['end'])
    bc['value']['end'] = float(end)
    return old


def path_table(end, total, knee, knee_time):
    """Tabular prescribed value (deck dict) from 0 at time 0 through `knee` (m) at `knee_time` to
    `end` (m) at `total`; knee and end have the same sign and |knee| < |end|."""
    if not 0 < knee_time < total:
        raise ValueError('the knee time must lie inside the load time')
    if not 0 < knee / end < 1:
        raise ValueError(f'the knee deflection {abs(knee):.4g} m must lie between 0 and the final deflection '
                         f'{abs(end):.4g} m: lower --knee or raise the final deflection')
    return dict(type='tabular', table=[[0.0, 0.0], [float(knee_time), float(knee)], [float(total), float(end)]])


def apply_load_path(d, region, end, a, peak_deflection):
    """Drive the z condition on `region` of deck `d` to `end` (m, signed) at the total load time,
    along the path chosen by the options `a` (--load-path, --knee, --knee-time); peak_deflection
    (m, positive) is the beam-theory deflection at the critical load. Returns the record for
    run_info.json; ValueError when the knee does not lie before the end."""
    total, n = float(d['solver']['time']['total']), int(a.n_steps)
    out = dict(load_path=a.load_path, deflection_peak_beam_m=float(peak_deflection),
               end_over_peak_deflection=abs(float(end)) / float(peak_deflection))
    if a.load_path == 'ramp':
        set_ramp_end(d, region, end)
        return out
    knee = math.copysign(a.knee * float(peak_deflection), float(end))
    driven(d, region)['value'] = path_table(float(end), total, knee, a.knee_time * total)
    before = a.knee_time * n
    out.update(knee_deflection_m=abs(knee), knee_time_s=a.knee_time * total,
               increment_before_knee_m=abs(knee) / before,
               increment_after_knee_m=abs(float(end) - knee) / (n - before),
               increment_ramp_m=abs(float(end)) / n)
    return out


def drive(case, a, d, mesh, mesh_name, write_mesh, sizes, extra_info, columns, channels):
    """Run the solver on deck `d` (dict) and mesh `mesh`; write the run folder and return the exit
    code. `write_mesh(path, mesh)` writes the mesh, `sizes` (dict) goes to run_info.json with
    `extra_info`; `columns` and `channels` define the specimen probe (see Probe)."""
    import taichi as ti
    import yaml
    from tifem.Sim_managers.config.loader import ConfigLoader
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    root = a.root.resolve()
    if d['mesh'].get('cohesive_block') != mesh_v06b.COHESIVE_BLOCK or \
            d['mesh'].get('precrack_block') != mesh_v06b.PRECRACK_BLOCK:
        raise ValueError(f'deck mesh.cohesive_block / precrack_block must be {mesh_v06b.COHESIVE_BLOCK} / '
                         f'{mesh_v06b.PRECRACK_BLOCK}')
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run = root / 'runs' / case / (a.backend + '-' + stamp)
    mesh_file = run / 'mesh' / mesh_name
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
    write_mesh(mesh_file, mesh)
    (run / 'resolved.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    solver = {k: mech.get(k) for k in ('linear_solver', 'preconditioner', 'rtol', 'atol', 'maxiter',
                                         'line_search', 'nk_eta_choice', 'nk_eta_constant', 'nk_krylov_maxiter')}
    cutback = d['solver']['time'].get('cutback')
    info = dict(case=case, dx_m=a.dx, n_steps=a.n_steps, stop_after=a.stop_after, K_Pa_m=float(card['K_n']),
                law=card.get('law'), bk_eta=card.get('bk_eta'), eta_visc=card.get('eta_visc', 0.0),
                start_steps=a.start_steps, start_maxiter=a.start_maxiter,
                linear_solver=mech['linear_solver'], line_search=mech.get('line_search'),
                nk_krylov_maxiter=mech['nk_krylov_maxiter'], rtol=mech['rtol'], cutback=cutback,
                backend=a.backend, S_m=mesh['S'], L_m=mesh['L'], h_m=mesh['h'], b_m=mesh['b'], a0_m=mesh['a0'],
                modelled_width_m=mesh['b'] / 2, full_width_factor=2.0, damage_full=DAMAGE_FULL,
                mesh_file=str(mesh_file), **sizes, **extra_info)
    (run / 'run_info.json').write_text(json.dumps(info, indent=2) + '\n')
    print('Run path', run, flush=True)
    print(f"{sizes['nodes']} nodes, {sizes['hex8']} HEX8, {sizes['cohesive']} intact and {sizes['precrack']} "
          f"pre-cracked cohesive elements, {a.n_steps} steps; {mech['linear_solver']} + {mech['preconditioner']}, "
          f"line search {mech.get('line_search')}, Krylov cap {mech['nk_krylov_maxiter']}, "
          f"rtol {float(mech['rtol']):g}, cut-back {cutback}", flush=True)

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
        if not np.array_equal(coh.connectivity.to_numpy(), mesh_v06b.solver_connectivity(mesh)):
            raise RuntimeError('cohesive connectivity read by the solver differs from the written mesh')
        failed0 = coh.damage.to_numpy()
        if not (np.all(failed0[:len(mesh['coh_bottom'])] == 0.0) and np.all(failed0[len(mesh['coh_bottom']):] == 1.0)):
            raise RuntimeError('the pre-cracked faces do not start fully failed')
        probe = Probe(sim, op, coh, mesh, d, run / 'probes.csv', columns, channels, info)
        strategy = manager.strategy
        advance = strategy._advance_execution_step
        solve_step = strategy._step
        newton = getattr(getattr(manager.components, 'solvers', None), 'nonlinear', None)
        deck_ls, deck_maxiter = getattr(newton, 'use_line_search', None), getattr(strategy, '_max_newton', None)
        if a.start_steps and (deck_ls is None or deck_maxiter is None):
            raise RuntimeError('the solver exposes no Newton line-search switch or iteration cap for --start-steps')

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
            if a.start_steps:
                start = step < a.start_steps
                newton.use_line_search = False if start else deck_ls
                strategy._max_newton = a.start_maxiter if start else deck_maxiter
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
            print(f'{case} run stopped ({status}) after {accepted} accepted increments: {message}',
                  file=sys.stderr, flush=True)
            if 'hint' in doc:
                print(doc['hint'], file=sys.stderr, flush=True)
            print(f"details: {run / 'run_status.json'}", file=sys.stderr, flush=True)
        else:
            print(f'status {status}: {message}; {accepted} increments in {wall:.0f} s', flush=True)
    return code


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_solver_options(P)
    P.add_argument('--end', type=float, default=None, help='final midspan deflection in m (default: deck)')
    a = P.parse_args(argv)
    check_options(P, a)
    import yaml
    root = a.root.resolve()
    d = yaml.safe_load((root / 'inputs' / f'{CASE}.yaml').read_text())
    par = yaml.safe_load((root / 'cases' / f'{CASE}.yaml').read_text())['parameters']
    dims = par['proposed_dimensions_m']
    mesh = mesh_v06b.build(a.dx, a.nz, a.ny, S=dims['span_or_length'], h=dims['arm_thickness'], b=dims['width'],
                           a0=dims['initial_crack'])
    set_eta_visc(d, a.eta_visc)
    end = -abs(a.end) if a.end is not None else float(driven(d, 'load_line')['value']['end'])
    E, b, h, a0 = float(par['E_Pa']), mesh['b'], mesh['h'], mesh['a0']
    card = next(m['Cohesive'] for m in d['materials'] if m.get('Cohesive'))
    peak = flexure.enf_compliance_beam(a0, mesh['L'], E, b, h) * flexure.enf_peak_beam(card['G_IIc'], a0, E, b, h)
    try:
        path = apply_load_path(d, 'load_line', end, a, peak)
    except ValueError as e:
        P.error(str(e))
    sizes = mesh_v06b.sizes(a.dx, a.nz, a.ny, S=mesh['S'], a0=mesh['a0'])
    return drive(CASE, a, d, mesh, f'{CASE}_dx{a.dx:g}_nz{a.nz}_ny{a.ny}.inp', mesh_v06b.write_inp, sizes,
                 dict(specimen='ENF', end_deflection_m=-float(end), **path), COLUMNS, enf_channels)


if __name__ == '__main__':
    sys.exit(main())
