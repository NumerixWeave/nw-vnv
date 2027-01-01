"""N08 driver: plane-strain rigid punch (half model, one brick layer) pushed down by a prescribed
displacement, one study variant per call. No acceptance decision is made here.

Variants: --ratio 1|2|4|8 (cells per zone, tools/mesh_n08.py), --grading G (largest over
smallest cell per zone, graded toward the punch edge and the top surface; refines the loaded
edge independently of --ratio), --increments N load steps over the same ramp (the case halves the
increment twice: 20, 40, 80), --element hex20 (default, 2x2x2 rule), hex8 (2x2x2 rule) or
hex8_hg (one-point HEX8 with deviatoric hourglass control), --material bilinear (deck: linear
isotropic hardening), perfect (same yield stress, no hardening; Voce card with Q_inf = 0) or
elastic (no plasticity; for the independent elastic check), --interface rough (deck: punch
footprint held in x) or smooth (x free under the punch), --displacement D the punch end
displacement in m (positive downward; deck 2e-6).

The run folder runs/N08/<backend>-<utc stamp>/ holds mesh.inp, resolved.yaml (mesh.file
absolute), variant.json, results/ (npz, float64, every step), probes.csv and run_status.json.
probes.csv has one row per accepted load step (cut-back substeps included), written at the
converged state just before it is archived: time, mean u_y of the punch nodes and its target,
the y reactions of the punch and bottom node sets and the x reactions of the punch and of the
symmetry nodes outside the punch (sum of the internal force over the set, from the residual r = f_int - f_ext
re-evaluated at the converged displacement; half model, one layer of depth t), the largest
residual over free degrees of freedom, the plastic volume (Gauss points with PEEQ above
PLASTIC_PEEQ, weighted by their share of the element volume), the largest PEEQ, and the Newton
status and iterations. SI units.

Examples:
  python tools/run_n08.py --ratio 1 --increments 20 --backend cpu
  python tools/run_n08.py --ratio 4 --grading 4 --increments 80 --backend cuda
  python tools/run_n08.py --ratio 2 --material elastic --increments 4
"""
import argparse
import copy
import datetime
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mesh_n08  # noqa: E402
from run_v04 import (_versions, constrained_mask, engine_commit, numerixweave_commit,  # noqa: E402
                     order_problems, solver_settings)
from vvlib import fem  # noqa: E402
from vvlib.n08 import append_probe  # noqa: E402
from vvlib.v04 import prescribed  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RATIOS = (1, 2, 4, 8)
ELEMENTS = ('hex20', 'hex8', 'hex8_hg')
MATERIALS = ('bilinear', 'perfect', 'elastic')
INTERFACES = ('rough', 'smooth')
# A Gauss point counts as plastic above this PEEQ; far below the yield strain of the deck (2e-5).
PLASTIC_PEEQ = 1e-12


def case_geometry(par):
    """(W, H, a) in m from the case parameters."""
    return float(par['half_width_m']), float(par['height_m']), float(par['punch_half_width_m'])


def punch_drive(deck):
    """The y displacement condition on the punch node set."""
    for bc in deck['boundary_conditions']['dirichlet']:
        if bc['field'] == 'displacement' and bc['region'] == 'punch' and bc.get('components') == ['y']:
            return bc
    raise ValueError('no y displacement condition on punch')


def apply_variant(deck, increments=20, element='hex20', material='bilinear', interface='rough',
                  displacement=None, krylov_maxiter=None, rtol=None):
    """Copy of the deck for one variant. The ramp ends at solver.time.total, which is kept; n_steps
    and dt change. Output is npz at every step."""
    if element not in ELEMENTS or material not in MATERIALS or interface not in INTERFACES:
        raise ValueError(f'unknown variant {element!r}, {material!r}, {interface!r}')
    n = int(increments)
    if n < 1:
        raise ValueError('increments must be positive')
    d = copy.deepcopy(deck)
    m = d['mesh']
    m.pop('integration', None)
    m.pop('hourglass_control', None)
    if element == 'hex20':
        m['element_type'] = 'hex20'
    elif element == 'hex8':
        m['element_type'], m['integration'] = 'hex8', 'full'
    else:
        m['element_type'], m['integration'], m['hourglass_control'] = 'hex8', 'reduced', 'deviatoric_fluctuation'
    t = d['solver']['time']
    total = float(t['total'])
    drive = punch_drive(d)['value']
    if abs(float(drive['t_end']) - total) > 1e-12 * total:
        raise ValueError('the punch ramp must end at solver.time.total')
    t['n_steps'], t['dt'] = n, total / n
    if displacement is not None:
        if not float(displacement) > 0:
            raise ValueError('the punch displacement is given positive downward')
        drive['end'] = -float(displacement)
    mat = d['materials'][0]
    if material == 'perfect':
        sigma0 = float(mat['Plastic']['sigma0'])
        mat['type'] = 'VoceHardening'
        # T_ref is optional in the schema but the material factory reads it; alpha = 0 makes it inert.
        mat['Plastic'] = dict(sigma0=sigma0, Q_inf=0.0, b=0.0, m=0.0, edot0=1.0, alpha=0.0, T_ref=293.0)
    elif material == 'elastic':
        mat['type'] = 'Elastic'
        mat.pop('Plastic', None)
        mat.pop('Thermal', None)
        d['output']['fields'] = [f for f in d['output']['fields'] if f != 'peeq']
    if interface == 'smooth':
        d['boundary_conditions']['dirichlet'] = [
            bc for bc in d['boundary_conditions']['dirichlet']
            if not (bc['region'] == 'punch' and bc.get('components') == ['x'])]
    mech = d['solver']['mechanical']
    if krylov_maxiter is not None:
        mech['nk_krylov_maxiter'] = int(krylov_maxiter)
    if rtol is not None:
        mech['rtol'] = float(rtol)
    d['output']['format'] = 'npz'
    d['output']['frequency'] = 1
    return d


def mesh_element(element):
    """Mesh brick type of a driver element variant."""
    return 'hex20' if element == 'hex20' else 'hex8'


def element_volumes(mesh):
    """Element volumes (E,) in m^3 from the corner nodes."""
    xi, w = fem.gauss_points()
    _, detJ, _ = fem.geometry(mesh.coords[mesh.corners], xi)
    return (detJ * w).sum(axis=1)


def plastic_zone(peeq, volumes, tol=PLASTIC_PEEQ):
    """Plastic volume (m^3), number of plastic points and largest PEEQ from Gauss point PEEQ of
    any shape with E rows (E, Q[, 1]). Each point carries the volume of its element over Q, which
    is exact for the rectangular bricks of mesh_n08 (constant Jacobian per element) whatever the
    order in which the solver stores the points. (None, None, None) when the sizes do not fit."""
    pq = np.asarray(peeq, dtype=float)
    E = len(volumes)
    if pq.size == 0 or pq.size % E:
        return None, None, None
    pq = pq.reshape(E, -1)
    hot = pq > tol
    share = np.broadcast_to((volumes / pq.shape[1])[:, None], pq.shape)
    return float(share[hot].sum()), int(hot.sum()), float(pq.max())


class Probe:
    """Per accepted load step reactions, residual and plastic zone, appended to probes.csv.
    Installed on the strategy's _archive_state, so it runs at the converged state before the
    archive."""

    def __init__(self, manager, deck, mesh, path):
        self.mgr = manager
        self.strategy = manager.strategy
        self.path = Path(path)
        self.sets = {k: mesh.nsets[k] for k in ('punch', 'bottom')}
        # The punch corner on x = 0 belongs to both sets; it counts once, in the punch.
        self.sets['sym_x'] = np.setdiff1d(mesh.nsets['sym_x'], mesh.nsets['punch'])
        self.free = ~constrained_mask(deck, mesh)
        self.drive = punch_drive(deck)['value']
        self.volumes = element_volumes(mesh)
        self.count = 0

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
        pq = self._read(sim, 'PEEQ')
        plastic_v, plastic_n, max_pq = (None, None, None) if pq is None else plastic_zone(pq, self.volumes)
        diag = getattr(st, '_last_newton_diagnostics', {}) or {}
        self.count += 1
        p, b, s = self.sets['punch'], self.sets['bottom'], self.sets['sym_x']
        append_probe(self.path, dict(
            probe=self.count, step=int(st._step_count), time_s=t, dt_s=float(st._dt),
            u_punch_m=float(u[p, 1].mean()), u_punch_target_m=prescribed(self.drive, t),
            reaction_punch_y_N=float(f[p, 1].sum()), reaction_bottom_y_N=float(f[b, 1].sum()),
            reaction_punch_x_N=float(f[p, 0].sum()), reaction_sym_x_N=float(f[s, 0].sum()),
            free_residual_max_N=float(np.abs(f[self.free]).max()) if self.free.any() else 0.0,
            plastic_volume_m3=plastic_v, plastic_points=plastic_n, max_peeq=max_pq,
            newton_status=diag.get('status', ''), newton_iterations=diag.get('iters')))

    def install(self):
        original = self.strategy._archive_state

        def archive_with_probe():
            self.record()
            original()

        self.strategy._archive_state = archive_with_probe


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('--backend', choices=['cpu', 'cuda'], default='cpu')
    P.add_argument('--ratio', type=int, choices=RATIOS, default=1)
    P.add_argument('--grading', type=float, default=1.0, help='largest over smallest cell per zone (>= 1)')
    P.add_argument('--increments', type=int, default=20)
    P.add_argument('--element', choices=ELEMENTS, default='hex20')
    P.add_argument('--material', choices=MATERIALS, default='bilinear')
    P.add_argument('--interface', choices=INTERFACES, default='rough')
    P.add_argument('--displacement', type=float, default=None, help='punch end displacement in m, downward')
    P.add_argument('--krylov-maxiter', type=int, default=None)
    P.add_argument('--rtol', type=float, default=None, help='Newton relative tolerance (default: deck)')
    P.add_argument('--dry-run', action='store_true', help='write and validate the run folder, do not run')
    P.add_argument('--root', type=Path, default=ROOT)
    a = P.parse_args(argv)

    from vvlib.common import load_case
    root = a.root.resolve()
    par = load_case(root / 'cases' / 'N08.yaml')['parameters']
    base = yaml.safe_load((root / 'inputs' / 'N08.yaml').read_text())
    try:
        d = apply_variant(base, a.increments, a.element, a.material, a.interface, a.displacement,
                          a.krylov_maxiter, a.rtol)
    except ValueError as e:
        P.error(str(e))
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run = root / 'runs' / 'N08' / (a.backend + '-' + stamp)
    run.mkdir(parents=True, exist_ok=False)
    W, H, A = case_geometry(par)
    try:
        mesh, info = mesh_n08.write(run / 'mesh.inp', W, H, A, a.ratio, a.grading, mesh_element(a.element))
    except ValueError as e:
        P.error(str(e))
    d['mesh']['file'] = str((run / 'mesh.inp').resolve())
    d['output']['directory'] = str((run / 'results').resolve())

    from tifem.Sim_managers.config.loader import ConfigLoader
    ConfigLoader.from_dict(copy.deepcopy(d))
    (run / 'resolved.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    variant = dict(ratio=a.ratio, grading=a.grading, increments=a.increments, element=a.element,
                   material=a.material, interface=a.interface,
                   displacement_m=-float(punch_drive(d)['value']['end']), backend=a.backend, mesh=info,
                   mesh_nodes=len(mesh.coords), mesh_elements=len(mesh.conn), solver=solver_settings(d),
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
    problems = order_problems(mgr.position.to_numpy(), icon, mesh, 1.0)
    if problems:
        raise SystemExit('; '.join(problems))
    variant.update(connectivity='identical, node order included', strategy=type(mgr.strategy).__name__)
    (run / 'variant.json').write_text(json.dumps(variant, indent=2) + '\n')
    probe = Probe(mgr, d, mesh, run / 'probes.csv')
    probe.install()
    status = dict(completed=False, error=None, solver=variant['solver'],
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
