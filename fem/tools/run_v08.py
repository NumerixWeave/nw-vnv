"""Run the expanding cylinder with coupled damage, case V08, for one deck and study variant.

Decks: quick (inputs/V08_quick.yaml, 2-D plane-strain slab), 3d (inputs/V08_3d.yaml) and
subcycled (inputs/V08_subcycled.yaml, the 3d deck with damage subcycling). The variant is the
element size --h (m; quick 25e-6, 3d 10e-6 by default), the shell height --height (3-D decks,
default 1e-3 m), the yield-scatter seed --seed, the stable-step factor --cfl and the end time
--total. --yield-field-cell C replaces the solver's per-element yield draw by one random field
on a Cartesian background grid of cell C (m) that every mesh samples at its element centroids,
so meshes of a refinement study share one realization (see mapped_yield_field).

The run folder <root>/runs/V08/<backend>-<deck>-<utc stamp>/ holds:
- mesh.inp: the quarter ring written by mesh_v08.py (absolute path in resolved.yaml);
- resolved.yaml: the deck with the mesh, output directory, npz output and the variant applied;
- results/: npz step folders at the deck's output time interval (float64), and, when the deck
  enables erosion, the solver's erosion_log.csv;
- probes.csv: one row at t = 0, every --probe-every steps, at the last step and, on steps where
  elements are eroded, one row of kind 1 holding the probe velocities read just before the
  erosion pass (so a probe node that the pass freezes keeps its last free value). Columns:
    kind                0 periodic, 1 before an erosion pass
    solver_step, time_s, dt_s
    solver_wall_s       wall time spent inside the solver steps so far (probe reads excluded)
    damage_sweeps       damage sweeps so far (one per step without subcycling)
    v_r_p<k>_m_s        radial velocity of the five seeded outer probe nodes, (x . v) / |x| in
                        the x-y plane with x the current position
    frozen_p<k>         1 when the erosion pass has frozen probe node k (no live element left)
    d_t_max, d_s_max, d_max, d_t_mean, d_s_mean
                        largest and mean nodal spall, shear and combined damage
                        d = 1 - (1 - d_t)(1 - d_s)
    d_t_decrease_max, d_s_decrease_max
                        largest nodal drop of each damage field since the previous row
    kinetic_energy_J    erosion ledger kinetic energy, or 1/2 sum m |v|^2 without erosion
    n_eroded, n_deleted, eroded_mass_kg
                        eroded elements, elements in state 2, and rho times the reference
                        volume of the eroded elements
    E_int_live_J, E_int_eroded_J, E_kin_eroded_J, ledger_balance_rel
                        erosion ledger terms (NaN without erosion)
- probe.json: the variant, mesh sizes, probe nodes, solver and engine commits, completion, wall
  times split into solver and probe work, step and sweep counts, the erosion events and which
  stable-step estimate the solver used (stable_step_frequency);
- solver.log: the tifem log lines of the run (INFO and above);
- yield_field.npy: the per-element yield multiplier the solver held after setup.

--stop-after N stops after N solver steps (a partial run: probe.json completed is false and
stop_after is set); use it for smoke checks only.

Examples:
  python tools/run_v08.py --deck quick --h 125e-6 --stop-after 5 --backend cpu
  python tools/run_v08.py --deck 3d --h 125e-6 --height 2.5e-4 --stop-after 3 --backend cpu
  python tools/run_v08.py --deck subcycled --backend cuda
"""
import argparse
import csv
import datetime
import json
import logging
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mesh_v08  # noqa: E402
from vvlib.v08 import element_volumes  # noqa: E402

DECKS = {'quick': 'V08_quick', '3d': 'V08_3d', 'subcycled': 'V08_subcycled'}
DEFAULT_H = {'quick': 25e-6, '3d': 10e-6, 'subcycled': 10e-6}
DEFAULT_HEIGHT_3D = 1e-3
N_PROBES = 5
PROBE_SEED = 5
PROBE_COLUMNS = (('kind', 'solver_step', 'time_s', 'dt_s', 'solver_wall_s', 'damage_sweeps')
                 + tuple(f'v_r_p{k}_m_s' for k in range(N_PROBES)) + tuple(f'frozen_p{k}' for k in range(N_PROBES))
                 + ('d_t_max', 'd_s_max', 'd_max', 'd_t_mean', 'd_s_mean', 'd_t_decrease_max', 'd_s_decrease_max',
                    'kinetic_energy_J', 'n_eroded', 'n_deleted', 'eroded_mass_kg', 'E_int_live_J', 'E_int_eroded_J',
                    'E_kin_eroded_J', 'ledger_balance_rel'))
# Log text of the solver when its assembled stable-step estimate fails and it falls back to the
# smaller limit of a single free element.
FALLBACK_TEXT = 'largest frequency of the mesh could not be estimated'
FALLBACK_DEFORMED_TEXT = 'largest frequency of the deformed mesh could not be estimated'


class StopAfter(Exception):
    """Raised inside the step wrapper to end a --stop-after run."""


def probe_nodes(coords, outer):
    """Five seeded outer-surface node rows at the axial mid-plane (the lower face of a one-layer
    slab), chosen as demo fem/26 chooses them (numpy default_rng(5), no replacement, sorted)."""
    z = coords[outer, 2]
    z_mid = z[np.argmin(np.abs(z - 0.5 * (z.min() + z.max())))]
    layer = outer[np.isclose(z, z_mid)]
    rng = np.random.default_rng(PROBE_SEED)
    return np.sort(rng.choice(layer, size=min(N_PROBES, layer.size), replace=False))


def mapped_yield_field(coords, conn, cell, seed, halfwidth, height):
    """Per-element yield multipliers sampled from one random field: a Cartesian grid of cubes of
    edge `cell` (m) over 0 <= x, y <= R_o and 0 <= z <= height, each holding a uniform draw on
    [1 - halfwidth, 1 + halfwidth] (numpy default_rng(seed), grid in C order x, y, z). An element
    takes the value of the cube containing its centroid, so any mesh of the same body samples
    the same realization."""
    if not cell > 0:
        raise ValueError('the yield field cell must be positive')
    shape = (int(math.ceil(mesh_v08.R_OUTER / cell)),) * 2 + (max(1, int(math.ceil(height / cell))),)
    grid = 1.0 + halfwidth * (2.0 * np.random.default_rng(seed).random(shape) - 1.0)
    c = coords[conn].mean(axis=1)
    idx = [np.clip(np.floor(c[:, i] / cell).astype(np.int64), 0, shape[i] - 1) for i in range(3)]
    return grid[idx[0], idx[1], idx[2]], shape


SUBCYCLING = dict(enabled=True, max_substeps=32, max_damage_increment=0.05)


def build_deck(root, run, deck_key, h, height, nz, seed, cfl, total, interval, subcycle=False):
    """Deck dict of the chosen input with the variant applied, and the mesh dict."""
    d = yaml.safe_load((root / 'inputs' / f'{DECKS[deck_key]}.yaml').read_text())
    if deck_key == 'quick':
        if height is not None:
            raise ValueError('the quick deck is a one-element slab; --height applies to the 3-D decks')
        mesh = mesh_v08.write(run / 'mesh.inp', h, nz if nz is not None else 1, None)
    else:
        mesh = mesh_v08.write(run / 'mesh.inp', h, nz, DEFAULT_HEIGHT_3D if height is None else height)
    d['mesh']['file'] = str((run / 'mesh.inp').resolve())
    d['output']['directory'] = str((run / 'results').resolve())
    d['output']['format'] = 'npz'
    if interval is not None:
        d['output']['time_interval'] = float(interval)
    if cfl is not None:
        d['solver']['time']['cfl_factor'] = float(cfl)
    if total is not None:
        d['solver']['time']['total'] = float(total)
    if seed is not None:
        d['materials'][0]['yield_scatter_seed'] = int(seed)
    if subcycle:
        d['solver']['time']['damage_subcycling'] = dict(SUBCYCLING)
    return d, mesh


def numerixweave_commit():
    """git HEAD of the source checkout tifem is imported from, or None (also for an installed
    package under site-packages)."""
    try:
        import importlib.util
        where = Path(importlib.util.find_spec('tifem').origin).resolve().parent
        if 'site-packages' in where.parts:
            return None
        out = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=where, capture_output=True, text=True, timeout=10)
    except Exception:
        return None
    return out.stdout.strip() or None if out.returncode == 0 else None


def engine_info():
    """(version string, commit) the taichi build reports; None where not available."""
    try:
        import taichi
        return '.'.join(map(str, taichi.__version__)), str(taichi._lib.core.get_commit_hash()) or None
    except Exception:
        return None, None


def order_problems(manager, mesh):
    """Differences between the solver's reference node positions and connectivity and the mesh."""
    from tifem.Sim_managers.strategies._output_fields import mesh_order_numpy

    out = []
    pos = mesh_order_numpy(manager, 'position')
    if pos is not None:
        pos = np.asarray(pos, dtype=float).reshape(-1, 3)
        scale = float(np.ptp(mesh['coords'], axis=0).max())
        if pos.shape != mesh['coords'].shape or not np.abs(pos - mesh['coords']).max() <= 1e-9 * scale:
            out.append('solver node positions differ from the mesh node order')
    icon = mesh_order_numpy(manager, 'ICON')
    if icon is not None:
        icon = np.asarray(icon).reshape(len(mesh['conn']), -1)[:, :8]
        if not np.array_equal(icon.astype(np.int64), mesh['conn']):
            out.append('solver connectivity differs from the mesh connectivity')
    return out


class Probe:
    """Samples the probe row set described in the module docstring around the strategy step."""

    def __init__(self, manager, mesh, nodes, every, total, rho, stop_after=None, single_until=0.0):
        from tifem.Sim_managers.strategies._output_fields import mesh_order_numpy

        self.read = lambda name: np.asarray(mesh_order_numpy(manager, name), dtype=np.float64)
        self.manager, self.strategy = manager, manager.strategy
        self.nodes = [int(n) for n in nodes]
        self.X = mesh['coords'][nodes]
        self.n_nodes = len(mesh['coords'])
        self.every, self.total, self.stop_after = every, total, stop_after
        self.mass_e = rho * element_volumes(mesh['coords'], mesh['conn'])
        # The strategy builds its erosion driver when the run starts (see step()).
        self.erosion = None
        self.subcycling = getattr(self.strategy, '_subcycling', None) is not None
        self.single_until = single_until
        self.rows, self.n, self.sweeps = [], 0, 0
        self.solver_wall = self.probe_wall = 0.0
        # The first step carries the kernel compilation.
        self.first_step_wall = None
        self.pass_reads = 0.0
        self.prev = None
        self.mass = None
        self.pre = None
        self.time, self.dt = 0.0, math.nan

    def _probe_state(self):
        u = np.array([self.manager.Displacement[n].to_numpy() for n in self.nodes])
        v = np.array([self.manager.Velocity[n].to_numpy() for n in self.nodes])
        x = self.X + u
        return (x[:, :2] * v[:, :2]).sum(axis=1) / np.linalg.norm(x[:, :2], axis=1)

    def _frozen(self):
        if self.erosion is None:
            return [0] * len(self.nodes)
        orphans = np.asarray(self.erosion.orphans)
        return [int(bool(orphans[n])) for n in self.nodes]

    def _erosion_terms(self):
        nan = math.nan
        if self.erosion is None:
            return None, 0, 0, 0.0, nan, nan, nan, nan
        e = self.erosion.energies()
        state = np.asarray(self.erosion.mech.erosion_state())
        n_er = int(np.count_nonzero(state))
        return (float(e['KE']), n_er, int(np.count_nonzero(state == 2)), float(self.mass_e[state != 0].sum()),
                float(e['E_int_live']), float(e['E_int_eroded']), float(e['E_kin_eroded']),
                float(e['balance_rel']))

    def sample(self, kind=0, v_r=None, frozen=None):
        t0 = time.perf_counter()
        d_t = self.read('Phi').reshape(-1)
        d_s = self.read('Phi_shear').reshape(-1)
        d = 1.0 - (1.0 - d_t) * (1.0 - d_s)
        if self.prev is None:
            dec_t = dec_s = math.nan
        else:
            dec_t, dec_s = float(np.max(self.prev[0] - d_t)), float(np.max(self.prev[1] - d_s))
        self.prev = (d_t.copy(), d_s.copy())
        if self.mass is None:
            self.mass = self.read('Mass').reshape(self.n_nodes, -1)[:, 0]
        ke, n_er, n_del, m_er, e_live, e_ero, e_kin, bal = self._erosion_terms()
        if ke is None:
            v = self.read('Velocity').reshape(self.n_nodes, 3)
            ke = 0.5 * float(np.sum(self.mass * np.sum(v * v, axis=1)))
        if v_r is None:
            v_r = self._probe_state()
        if frozen is None:
            frozen = self._frozen()
        self.rows.append([kind, self.n, self.time, self.dt, self.solver_wall, self.sweeps, *map(float, v_r),
                          *frozen, float(d_t.max()), float(d_s.max()), float(d.max()), float(d_t.mean()),
                          float(d_s.mean()), dec_t, dec_s, ke, n_er, n_del, m_er, e_live, e_ero, e_kin, bal])
        self.probe_wall += time.perf_counter() - t0

    def attach(self):
        original = self.strategy._step
        settings = getattr(self.strategy, '_subcycling', None)
        # One damage sub-step per step: the damage limit then sizes the step, as without subcycling.
        single = settings.model_copy(update={'max_substeps': 1}) if self.single_until > 0.0 else settings

        def step():
            if self.single_until > 0.0:
                now = float(getattr(self.strategy, '_time', 0.0))
                self.strategy._subcycling = single if now < self.single_until else settings
            if not self.rows:
                self.erosion = getattr(self.strategy, '_erosion', None)
                if self.erosion is not None:
                    wrap_pass(self.erosion)
                self.time = float(getattr(self.strategy, '_time', 0.0))
                self.sample()
            t0 = time.perf_counter()
            self.pass_reads = 0.0
            result = original()
            # The probe reads before an erosion pass run inside the step; they are probe work.
            dt_wall = time.perf_counter() - t0 - self.pass_reads
            self.solver_wall += dt_wall
            if self.n == 0:
                self.first_step_wall = dt_wall
            self.n += 1
            self.time, self.dt = float(result.time), float(result.dt)
            last = getattr(self.strategy, '_last_subcycle', None) if self.subcycling else None
            self.sweeps += int(last[0]) if last else 1
            if self.pre is not None:
                # Erosion pass of this step deleted elements: the velocities read before it.
                self.sample(kind=1, v_r=self.pre[0], frozen=self.pre[1])
                self.pre = None
            stop = self.stop_after is not None and self.n >= self.stop_after
            if self.n % self.every == 0 or result.time >= self.total * (1.0 - 1e-12) or stop:
                self.sample()
            if stop:
                raise StopAfter(f'stopped as requested after {self.n} solver steps')
            return result

        def wrap_pass(driver):
            original_pass = driver.pass_

            def pass_(*args, **kwargs):
                t0 = time.perf_counter()
                before = (self._probe_state(), self._frozen())
                spent = time.perf_counter() - t0
                self.probe_wall += spent
                self.pass_reads += spent
                n_new = original_pass(*args, **kwargs)
                if n_new:
                    self.pre = before
                return n_new

            driver.pass_ = pass_

        self.strategy._step = step


def write_probes(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(PROBE_COLUMNS)
        for r in rows:
            w.writerow([repr(x) if isinstance(x, float) else x for x in r])


def stable_step_record(log_text, erosion):
    """Which stable-step estimate the solver used, from its log: the fallback warnings and the
    solver's own lines naming the limit that governs the step."""
    fell_back = FALLBACK_TEXT in log_text
    governs = [line.split(': ', 1)[-1] for line in log_text.splitlines()
               if 'initialized: dt=' in line or 'governs from step' in line]
    return dict(governing_lines=governs, initial_mesh='single free element (fallback)' if fell_back else 'assembled mesh estimate',
                fallback_logged=fell_back, deformed_mesh_fallback_logged=FALLBACK_DEFORMED_TEXT in log_text,
                erosion_caps_with_free_element=bool(erosion),
                note='with erosion enabled the solver takes the smaller of the assembled estimate and the '
                     'single free element limit' if erosion else '')


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('--deck', choices=sorted(DECKS), required=True)
    P.add_argument('--h', type=float, default=None, help='element size in m (quick 25e-6, 3-D 10e-6)')
    P.add_argument('--height', type=float, default=None, help='shell height in m (3-D decks, default 1e-3)')
    P.add_argument('--nz', type=int, default=None, help='axial elements (default: height / h)')
    P.add_argument('--seed', type=int, default=None, help='yield_scatter_seed (deck: 20230105)')
    P.add_argument('--yield-field-cell', type=float, default=None,
                   help='sample one background random field of this cell size (m) instead of the per-element draw')
    P.add_argument('--cfl', type=float, default=None, help='solver.time.cfl_factor (deck: 0.5)')
    P.add_argument('--subcycle', action='store_true',
                   help='damage subcycling with the settings of V08_subcycled.yaml (for the quick deck)')
    P.add_argument('--single-substep-until', type=float, default=0.0, metavar='T',
                   help='before time T (s) take one damage sub-step per step, so the damage limit sizes the step')
    P.add_argument('--total', type=float, default=None, help='end time in s (quick 4.5e-6, 3-D 4e-6)')
    P.add_argument('--output-interval', type=float, default=None, help='field output interval in s')
    P.add_argument('--probe-every', type=int, default=20, help='probe stride in solver steps (default 20)')
    P.add_argument('--stop-after', type=int, default=None, help='stop after this many solver steps (smoke)')
    P.add_argument('--backend', choices=['cpu', 'cuda'], default='cpu')
    P.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    a = P.parse_args(argv)
    if a.probe_every < 1:
        P.error('--probe-every must be at least 1')
    if a.stop_after is not None and a.stop_after < 1:
        P.error('--stop-after must be at least 1')
    if a.single_substep_until < 0.0:
        P.error('--single-substep-until must not be negative')
    if a.single_substep_until > 0.0 and not (a.subcycle or a.deck == 'subcycled'):
        P.error('--single-substep-until needs damage subcycling (--subcycle or --deck subcycled)')

    import taichi as ti
    from tifem.Sim_managers.config.loader import ConfigLoader
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    root = a.root.resolve()
    h = DEFAULT_H[a.deck] if a.h is None else a.h
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run = root / 'runs' / 'V08' / f'{a.backend}-{a.deck}-{stamp}'
    run.mkdir(parents=True, exist_ok=False)
    try:
        d, mesh = build_deck(root, run, a.deck, h, a.height, a.nz, a.seed, a.cfl, a.total, a.output_interval,
                             a.subcycle)
    except ValueError as e:
        P.error(str(e))
    ConfigLoader.from_dict(d)
    (run / 'resolved.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    log = logging.getLogger('tifem')
    log.setLevel(logging.INFO)
    handler = logging.FileHandler(run / 'solver.log')
    handler.setFormatter(logging.Formatter('%(asctime)s %(name)s %(levelname)s: %(message)s'))
    log.addHandler(handler)
    ti.init(arch=getattr(ti, a.backend), default_fp=ti.f64, enable_fallback=False)
    mat = d['materials'][0]
    total = float(d['solver']['time']['total'])
    version, commit = engine_info()
    info = dict(case='V08', deck=DECKS[a.deck], h_m=h, height_m=mesh['height'], n_r=mesh['n_r'], n_t=mesh['n_t'],
                n_z=mesh['n_z'], h_radial_m=mesh['h_r'], cfl_factor=float(d['solver']['time']['cfl_factor']),
                total_s=total, output_interval_s=float(d['output']['time_interval']), probe_every_steps=a.probe_every,
                stop_after=a.stop_after, backend=a.backend, mesh_file=d['mesh']['file'],
                n_nodes=len(mesh['coords']), n_elements=len(mesh['conn']),
                yield_scatter_seed=mat.get('yield_scatter_seed'),
                yield_scatter_halfwidth=float(mat.get('yield_scatter_halfwidth', 0.0)),
                yield_field_cell_m=a.yield_field_cell,
                damage_subcycling=bool(d['solver']['time'].get('damage_subcycling', {}).get('enabled', False)),
                single_substep_until_s=a.single_substep_until,
                erosion=bool(d['physics']['damage'].get('erosion', {}).get('enabled', False)),
                numerixweave_commit=numerixweave_commit(), taichi_version=version, taichi_commit=commit)
    print('Run path', run, flush=True)

    manager = UnifiedSimManager(config=ConfigLoader.load(run / 'resolved.yaml'))
    problems = order_problems(manager, mesh)
    if problems:
        raise RuntimeError('; '.join(problems))
    if a.yield_field_cell is not None:
        field = getattr(manager, 'yield_scale_by_elem', None)
        if field is None:
            raise RuntimeError('the solver holds no per-element yield scatter field to replace')
        values, grid = mapped_yield_field(mesh['coords'], mesh['conn'], a.yield_field_cell,
                                          int(mat['yield_scatter_seed']), info['yield_scatter_halfwidth'],
                                          mesh['height'])
        field.from_numpy(values)
        info['yield_field_grid'] = list(grid)
    held = getattr(manager, 'yield_scale_by_elem', None)
    if held is not None:
        y = np.asarray(held.to_numpy(), dtype=np.float64)
        np.save(run / 'yield_field.npy', y)
        info['yield_field_stats'] = dict(min=float(y.min()), max=float(y.max()), mean=float(y.mean()),
                                         std=float(y.std()))
    nodes = probe_nodes(mesh['coords'], mesh['nsets']['outer'])
    info['probe_nodes'] = [int(n) for n in nodes]
    info['probe_reference_xyz_m'] = mesh['coords'][nodes].tolist()
    probe = Probe(manager, mesh, nodes, a.probe_every, total, float(mat['Physical']['rho']), a.stop_after,
                  a.single_substep_until)
    probe.attach()
    wall = time.time()
    completed, stopped, error = False, False, None
    try:
        manager.run()
        completed = True
    except StopAfter as e:
        stopped, error = True, str(e)
    except Exception as e:
        error = f'{type(e).__name__}: {e}'
        raise
    finally:
        handler.flush()
        write_probes(run / 'probes.csv', probe.rows)
        erosion = probe.erosion
        info.update(completed=completed, stopped_by_request=stopped, error=error, wall_s=time.time() - wall,
                    solver_wall_s=probe.solver_wall, first_step_wall_s=probe.first_step_wall, probe_wall_s=probe.probe_wall, solver_steps=probe.n,
                    damage_sweeps=probe.sweeps, probe_samples=len(probe.rows),
                    last_time_s=probe.time, strategy=type(manager.strategy).__name__,
                    subcycle_redos=int(getattr(manager.strategy, '_subcycle_redos', 0) or 0),
                    erosion_events=list(getattr(erosion, 'events', []) or []),
                    mesh_mass_kg=float(probe.mass_e.sum()),
                    lumped_mass_total_kg=None if probe.mass is None else float(probe.mass.sum()),
                    stable_step_frequency=stable_step_record((run / 'solver.log').read_text(), erosion is not None))
        (run / 'probe.json').write_text(json.dumps(info, indent=2) + '\n')
        log.removeHandler(handler)
        handler.close()
        print(f'probe: {run / "probes.csv"} ({len(probe.rows)} samples, {probe.n} steps, '
              f'{probe.sweeps} damage sweeps)', flush=True)


if __name__ == '__main__':
    main()
