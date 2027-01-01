"""Run the plate-impact spall case V07 for one study variant and record a free-face probe.

The variant is the element size --h (m), the stable-step factor --cfl (solver.time.cfl_factor,
which scales the mechanical and the damage step limits) and the probe stride --probe-every
(solver steps). The run folder <root>/runs/V07/<backend>-<utc stamp>/ holds:
- mesh_h<h>.inp: the column written by mesh_v07.py (absolute path in resolved.yaml);
- resolved.yaml: inputs/V07.yaml with the mesh, output directory, npz output format and the
  variant applied, nothing else changed;
- results/: npz step folders at the deck's output time interval (float64);
- probes.csv: at t = 0, every --probe-every steps and at the last step: time (s), step size (s),
  mean z velocity of the free face (target rear face, m/s), largest nodal damage and its node
  height (m), largest damage in the flyer, smallest damage, largest damage decrease at any node
  since the previous sample, kinetic energy of the lumped nodal masses (J) and the integral of
  the EOS internal energy per reference volume (J, NaN when the solver does not hold it);
- probe.json: the variant, mesh sizes, lumped mass total and run completion.
Time zero is the impact: at t = 0 the flyer moves at V, is already in contact with the target and
the shared interface nodes move at V/2.

Example: python tools/run_v07.py --h 4e-6 --cfl 0.6 --backend cpu
"""
import argparse
import csv
import datetime
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mesh_v07  # noqa: E402

PROBE_COLUMNS = ('sample', 'solver_step', 'time_s', 'dt_s', 'v_free_face_m_s', 'phi_max', 'z_phi_max_m',
                 'phi_max_flyer', 'phi_min', 'phi_decrease_max', 'kinetic_energy_J', 'eos_internal_energy_J')


def build_deck(root, run, h, cfl, total, interval):
    """Deck dict of inputs/V07.yaml with the variant applied, and the mesh dict."""
    d = yaml.safe_load((root / 'inputs' / 'V07.yaml').read_text())
    tag = f'{h * 1e6:g}'.replace('.', 'p')
    mesh_file = run / f'mesh_h{tag}um.inp'
    mesh = mesh_v07.write(mesh_file, h)
    d['mesh']['file'] = str(mesh_file.resolve())
    d['output']['directory'] = str((run / 'results').resolve())
    d['output']['format'] = 'npz'
    if interval is not None:
        d['output']['time_interval'] = float(interval)
    if cfl is not None:
        d['solver']['time']['cfl_factor'] = float(cfl)
    if total is not None:
        d['solver']['time']['total'] = float(total)
    return d, mesh


def attach_probe(manager, mesh, every, total):
    """Wrap the strategy step so the probe samples after every `every`-th step and at the end.
    Returns the list the rows are appended to. Fields are read in original mesh order."""
    from tifem.Sim_managers.strategies._output_fields import mesh_order_numpy

    strategy = manager.strategy
    original = strategy._step
    n_nodes = len(mesh['coords'])
    z = mesh['coords'][:, 2]
    free, flyer = mesh['nsets']['free_face'], mesh['nsets']['flyer']
    volume = mesh['h'] ** 3 * len(mesh['conn'])
    has_eint = manager.fields.has_field('E_int_eos') and manager.fields.has_field('Vol0')
    state = {'n': 0, 'phi_prev': None, 'mass': None}
    rows = []

    def read(name):
        return np.asarray(mesh_order_numpy(manager, name), dtype=np.float64)

    def eos_energy():
        if not has_eint:
            return math.nan
        e, vol = read('E_int_eos'), read('Vol0')
        if e.shape != vol.shape or not vol.sum() > 0:
            return math.nan
        # Vol0 holds det(J) per Gauss point; the rule has equal weights, fixed by the mesh volume.
        return float(np.sum(e * vol) * volume / vol.sum())

    def sample(t, dt, solver_step):
        if state['mass'] is None:
            state['mass'] = read('Mass').reshape(n_nodes, -1)[:, 0]
        v = read('Velocity').reshape(n_nodes, 3)
        phi = read('Phi').reshape(n_nodes)
        prev = state['phi_prev']
        dec = math.nan if prev is None else float(np.max(prev - phi))
        state['phi_prev'] = phi.copy()
        k = int(np.argmax(phi))
        ke = 0.5 * float(np.sum(state['mass'] * np.sum(v * v, axis=1)))
        rows.append((state['n'], solver_step, float(t), float(dt), float(v[free, 2].mean()), float(phi[k]),
                     float(z[k]), float(phi[flyer].max()), float(phi.min()), dec, ke, eos_energy()))

    def step():
        if not rows:
            sample(float(getattr(strategy, '_time', 0.0)), math.nan, 0)
        result = original()
        state['n'] += 1
        if state['n'] % every == 0 or result.time >= total * (1.0 - 1e-12):
            sample(result.time, result.dt, int(result.step))
        return result

    strategy._step = step
    return rows, state


def write_probes(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(PROBE_COLUMNS)
        for r in rows:
            w.writerow([repr(x) if isinstance(x, float) else x for x in r])


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('--h', type=float, required=True, help='element size in m (case: 4e-6, 2e-6, 1e-6)')
    P.add_argument('--cfl', type=float, default=None, help='solver.time.cfl_factor (deck: 0.6; case: 0.6 or 0.3)')
    P.add_argument('--probe-every', type=int, default=10, help='probe stride in solver steps (default 10)')
    P.add_argument('--total', type=float, default=None, help='end time in s (deck: 1e-6)')
    P.add_argument('--output-interval', type=float, default=None, help='field output interval in s (deck: 2.5e-8)')
    P.add_argument('--backend', choices=['cpu', 'cuda'], default='cpu')
    P.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    a = P.parse_args(argv)
    if a.probe_every < 1:
        P.error('--probe-every must be at least 1')

    import taichi as ti
    from tifem.Sim_managers.config.loader import ConfigLoader
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    root = a.root.resolve()
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run = root / 'runs' / 'V07' / (a.backend + '-' + stamp)
    run.mkdir(parents=True, exist_ok=False)
    d, mesh = build_deck(root, run, a.h, a.cfl, a.total, a.output_interval)
    ConfigLoader.from_dict(d)
    ti.init(arch=getattr(ti, a.backend), default_fp=ti.f64, enable_fallback=False)
    (run / 'resolved.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    total = float(d['solver']['time']['total'])
    info = dict(h_m=a.h, cfl_factor=float(d['solver']['time']['cfl_factor']), probe_every_steps=a.probe_every,
                total_s=total, output_interval_s=float(d['output']['time_interval']), backend=a.backend,
                mesh_file=d['mesh']['file'], n_nodes=len(mesh['coords']), n_elements=len(mesh['conn']),
                n_flyer_cells=mesh['n_f'], n_target_cells=mesh['n_t'],
                free_face_nodes=[int(i) for i in mesh['nsets']['free_face']])
    print('Run path', run, flush=True)

    manager = UnifiedSimManager(config=ConfigLoader.load(run / 'resolved.yaml'))
    rows, state = attach_probe(manager, mesh, a.probe_every, total)
    wall = time.time()
    completed = False
    try:
        manager.run()
        completed = True
    finally:
        write_probes(run / 'probes.csv', rows)
        mass = state['mass']
        info.update(completed=completed, wall_s=time.time() - wall, probe_samples=len(rows),
                    solver_steps=state['n'], lumped_mass_total_kg=None if mass is None else float(mass.sum()),
                    strategy=type(manager.strategy).__name__)
        (run / 'probe.json').write_text(json.dumps(info, indent=2) + '\n')
        print(f'probe: {run / "probes.csv"} ({len(rows)} samples, {state["n"]} steps)', flush=True)


if __name__ == '__main__':
    main()
