"""Run the Cu-1 Taylor cylinder case V05 for one study variant and record a probe trace.

The variant is the number of elements across the radius --radial (case: 8, 16, 32), the wall
ramp --ramp (s, case: 1e-6, 5e-7, 2.5e-7) and the end time --total (s, case first stop 1e-4).
The quarter model is the default; --full runs the whole cylinder.

HEX8 volumetric treatment: --volumetric standard (default) leaves the deck as shipped, the plain
fully integrated HEX8 of the case pilot. --volumetric fbar writes `volumetric: fbar` and
`fbar_jbar` (--fbar-jbar centroid | volume_average, default centroid) into the deck section
tools/vvlib/v05.py VOLUMETRIC_SECTION, for a run beside the plain one on the same mesh and ramp
(DEV-108). After loading, the driver checks that the solver configuration carries the requested
treatment and stops otherwise, also with --dry-run.

The run folder <root>/runs/V05/<backend>-<utc stamp>/ (with the suffix -fbar for F-bar) holds:
- mesh_r<N>_<quarter|full>.inp: the cylinder in mm written by mesh_v05.py (absolute path in
  resolved.yaml; the deck scales it to m with mesh.scale_factor 0.001);
- resolved.yaml: inputs/V05.yaml with the mesh, output directory and the variant applied; the
  full model drops the two symmetry conditions;
- results/: npz step folders at the deck's output time interval (float64);
- probes.csv: at t = 0, at every step of the wall ramp, every --probe-every steps after it and at
  the last step (columns in PROBE_COLUMNS, SI units, energies and momentum of the model as run);
- probe.json: the variant, mesh sizes, symmetry factor (4 for the quarter model), which stable
  step estimate the solver used, its log lines about the step, the solver and engine commits and
  run completion; `volumetric` and `fbar_jbar` (None for plain), the volumetric fields found in
  the loaded solver configuration (`volumetric_config`) and the solver log lines naming F-bar
  (`volumetric_log`).

Wall work during the ramp: the wall is the only z force on the body, so over one step it does
W = dP_z * (v_face(t_n) + v_face(t_n+1)) / 2, with P_z the z momentum of the lumped nodal masses
and v_face the mean z velocity of the impact face, which the ramp prescribes. After the ramp the
wall stands still and does no work; kinetic energy the contact hold removes from nodes that
reach it shows up in the energy balance, not in the wall work.

Plastic work is estimated from the adiabatic Gauss-point temperature: rho c_p (T - T0) / beta
integrated over the reference volume (2x2x2 rule on the mesh), T0 the deck's initial temperature.

Example: python tools/run_v05.py --radial 8 --ramp 5e-7 --total 1e-4 --backend cuda
         python tools/run_v05.py --radial 8 --ramp 5e-7 --total 1e-4 --backend cuda --volumetric fbar
"""
import argparse
import copy
import csv
import dataclasses
import datetime
import enum
import json
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mesh_v05  # noqa: E402
from vvlib import fem, v05  # noqa: E402
from vvlib.conventions import GAUSS_SIGNS  # noqa: E402

PROBE_COLUMNS = ('sample', 'solver_step', 'time_s', 'dt_s', 'length_m', 'z_min_m', 'z_max_m', 'max_radius_m',
                 'face_radius_m', 'rear_v_z_m_s', 'face_v_z_m_s', 'momentum_z_N_s', 'kinetic_energy_J',
                 'wall_work_J', 'plastic_work_J', 'T_min_K', 'T_max_K', 'peeq_max', 'face_nodes_off_wall')
SYMMETRY_SETS = ('sym_x', 'sym_y')
# Log lines of the explicit strategy about the stable step that probe.json keeps.
STEP_LOG_KEYS = ('largest frequency of the mesh could not be', 'stable up to Courant', 'element shapes changed',
                 'falling back to h_min')
FALLBACK_KEY = 'largest frequency of the mesh could not be'
# Log lines of the solver about the volumetric treatment that probe.json keeps.
VOLUMETRIC_LOG_KEYS = ('F-bar', 'F_bar', 'Fbar', 'fbar', 'FBAR', 'J-bar', 'jbar')


def build_deck(root, run, radial, ramp=None, total=None, interval=None, cfl=None, quarter=True,
               volumetric='standard', fbar_jbar=None):
    """Deck dict of inputs/V05.yaml with the variant applied, and the mesh dict (coordinates in mm)."""
    check_volumetric_choice(volumetric, fbar_jbar)
    d = yaml.safe_load((root / 'inputs' / 'V05.yaml').read_text())
    mesh_file = run / f'mesh_r{radial}_{"quarter" if quarter else "full"}.inp'
    mesh = mesh_v05.write(mesh_file, radial, quarter=quarter)
    d['mesh']['file'] = str(mesh_file.resolve())
    d['output']['directory'] = str((run / 'results').resolve())
    d['output']['format'] = 'npz'
    bcs = d['boundary_conditions']['dirichlet']
    if not quarter:
        d['boundary_conditions']['dirichlet'] = bcs = [b for b in bcs if b['region'] not in SYMMETRY_SETS]
    if ramp is not None:
        wall_bc(d)['value']['t_end'] = float(ramp)
    if total is not None:
        d['solver']['time']['total'] = float(total)
    if interval is not None:
        d['output']['mode'] = 'time_interval'
        d['output']['time_interval'] = float(interval)
    if cfl is not None:
        d['solver']['time']['cfl_factor'] = float(cfl)
    set_volumetric(d, volumetric, fbar_jbar)
    return d, mesh


def check_volumetric_choice(mode, jbar=None):
    """Raise ValueError for an unknown mode or jbar, or a jbar given without F-bar."""
    if mode not in v05.VOLUMETRIC_MODES:
        raise ValueError(f'volumetric {mode!r} is not one of {v05.VOLUMETRIC_MODES}')
    if jbar is not None and mode != 'fbar':
        raise ValueError('fbar_jbar applies to volumetric fbar only')
    if jbar is not None and jbar not in v05.FBAR_JBAR:
        raise ValueError(f'fbar_jbar {jbar!r} is not one of {v05.FBAR_JBAR}')


def set_volumetric(deck, mode, jbar=None):
    """Apply the HEX8 volumetric treatment to the deck in place. 'standard' leaves the deck as
    shipped (plain fully integrated HEX8); 'fbar' writes volumetric and fbar_jbar (default
    centroid) into the section v05.VOLUMETRIC_SECTION."""
    check_volumetric_choice(mode, jbar)
    if mode == 'standard':
        return deck
    sec = deck
    for k in v05.VOLUMETRIC_SECTION:
        sec = sec.setdefault(k, {})
    sec['volumetric'] = 'fbar'
    sec['fbar_jbar'] = jbar or 'centroid'
    return deck


def _as_tree(obj):
    """Mapping or sequence view of a configuration object, or None for a leaf."""
    if isinstance(obj, (dict, list, tuple)):
        return obj
    if isinstance(obj, (str, bytes, int, float, bool, enum.Enum, type)) or obj is None:
        return None
    try:
        if hasattr(obj, 'model_dump'):
            return obj.model_dump()
        if hasattr(obj, '__fields__') and hasattr(obj, 'dict'):
            return obj.dict()
    except Exception:
        pass
    if dataclasses.is_dataclass(obj):
        return {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}
    if hasattr(obj, '__dict__'):
        return {k: v for k, v in vars(obj).items() if not k.startswith('_')}
    return None


def config_values(obj, name, path='', depth=0, seen=None):
    """(path, value) of every field called `name` in a loaded solver configuration: pydantic
    models, dataclasses, mappings, sequences and plain objects, to a depth of 12. Enum values come
    back as their value."""
    # `seen` holds the objects themselves so that ids of visited ones are not reused.
    seen = {} if seen is None else seen
    tree = _as_tree(obj)
    if tree is None or depth > 12 or id(obj) in seen:
        return []
    seen[id(obj)] = obj
    items = tree.items() if isinstance(tree, dict) else ((f'[{i}]', v) for i, v in enumerate(tree))
    out = []
    for k, v in items:
        p = (f'{path}{k}' if str(k).startswith('[') else f'{path}.{k}' if path else str(k))
        if k == name:
            out.append((p, v.value if isinstance(v, enum.Enum) else v))
        out += config_values(v, name, p, depth + 1, seen)
    return out


def _json_value(v):
    return v if isinstance(v, (str, int, float, bool)) or v is None else str(v)


def check_volumetric(config, mode, jbar=None):
    """Check that a loaded solver configuration carries the requested volumetric treatment.
    Returns {path: value} of the volumetric and fbar_jbar fields found. Raises ValueError when an
    F-bar deck loads without volumetric fbar (key dropped, or read from another section) or with
    another jbar, and when a plain deck loads with a treatment other than standard."""
    found = config_values(config, 'volumetric')
    jbars = config_values(config, 'fbar_jbar')
    modes = {str(v).lower() for _, v in found if v is not None}
    where = '.'.join(v05.VOLUMETRIC_SECTION)
    if mode == 'fbar':
        if 'fbar' not in modes:
            raise ValueError(f'the loaded solver configuration ({type(config).__name__}) does not carry '
                             f'volumetric fbar (volumetric fields found: {found or "none"}); the deck sets it '
                             f'under {where} (VOLUMETRIC_SECTION in tools/vvlib/v05.py)')
        if jbar is not None and jbar not in {str(v).lower() for _, v in jbars}:
            raise ValueError(f'the loaded solver configuration does not carry fbar_jbar {jbar} '
                             f'(fbar_jbar fields found: {jbars or "none"})')
    elif modes - {'standard'}:
        raise ValueError(f'the plain deck loads with volumetric {sorted(modes)}, not standard')
    return {p: _json_value(v) for p, v in found + jbars}


def wall_bc(deck):
    """The velocity condition of the impact face (the ramp to the contact wall)."""
    hits = [b for b in deck['boundary_conditions']['dirichlet']
            if b['field'] == 'velocity' and b['region'] == 'impact_face']
    if len(hits) != 1:
        raise ValueError('the deck needs exactly one velocity condition on impact_face')
    return hits[0]


def material_inputs(deck):
    """rho (kg/m^3), c_p (J/(kg K)), Taylor-Quinney beta and the initial temperature (K) of the deck."""
    mat = deck['materials'][0]
    rho = mat.get('Physical', {}).get('rho', mat['Elastic'].get('rho'))
    cp = mat.get('Physical', {}).get('cp', mat.get('Thermal', {}).get('specific_heat'))
    beta = mat.get('Physical', {}).get('taylor_quinney', mat.get('Thermal', {}).get('QT_factor', 0.9))
    return dict(rho=float(rho), cp=float(cp), beta=float(beta),
                T0=float(deck['physics']['thermal']['initial_temperature']))


def gauss_volumes(coords_m, conn):
    """Reference volume (m^3) of each Gauss point, (E, 8) in the solver's point order."""
    xi, w = fem.gauss_points(np.array(GAUSS_SIGNS, dtype=float))
    _, detJ, _ = fem.geometry(coords_m[conn], xi)
    return detJ * w


def shape_state(X, u, face, rear, wall_z=None, tol=0.0):
    """Length (z_max - z_min, m), z_min, z_max, largest radius over all nodes and over the impact
    face (m), and the number of impact-face nodes above wall_z + tol (None before the wall exists).
    X and u are (N, 3) in m."""
    x = X + u
    r = np.hypot(x[:, 0], x[:, 1])
    z = x[:, 2]
    off = None if wall_z is None else int(np.sum(z[face] > wall_z + tol))
    return dict(length=float(z.max() - z.min()), z_min=float(z.min()), z_max=float(z.max()),
                max_radius=float(r.max()), face_radius=float(r[face].max()), off_wall=off)


def plastic_work(T, T0, rho, cp, beta, gp_vol):
    """Plastic work (J) from the adiabatic temperature rise at the Gauss points: sum of
    rho c_p (T - T0) / beta times the reference volume of each point."""
    if beta <= 0:
        return math.nan
    return float(np.sum(rho * cp * (np.asarray(T, float) - T0) / beta * gp_vol))


class WallWork:
    """Work the ramped wall does on the body, accumulated over consecutive samples taken at every
    step of the ramp: dW = dP_z (v_face_a + v_face_b) / 2. Samples after the ramp end add nothing."""

    def __init__(self, ramp_end):
        self.ramp_end = float(ramp_end)
        self.total = 0.0
        self._prev = None

    def add(self, t, momentum_z, face_vz):
        if self._prev is not None:
            t0, p0, v0 = self._prev
            if t0 < self.ramp_end * (1.0 - 1e-12):
                self.total += (momentum_z - p0) * 0.5 * (face_vz + v0)
        self._prev = (float(t), float(momentum_z), float(face_vz))
        return self.total


class StepLog(logging.Handler):
    """Keeps the log lines that contain one of `keys` (default: the explicit strategy's lines
    about the stable step)."""

    def __init__(self, keys=STEP_LOG_KEYS):
        super().__init__(logging.INFO)
        self.keys = tuple(keys)
        self.lines = []

    def emit(self, record):
        msg = record.getMessage()
        if any(k in msg for k in self.keys):
            self.lines.append(f'{record.levelname}: {msg}')


def step_estimate(lines, start_courant):
    """Which stable step estimate the run used: 'fallback' when the solver logged that the largest
    frequency of the mesh could not be estimated, 'assembled' when it measured a finite stable
    Courant number, otherwise 'not measured'."""
    if any(FALLBACK_KEY in line for line in lines):
        return 'fallback'
    if start_courant is not None and math.isfinite(start_courant):
        return 'assembled'
    return 'not measured'


def _finite(x):
    """x as a float when finite, else None (JSON has no infinity)."""
    return float(x) if x is not None and math.isfinite(x) else None


def attach_probe(manager, deck, mesh, every, total):
    """Wrap the strategy step so the probe samples at t = 0, after every ramp step, every `every`-th
    step and at the end. Returns the row list and the probe state. Fields are read in mesh order."""
    from tifem.Sim_managers.strategies._output_fields import mesh_order_numpy

    strategy = manager.strategy
    original = strategy._step
    scale = float(deck['mesh'].get('scale_factor', 1.0))
    X = mesh['coords'] * scale
    n_nodes, n_el = len(X), len(mesh['conn'])
    face, rear = mesh['nsets']['impact_face'], mesh['nsets']['rear_face']
    tol = 1e-3 * mesh['h_mm'] * scale
    gp_vol = gauss_volumes(X, mesh['conn'])
    mat = material_inputs(deck)
    ramp_end = float(wall_bc(deck)['value']['t_end'])
    wall = WallWork(ramp_end)
    state = {'n': 0, 'mass': None, 'wall_z': None, 'courant': None}
    rows = []

    def read(name):
        a = mesh_order_numpy(manager, name)
        return None if a is None else np.asarray(a, dtype=np.float64)

    def sample(t, dt, solver_step):
        if state['mass'] is None:
            state['mass'] = read('Mass').reshape(n_nodes, -1)[:, 0]
        m = state['mass']
        u = read('Displacement').reshape(n_nodes, 3)
        v = read('Velocity').reshape(n_nodes, 3)
        temp = read('El_Temp')
        peeq = read('PEEQ')
        if state['wall_z'] is None and t >= ramp_end * (1.0 - 1e-12):
            state['wall_z'] = float(np.mean(X[face, 2] + u[face, 2]))
        g = shape_state(X, u, face, rear, state['wall_z'], tol)
        p_z = float(np.sum(m * v[:, 2]))
        face_vz = float(v[face, 2].mean())
        work = wall.add(t, p_z, face_vz)
        if temp is not None and temp.size == n_el * 8:
            temp = temp.reshape(n_el, 8)
            wp, t_min, t_max = plastic_work(temp, mat['T0'], mat['rho'], mat['cp'], mat['beta'], gp_vol), \
                float(temp.min()), float(temp.max())
        else:
            wp = t_min = t_max = math.nan
        rows.append((len(rows), solver_step, float(t), float(dt), g['length'], g['z_min'], g['z_max'],
                     g['max_radius'], g['face_radius'], float(v[rear, 2].mean()), face_vz, p_z,
                     0.5 * float(np.sum(m * np.sum(v * v, axis=1))), work, wp, t_min, t_max,
                     math.nan if peeq is None else float(peeq.max()),
                     -1 if g['off_wall'] is None else g['off_wall']))

    def step():
        if not rows:
            state['courant'] = dict(start=float(getattr(strategy, '_start_stable_courant', math.nan)),
                                    used=float(getattr(strategy, '_mech_courant', math.nan)),
                                    cfl_factor=float(getattr(strategy, '_cfl_factor', math.nan)))
            sample(float(getattr(strategy, '_time', 0.0)), math.nan, 0)
        t_before = float(getattr(strategy, '_time', rows[-1][2]))
        result = original()
        state['n'] += 1
        in_ramp = t_before < ramp_end * (1.0 - 1e-12)
        if in_ramp or state['n'] % every == 0 or result.time >= total * (1.0 - 1e-12):
            sample(result.time, result.dt, int(result.step))
        return result

    strategy._step = step
    return rows, state


def write_probes(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(PROBE_COLUMNS)
        for r in rows:
            w.writerow([repr(float(x)) if isinstance(x, float) else x for x in r])


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('--radial', type=int, default=8, help='elements across the radius (case: 8, 16, 32)')
    P.add_argument('--ramp', type=float, default=None, help='wall ramp in s (deck: 5e-7; case: 1e-6, 5e-7, 2.5e-7)')
    P.add_argument('--total', type=float, default=None, help='end time in s (deck and case first stop: 1e-4)')
    P.add_argument('--output-interval', type=float, default=None, help='field output interval in s (deck: 5e-6)')
    P.add_argument('--probe-every', type=int, default=20, help='probe stride in solver steps after the ramp')
    P.add_argument('--cfl', type=float, default=None, help='solver.time.cfl_factor (deck: 0.6)')
    P.add_argument('--full', action='store_true', help='full cylinder instead of the quarter model')
    P.add_argument('--volumetric', choices=v05.VOLUMETRIC_MODES, default='standard',
                   help='HEX8 volumetric treatment: standard (plain fully integrated, the case pilot) or fbar')
    P.add_argument('--fbar-jbar', choices=v05.FBAR_JBAR, default=None,
                   help='J-bar of the F-bar element (default centroid); needs --volumetric fbar')
    P.add_argument('--backend', choices=['cpu', 'cuda'], default='cpu')
    P.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    P.add_argument('--dry-run', action='store_true', help='write the mesh and resolved.yaml, do not run')
    a = P.parse_args(argv)
    if a.probe_every < 1:
        P.error('--probe-every must be at least 1')
    if a.fbar_jbar is not None and a.volumetric != 'fbar':
        P.error('--fbar-jbar needs --volumetric fbar')
    jbar = (a.fbar_jbar or 'centroid') if a.volumetric == 'fbar' else None

    from run_v04 import engine_commit, numerixweave_commit
    from tifem.Sim_managers.config.loader import ConfigLoader

    root = a.root.resolve()
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run = root / 'runs' / 'V05' / (a.backend + '-' + stamp + ('-fbar' if a.volumetric == 'fbar' else ''))
    run.mkdir(parents=True, exist_ok=False)
    quarter = not a.full
    d, mesh = build_deck(root, run, a.radial, a.ramp, a.total, a.output_interval, a.cfl, quarter,
                         volumetric=a.volumetric, fbar_jbar=jbar)
    loaded = ConfigLoader.from_dict(copy.deepcopy(d))
    (run / 'resolved.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    total = float(d['solver']['time']['total'])
    info = dict(radial_elements=a.radial, ramp_s=float(wall_bc(d)['value']['t_end']), total_s=total,
                output_interval_s=d['output'].get('time_interval'), probe_every_steps=a.probe_every,
                cfl_factor=float(d['solver']['time']['cfl_factor']), backend=a.backend,
                model='quarter' if quarter else 'full', symmetry_factor=4 if quarter else 1,
                volumetric=a.volumetric, fbar_jbar=jbar,
                mesh_file=d['mesh']['file'], mesh_units='mm', scale_factor=float(d['mesh']['scale_factor']),
                n_nodes=len(mesh['coords']), n_elements=len(mesh['conn']), n_layers=mesh['n_z'],
                element_size_mm=mesh['h_mm'], numerixweave_commit=numerixweave_commit())
    print('Run path', run, flush=True)
    try:
        info['volumetric_config'] = check_volumetric(loaded, a.volumetric, jbar)
    except ValueError as e:
        (run / 'probe.json').write_text(json.dumps(dict(info, completed=False, error=str(e)), indent=2) + '\n')
        raise SystemExit(f'volumetric check failed: {e}')
    print(f'volumetric {a.volumetric}' + (f' ({jbar} J-bar)' if jbar else '') + '; solver configuration: '
          f'{info["volumetric_config"] or "no volumetric field"}', flush=True)
    if a.dry_run:
        (run / 'probe.json').write_text(json.dumps(dict(info, completed=False, dry_run=True), indent=2) + '\n')
        return 0

    import taichi as ti
    from tifem.Sim_managers.unified_manager import UnifiedSimManager
    ti.init(arch=getattr(ti, a.backend), default_fp=ti.f64, enable_fallback=False)
    info['engine_commit'] = engine_commit()
    log = StepLog()
    vlog = StepLog(VOLUMETRIC_LOG_KEYS)
    tifem_log = logging.getLogger('tifem')
    tifem_log.addHandler(log)
    tifem_log.addHandler(vlog)
    if tifem_log.getEffectiveLevel() > logging.INFO:
        tifem_log.setLevel(logging.INFO)

    try:
        manager = UnifiedSimManager(config=ConfigLoader.load(run / 'resolved.yaml'))
    except Exception as e:
        # A solver that refuses the volumetric treatment for this route or material stops here.
        (run / 'probe.json').write_text(json.dumps(dict(info, completed=False, error=f'setup: {type(e).__name__}: {e}',
                                                        step_log=log.lines, volumetric_log=vlog.lines),
                                                   indent=2) + '\n')
        raise
    pos = manager.position.to_numpy()
    want = mesh['coords'] * info['scale_factor']
    if pos.shape != want.shape or not np.abs(pos - want).max() <= 1e-9 * np.ptp(want, axis=0).max():
        raise SystemExit('solver node coordinates differ from the mesh in label order times scale_factor')
    rows, state = attach_probe(manager, d, mesh, a.probe_every, total)
    wall = time.time()
    completed, error = False, None
    try:
        manager.run()
        completed = True
    except Exception as e:
        error = f'{type(e).__name__}: {e}'
        raise
    finally:
        write_probes(run / 'probes.csv', rows)
        mass = state['mass']
        courant = state['courant'] or {}
        info.update(completed=completed, error=error, wall_s=time.time() - wall, probe_samples=len(rows),
                    solver_steps=state['n'], lumped_mass_total_kg=None if mass is None else float(mass.sum()),
                    wall_z_m=state['wall_z'], strategy=type(manager.strategy).__name__,
                    stable_courant_start=_finite(courant.get("start")), courant_used=_finite(courant.get("used")),
                    stable_step_estimate=step_estimate(log.lines, courant.get('start')),
                    step_log=log.lines, volumetric_log=vlog.lines)
        (run / 'probe.json').write_text(json.dumps(info, indent=2) + '\n')
        print(f'probe: {run / "probes.csv"} ({len(rows)} samples, {state["n"]} steps, '
              f'stable step estimate {info["stable_step_estimate"]})', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
