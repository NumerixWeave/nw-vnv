"""Readers for Abaqus-style .inp meshes and TiFEM result folders, and writers of the same result
layouts for synthetic data.

Result layouts:
- npz: one folder `step_<n>` per written step holding `metadata.npz` (step, time in s, dt in s)
  and one `<field>.npy` per field.
- FastDump: `manifest.json` (Np, Ne, nverts, nGP, steps, format 'raw-f32-le'), optional
  `X0.bin` and `conn.bin`, and one folder `step_<n>` per step holding `meta.json` (field shapes
  and dtypes, step, time in s, dt in s) and one little-endian `<field>.bin` per field.
All arrays are returned as float64. Binary payloads are read in C order with the shape given in
the metadata.
"""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

_STEP_DIR = re.compile(r'^step_(\d+)$')


@dataclass
class Mesh:
    """HEX8, HEX20, TET4 or TET10 mesh. Coordinates in m. `conn` holds zero-based rows of `coords`
    in C3D8, C3D20, C3D4 or C3D10 node order. Node rows follow ascending node labels; element rows
    follow ascending element labels."""
    node_ids: np.ndarray
    coords: np.ndarray
    elem_ids: np.ndarray
    conn: np.ndarray
    nsets: dict = field(default_factory=dict)
    elsets: dict = field(default_factory=dict)

    @property
    def nodes_per_element(self):
        return int(self.conn.shape[1])

    @property
    def corners(self):
        """Connectivity of the corner nodes: (E, 8) for bricks, (E, 4) for tetrahedra."""
        return self.conn[:, :4 if self.conn.shape[1] in TET_NODES.values() else 8]


@dataclass
class Step:
    """One written output step: solver step number, time and dt in s, fields by name, and the file
    each field was read from (empty for steps not read from disk)."""
    step: int
    time: float
    dt: float
    fields: dict
    files: dict = field(default_factory=dict)


@dataclass
class Results:
    """All readable steps of a result folder, sorted by step number. dt is NaN when not written."""
    format: str
    steps: list
    X0: np.ndarray = None
    conn_raw: np.ndarray = None
    manifest: dict = field(default_factory=dict)
    missing_steps: list = field(default_factory=list)

    def times(self):
        return np.array([s.time for s in self.steps])

    def at_time(self, t, rtol=1e-6):
        """Step whose time is within rtol*dt of t (s), or None. When a step has no usable dt
        (missing, NaN or not positive) the tolerance is rtol*|t| instead."""
        for s in self.steps:
            scale = s.dt if np.isfinite(s.dt) and s.dt > 0 else abs(t)
            if abs(s.time - t) <= rtol * scale:
                return s
        return None


def _options(parts):
    out = {}
    for p in parts:
        if '=' in p:
            k, v = p.split('=', 1)
            out[k.strip().lower()] = v.strip()
        elif p:
            out[p.strip().lower()] = True
    return out


BRICK_NODES = {'C3D8': 8, 'C3D20': 20}
TET_NODES = {'C3D4': 4, 'C3D10': 10}


def brick_type(path):
    """Type of the first *Element block of an .inp file when it is in BRICK_NODES or TET_NODES,
    else 'C3D8'."""
    with open(path) as f:
        for line in f:
            parts = [p.strip() for p in line.split(',')]
            if parts[0].lower() == '*element':
                etype = str(_options(parts[1:]).get('type', '')).upper()
                return etype if etype in BRICK_NODES or etype in TET_NODES else 'C3D8'
    return 'C3D8'


def read_inp(path, etype='C3D8'):
    """Read *Node, *Element, *Nset and *Elset blocks of an .inp file. Every element block must be
    of type `etype` (C3D8, C3D20, C3D4 or C3D10). An element record may span several lines; ValueError when it
    is unfinished at the next keyword line or at the end of the file, or holds too many nodes."""
    n_rec = 1 + {**BRICK_NODES, **TET_NODES}[etype]
    nodes, elems, nsets, elsets = {}, {}, {}, {}
    mode, name, generate, elset, pending = None, None, False, None, []
    for raw in Path(path).read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith('**'):
            continue
        if line.startswith('*'):
            if pending:
                raise ValueError(f'incomplete element record in {path}')
            parts = [p.strip() for p in line.split(',')]
            key, opts = parts[0].lower(), _options(parts[1:])
            generate = 'generate' in opts
            mode = None
            if key == '*node':
                mode = 'node'
            elif key == '*element':
                if str(opts.get('type', '')).upper() != etype:
                    raise ValueError(f'unsupported element type {opts.get("type")!r} in {path}')
                mode, elset = 'element', opts.get('elset')
                if elset:
                    elsets.setdefault(elset, [])
            elif key == '*nset':
                mode, name = 'nset', opts['nset']
                nsets.setdefault(name, [])
            elif key == '*elset':
                mode, name = 'elset', opts['elset']
                elsets.setdefault(name, [])
            continue
        vals = [v.strip() for v in line.split(',') if v.strip()]
        if mode == 'node':
            xyz = [float(v) for v in vals[1:4]] + [0.0] * (4 - len(vals))
            nodes[int(vals[0])] = xyz
        elif mode == 'element':
            pending += [int(v) for v in vals]
            if len(pending) > n_rec:
                raise ValueError(f'element record {pending[0]} in {path} has more than the {n_rec - 1} {etype} nodes')
            if len(pending) == n_rec:
                elems[pending[0]] = pending[1:]
                if elset:
                    elsets[elset].append(pending[0])
                pending = []
        elif mode in ('nset', 'elset'):
            ints = [int(v) for v in vals]
            target = nsets[name] if mode == 'nset' else elsets[name]
            if generate:
                a, b, s = (ints + [1])[:3]
                target.extend(range(a, b + 1, s))
            else:
                target.extend(ints)
    if pending:
        raise ValueError(f'incomplete element record in {path}')
    node_ids = np.array(sorted(nodes), dtype=np.int64)
    row = {n: i for i, n in enumerate(node_ids)}
    elem_ids = np.array(sorted(elems), dtype=np.int64)
    erow = {e: i for i, e in enumerate(elem_ids)}
    return Mesh(
        node_ids=node_ids,
        coords=np.array([nodes[n] for n in node_ids], dtype=float),
        elem_ids=elem_ids,
        conn=np.array([[row[n] for n in elems[e]] for e in elem_ids], dtype=np.int64).reshape(-1, n_rec - 1),
        nsets={k: np.array([row[n] for n in v], dtype=np.int64) for k, v in nsets.items()},
        elsets={k: np.array([erow[e] for e in v], dtype=np.int64) for k, v in elsets.items()})


def results_dir(path):
    """`<run>/results` if it exists, else the path itself."""
    p = Path(path)
    return p / 'results' if (p / 'results').is_dir() else p


def _step_dirs(d):
    out = []
    for p in d.iterdir():
        m = _STEP_DIR.match(p.name)
        if m and p.is_dir():
            out.append((int(m.group(1)), p))
    return sorted(out)


def read_results(path, fields=None):
    """Read a result folder in either layout. `fields` limits the fields loaded."""
    d = results_dir(path)
    if (d / 'manifest.json').exists():
        return _read_fastdump(d, fields)
    return _read_npz(d, fields)


def _read_npz(d, fields):
    steps = []
    for n, p in _step_dirs(d):
        with np.load(p / 'metadata.npz') as m:
            meta = {k: m[k] for k in m.files}
        if 'step' in meta and int(meta['step']) != n:
            raise ValueError(f'{p}: metadata step {int(meta["step"])} differs from folder name')
        files = {q.stem: q for q in sorted(p.glob('*.npy')) if fields is None or q.stem in fields}
        f = {k: np.load(q).astype(np.float64) for k, q in files.items()}
        dt = float(meta['dt']) if 'dt' in meta else float('nan')
        steps.append(Step(n, float(meta['time']), dt, f, files))
    if not steps:
        raise FileNotFoundError(f'no step folders in {d}')
    return Results('npz', steps)


def _read_bin(path, shape, dtype):
    a = np.fromfile(path, dtype=np.dtype(dtype).newbyteorder('<'))
    if a.size != int(np.prod(shape)):
        raise ValueError(f'{path}: {a.size} values, expected shape {shape}')
    return a.reshape(shape).astype(np.float64)


def _read_fastdump(d, fields):
    man = json.loads((d / 'manifest.json').read_text())
    if man.get('format') != 'raw-f32-le':
        raise ValueError(f'unsupported FastDump format {man.get("format")!r}')
    dirs = dict(_step_dirs(d))
    steps, missing = [], []
    for n in man['steps']:
        p = dirs.get(int(n))
        if p is None or not (p / 'meta.json').exists():
            missing.append(int(n))
            continue
        meta = json.loads((p / 'meta.json').read_text())
        if int(meta['step']) != int(n):
            raise ValueError(f'{p}: meta.json step {meta["step"]} differs from the manifest step {n}')
        files = {k: p / f'{k}.bin' for k in meta['fields'] if fields is None or k in fields}
        f = {k: _read_bin(q, meta['fields'][k]['shape'], meta['fields'][k]['dtype']) for k, q in files.items()}
        dt = float(meta['dt']) if meta.get('dt') is not None else float('nan')
        steps.append(Step(int(meta['step']), float(meta['time']), dt, f, files))
    if not steps:
        raise FileNotFoundError(f'no readable steps in {d}')
    steps.sort(key=lambda s: s.step)
    if len({s.step for s in steps}) != len(steps):
        raise ValueError(f'{d}: manifest.json lists a step more than once')
    X0 = conn = None
    np_, ne, nv = man.get('Np'), man.get('Ne'), man.get('nverts')
    if (d / 'X0.bin').exists():
        if not np_ or (d / 'X0.bin').stat().st_size != np_ * 3 * 4:
            raise ValueError(f'{d / "X0.bin"}: size does not match Np = {np_} nodes of 3 float32')
        X0 = np.fromfile(d / 'X0.bin', dtype='<f4').reshape(np_, 3).astype(np.float64)
    if (d / 'conn.bin').exists():
        if not (ne and nv) or (d / 'conn.bin').stat().st_size != ne * nv * 4:
            raise ValueError(f'{d / "conn.bin"}: size does not match Ne = {ne} elements of {nv} int32')
        conn = np.fromfile(d / 'conn.bin', dtype='<i4').reshape(ne, nv).astype(np.int64)
    return Results('fastdump', steps, X0, conn, man, missing)


def write_npz_step(path, step, time, dt, fields):
    """Write one npz step folder (float64) under result folder `path`."""
    p = Path(path) / f'step_{step:08d}'
    p.mkdir(parents=True, exist_ok=False)
    np.savez(p / 'metadata.npz', step=np.int64(step), time=np.float64(time), dt=np.float64(dt))
    for k, a in fields.items():
        np.save(p / f'{k}.npy', np.asarray(a, dtype=np.float64))


def write_fastdump(path, steps, coords=None, conn=None):
    """Write a FastDump folder (float32 fields) under `path` from a list of Step. nverts in the
    manifest is the number of columns of `conn`, 8 without a connectivity."""
    d = Path(path)
    d.mkdir(parents=True, exist_ok=True)
    np_ = len(coords) if coords is not None else None
    ne = len(conn) if conn is not None else None
    for s in steps:
        p = d / f'step_{s.step:06d}'
        p.mkdir(exist_ok=False)
        meta = {'fields': {}, 'step': int(s.step), 'time': float(s.time), 'dt': float(s.dt)}
        for k, a in s.fields.items():
            a = np.asarray(a, dtype='<f4')
            a.tofile(p / f'{k}.bin')
            meta['fields'][k] = {'shape': list(a.shape), 'dtype': 'float32'}
        (p / 'meta.json').write_text(json.dumps(meta))
    if coords is not None:
        np.asarray(coords, dtype='<f4').tofile(d / 'X0.bin')
    if conn is not None:
        np.asarray(conn, dtype='<i4').tofile(d / 'conn.bin')
    nv = int(np.shape(conn)[1]) if conn is not None else 8
    man = {'Np': np_, 'Ne': ne, 'nverts': nv, 'nGP': 8, 'mesh_written': coords is not None,
           'steps': [int(s.step) for s in steps], 'format': 'raw-f32-le', 'version': 1}
    (d / 'manifest.json').write_text(json.dumps(man))


def read_yaml(path):
    return yaml.safe_load(Path(path).read_text())
