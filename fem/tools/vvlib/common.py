"""Shared pieces of the case extractors: case and deck loading, the reference module, metric
rows and boundary-condition residuals."""
import importlib.util
from pathlib import Path

import numpy as np

from . import io

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
_REFERENCE = None


def reference():
    """The analytical reference module tools/reference.py, loaded once by path."""
    global _REFERENCE
    if _REFERENCE is None:
        spec = importlib.util.spec_from_file_location('vv_reference', PACKAGE_ROOT / 'tools' / 'reference.py')
        _REFERENCE = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_REFERENCE)
    return _REFERENCE


def case_path(case_id):
    """Path of the study specification for a case id; N04_pilot uses cases/N04.yaml."""
    return PACKAGE_ROOT / 'cases' / (('N04' if case_id == 'N04_pilot' else case_id) + '.yaml')


def load_case(case_spec):
    """Study specification as a dict, from a dict or a YAML path."""
    return case_spec if isinstance(case_spec, dict) else io.read_yaml(case_spec)


# Nodes per element of the accepted values of mesh.element_type.
ELEMENT_NODES = {'hex8': 8, 'hex20': 20, 'tet4': 4, 'tet10': 10}
# Integration points per element in the solver's Gauss point fields, by nodes per element.
GAUSS_PER_ELEMENT = {8: 8, 20: 8, 4: 1, 10: 4}


def element_type(deck):
    """mesh.element_type of a deck, 'hex8' when absent; ValueError when it is not in ELEMENT_NODES."""
    name = str(deck['mesh'].get('element_type', 'hex8')).lower()
    if name not in ELEMENT_NODES:
        raise ValueError(f'mesh.element_type {name!r} is not one of {", ".join(ELEMENT_NODES)}')
    return name


def element_mismatch(element, mesh):
    """Reason the mesh does not fit element type `element`, or ''."""
    want, got = ELEMENT_NODES[element], mesh.nodes_per_element
    return '' if want == got else f'element type {element} needs C3D{want} elements, the mesh has C3D{got}'


def load_run(run_dir, fields=None, mesh_file=None, elements=('hex8',)):
    """Resolved deck, mesh, results, mesh path and warnings for a run folder holding resolved.yaml.
    The mesh is the file named in the deck; `mesh_file` is read only when that file is not
    present (see mesh_path). A deck whose mesh.element_type is not in `elements`, or does not fit
    the mesh, is refused (ValueError). Field shapes are checked against the mesh (see check_fields)."""
    run_dir = Path(run_dir)
    deck = io.read_yaml(run_dir / 'resolved.yaml')
    if float(deck['mesh'].get('scale_factor', 1.0)) != 1.0:
        raise ValueError('mesh.scale_factor other than 1.0 is not supported by the extractors')
    element = element_type(deck)
    if element not in elements:
        raise ValueError(f'mesh.element_type {element} is not supported for this case ({", ".join(elements)} only)')
    path, warnings = mesh_path(run_dir, deck, mesh_file)
    mesh = io.read_inp(path, io.brick_type(path))
    mismatch = element_mismatch(element, mesh)
    if mismatch:
        raise ValueError(f'mesh {path}: {mismatch}')
    res = io.read_results(run_dir, fields)
    if res.missing_steps:
        warnings.append(f'{len(res.missing_steps)} steps listed in manifest.json have no step folder')
    warnings += check_order(mesh, res)
    warnings += check_fields(mesh, res)
    return deck, mesh, res, path, warnings


def mesh_path(run_dir, deck, override=None):
    """Mesh file named by the resolved deck (a relative name is taken from the run folder) and
    warnings. When that file is not present, `override` is read instead, with a warning; without
    `override` the run is refused (FileNotFoundError). An override that differs from a present
    deck mesh file is refused (ValueError)."""
    name = deck['mesh']['file']
    path = Path(name)
    if not path.is_absolute():
        path = Path(run_dir) / path
    if path.exists():
        if override is not None and Path(override).resolve() != path.resolve():
            raise ValueError(f'mesh {path} named in resolved.yaml is present; it is not replaced by {override}')
        return path, []
    if override is None:
        raise FileNotFoundError(f'mesh {name} named in resolved.yaml not found; '
                                f'give the mesh file explicitly (evaluate.py --mesh PATH)')
    override = Path(override)
    if not override.exists():
        raise FileNotFoundError(f'mesh {override} not found')
    return override, [f'mesh {name} named in resolved.yaml not present; read {override} given explicitly']


def check_order(mesh, res):
    """Compare FastDump X0.bin and conn.bin, when present, with the mesh node and element order.
    Raises ValueError on a mismatch; NaN or infinite coordinates in X0.bin are a mismatch."""
    out = []
    if res.X0 is not None:
        scale = float(np.ptp(mesh.coords, axis=0).max())
        if res.X0.shape != mesh.coords.shape or not np.abs(res.X0 - mesh.coords).max() <= 1e-6 * scale:
            raise ValueError('X0.bin does not match the mesh node order')
        out.append('X0.bin matches the mesh node order')
    if res.conn_raw is not None:
        if res.conn_raw.shape != mesh.conn.shape or not np.array_equal(res.conn_raw, mesh.conn):
            raise ValueError('conn.bin read as int32 does not match the mesh connectivity')
        out.append('conn.bin read as int32 matches the mesh connectivity')
    return out


# Trailing shapes of the known fields. Nodal fields have one row per mesh node, Gauss point
# fields one row per element and GAUSS_PER_ELEMENT points per element.
NODAL_FIELDS = {'displacement': (3,), 'velocity': (3,), 'acceleration': (3,), 'temperature': ()}
GAUSS_FIELDS = {'stress': (6,), 'strain': (6,), 'peeq': ()}


def check_fields(mesh, res):
    """Check every known field of every step against the mesh: nodal fields (N, ...) and Gauss
    point fields (E, Q, ...) with N nodes, E elements and Q points per element (8 for bricks, 1 for
    TET4, 4 for TET10). One extra trailing axis of length 1 is dropped (for example temperature
    (N, 1) becomes (N,)). Raises ValueError on any other shape, including other layouts of the same
    size such as (E, 8, 2, 3) for (E, 8, 6) or (E, 6) for (E, 1, 6). Returns warnings naming fields
    that hold NaN or infinite values."""
    n, ne = len(mesh.coords), len(mesh.conn)
    ngp = GAUSS_PER_ELEMENT[mesh.nodes_per_element]
    bad = {}
    for s in res.steps:
        for k, a in list(s.fields.items()):
            if k in NODAL_FIELDS:
                lead, tail = (n,), NODAL_FIELDS[k]
            elif k in GAUSS_FIELDS:
                lead, tail = (ne, ngp), GAUSS_FIELDS[k]
            else:
                continue
            want = lead + tail
            if a.shape != want:
                if a.shape == want + (1,):
                    a = a.reshape(want)
                    s.fields[k] = a
                else:
                    raise ValueError(f'step {s.step}: field {k} has shape {a.shape}; '
                                     f'the mesh with {n} nodes and {ne} elements needs {want}')
            if not np.all(np.isfinite(a)):
                bad.setdefault(k, []).append(s.step)
    return [f'field {k} holds NaN or infinite values in {len(v)} steps, first step {v[0]}'
            for k, v in bad.items()]


def final_step(res, deck):
    """The written step at the deck's total time solver.time.total (s); ValueError if not written."""
    total = float(deck['solver']['time']['total'])
    s = res.at_time(total)
    if s is None:
        last = res.steps[-1]
        raise ValueError(f'no step written at the total time {total} s; '
                         f'last written step {last.step} at t = {last.time} s')
    return s


def check_deck_values(pairs):
    """Raise ValueError when a deck value differs from the case value. `pairs` maps a label to
    (deck value, case value); values are compared with a relative tolerance of 1e-12."""
    diff = [f'{k}: deck {d!r}, case {c!r}' for k, (d, c) in pairs.items()
            if d is None or not np.isclose(float(d), float(c), rtol=1e-12, atol=0.0)]
    if diff:
        raise ValueError('resolved deck differs from the case parameters: ' + '; '.join(diff))


def table_value(value, t):
    """Prescribed value at time t (s): a number, or a {'type': 'tabular'} table interpolated linearly."""
    if isinstance(value, dict):
        if value.get('type') != 'tabular':
            raise ValueError(f'unsupported prescribed value {value!r}')
        tab = np.asarray(value['table'], dtype=float)
        return float(np.interp(t, tab[:, 0], tab[:, 1]))
    return float(value)


_AXIS = {'x': 0, 'y': 1, 'z': 2}


def dirichlet_residual(deck, mesh, field, values, t):
    """Largest |value - prescribed| over the Dirichlet conditions on `field` at time t (s).
    `values` is nodal, (N,) for scalars or (N, 3) for vectors. NaN on a constrained node gives NaN;
    0.0 when there is no condition on `field`."""
    parts = [0.0]
    for bc in deck['boundary_conditions']['dirichlet']:
        if bc['field'] != field:
            continue
        rows = mesh.nsets[bc['region']]
        target = table_value(bc['value'], t)
        if values.ndim == 1:
            parts.append(np.abs(values[rows] - target).max())
        else:
            for c in bc.get('components', ['x', 'y', 'z']):
                parts.append(np.abs(values[rows, _AXIS[c]] - target).max())
    return float(np.max(parts))


def largest(values):
    """Largest of a sequence of numbers; NaN if any is NaN."""
    return float(np.max(np.asarray(list(values), dtype=float)))


def nodal_loads(deck, mesh):
    """Nodal force array (N, 3) in N from the deck loads. A traction entry's vector is applied
    once to every node of its set, as the solver does. Other load types are refused."""
    F = np.zeros((len(mesh.coords), 3))
    for load in deck['boundary_conditions'].get('loads', []):
        rows = mesh.nsets[load['region']]
        if load['type'] != 'traction':
            raise ValueError(f'load on {load["region"]}: only nodal force vectors are summed')
        F[rows] += np.asarray(load['value'], dtype=float)
    return F


def scalar_pct(q, ref):
    """Scalar error 100 |Q - Qref| / |Qref| in percent."""
    return 100.0 * abs(q - ref) / abs(ref)


def metric(quantity, units, observed, reference, error_metric, error, threshold=None,
           position='', time_s=None, variant='', note='', source=''):
    """One comparison row. within_limit is None when there is no limit or no error, and False when
    the error is NaN. `source` names where the reference value comes from."""
    within = None if threshold is None or error is None else bool(error <= threshold)
    return dict(quantity=quantity, variant=variant, position=position, time_s=time_s, units=units,
                reference=reference, observed=observed, error_metric=error_metric, error=error,
                threshold=threshold, within_limit=within, note=note, source=source)


def blocked(quantity, units, reference, error_metric, threshold, reason, position='', time_s=None, variant='',
            source=''):
    """Row for a quantity that cannot be computed, with the reason."""
    return metric(quantity, units, None, reference, error_metric, None, threshold,
                  position, time_s, variant, 'blocked: ' + reason, source)


def name_element(rows, element):
    """Add the element type to the end of the note of every row, in place; returns the rows."""
    for r in rows:
        r['note'] = (r['note'] + '; ' if r['note'] else '') + f'element {element}'
    return rows


def result(case_id, variant, rows, warnings, series=None, files=None):
    return dict(case_id=case_id, variant=variant, metrics=rows, warnings=warnings,
                series=series or {}, files=files or {})
