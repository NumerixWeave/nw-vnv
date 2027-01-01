"""Flyer and target HEX8 column of the plate-impact spall case, written as an Abaqus .inp file.

A 1 x 1 x (n_f + n_t) column of cubes of edge h (m) along z: the flyer fills -t_f <= z <= 0 and
the target 0 <= z <= L. Both share the nodes of the impact plane z = 0 (tied interface). The
flyer and target thicknesses are rounded to whole cells. Node k of layer j (z = (j - n_f) h) has
row 4 j + k with (x, y) = (0, 0), (h, 0), (h, h), (0, h) for k = 0..3; node labels are row + 1.
Element j joins layers j and j + 1 in C3D8 order (positive Jacobian); labels are j + 1.

Node sets: flyer (z < 0), interface (z = 0), target (z > 0), free_face (z = L), flyer_back
(z = -t_f), x_min, x_max, y_min, y_max (lateral rollers). Element set: 0 (every element, the
material region of the deck). No other element set is written: the solver maps every element
set name to a material region.

NumPy only. Example: python tools/mesh_v07.py --h 2e-6 --out /tmp/v07_h2um.inp
"""
import argparse
from pathlib import Path

import numpy as np

T_FLYER = 0.42e-3
L_TARGET = 0.82e-3
NODE_SETS = ('flyer', 'interface', 'target', 'free_face', 'flyer_back', 'x_min', 'x_max', 'y_min', 'y_max')


def cells(length, h):
    """Whole number of cells of edge h (m) closest to length (m), at least 1."""
    return max(1, int(round(length / h)))


def column(h, t_flyer=T_FLYER, l_target=L_TARGET):
    """Column mesh as a dict: coords (N, 3) in m, conn (E, 8) zero-based rows, nsets and elsets
    (name -> zero-based rows), n_f and n_t (flyer and target cells), h (m)."""
    if not h > 0:
        raise ValueError('element size must be positive')
    n_f, n_t = cells(t_flyer, h), cells(l_target, h)
    zs = h * np.arange(-n_f, n_t + 1, dtype=np.float64)
    xy = np.array([[0.0, 0.0], [h, 0.0], [h, h], [0.0, h]])
    coords = np.array([[x, y, z] for z in zs for x, y in xy], dtype=np.float64)
    conn = np.array([[4 * j + c for c in range(4)] + [4 * (j + 1) + c for c in range(4)]
                     for j in range(len(zs) - 1)], dtype=np.int64)
    x, y, z = coords.T
    eps = 1e-9 * h
    nsets = {
        'flyer': np.flatnonzero(z < -eps),
        'interface': np.flatnonzero(np.abs(z) <= eps),
        'target': np.flatnonzero(z > eps),
        'free_face': np.flatnonzero(z > zs[-1] - eps),
        'flyer_back': np.flatnonzero(z < zs[0] + eps),
        'x_min': np.flatnonzero(x < eps),
        'x_max': np.flatnonzero(x > h - eps),
        'y_min': np.flatnonzero(y < eps),
        'y_max': np.flatnonzero(y > h - eps),
    }
    return dict(coords=coords, conn=conn, nsets=nsets, elsets={'0': np.arange(len(conn), dtype=np.int64)},
                n_f=n_f, n_t=n_t, h=float(h))


def _id_lines(rows, per_line=8):
    labels = [str(int(r) + 1) for r in rows]
    return [', '.join(labels[i:i + per_line]) for i in range(0, len(labels), per_line)]


def write_inp(path, mesh, heading='V07'):
    """Write the mesh dict of column() as an Abaqus .inp file with 1-based labels."""
    lines = ['*Heading', heading, '*Node']
    lines += [f'{i + 1}, {x!r}, {y!r}, {z!r}' for i, (x, y, z) in enumerate(mesh['coords'].tolist())]
    lines.append('*Element, type=C3D8')
    lines += [f'{e + 1}, ' + ', '.join(str(n + 1) for n in row) for e, row in enumerate(mesh['conn'].tolist())]
    for name in NODE_SETS:
        lines.append(f'*Nset, nset={name}')
        lines += _id_lines(mesh['nsets'][name])
    for name, rows in mesh['elsets'].items():
        lines.append(f'*Elset, elset={name}')
        lines += _id_lines(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n')
    return path


def write(path, h, t_flyer=T_FLYER, l_target=L_TARGET):
    """Build and write the column; return the mesh dict."""
    mesh = column(h, t_flyer, l_target)
    write_inp(path, mesh, f'V07 column h={h!r} m flyer {mesh["n_f"]} cells target {mesh["n_t"]} cells')
    return mesh


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--h', type=float, required=True, help='cube edge in m')
    p.add_argument('--t-flyer', type=float, default=T_FLYER, help='flyer thickness in m')
    p.add_argument('--l-target', type=float, default=L_TARGET, help='target thickness in m')
    p.add_argument('--out', type=Path, required=True, help='output .inp path')
    a = p.parse_args(argv)
    m = write(a.out, a.h, a.t_flyer, a.l_target)
    print(f'{a.out}: flyer {m["n_f"]} + target {m["n_t"]} = {len(m["conn"])} HEX8, {len(m["coords"])} nodes, '
          f'h = {a.h:g} m')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
