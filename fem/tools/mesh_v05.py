"""Cu-1 Taylor cylinder of the case V05 as a HEX8 mesh in mm, written as an Abaqus .inp file.

The cylinder has radius R and length L (mm) along z, impact face at z = 0 and rear face at z = L.
The cross-section is an O-grid: a central square of half-width R n_c / N meshed n_c x n_c, and a
ring of n_r = N - n_c element layers out to the circle, n_c = N // 2. N is the number of elements
across the radius on the x axis (the case's radial_elements). Ring nodes lie on straight lines
from the square's edge to equal angles on the circle, so the cross-section is exact at the
circle's nodes. The axial size is the radial size on the x axis: n_z = round(L N / R) layers.

The quarter model (default) covers x >= 0, y >= 0 and carries the symmetry sets sym_x (x = 0,
hold u_x) and sym_y (y = 0, hold u_y); the full model is the quarter rotated by 90, 180 and 270
degrees with shared nodes merged. Rotation keeps the C3D8 orientation, so every element has a
positive Jacobian in both models.

Node sets: impact_face (z = 0), rear_face (z = L), lateral (r = R), axis (x = y = 0), and for the
quarter model sym_x and sym_y. Element set: 0 (every element, the material region of the deck);
no other element set is written because the solver maps every element set name to a material
region. Node rows follow ascending labels; labels are row + 1.

NumPy only. Example: python tools/mesh_v05.py --radial 8 --out /tmp/v05_r8.inp
"""
import argparse
import math
from pathlib import Path

import numpy as np

LENGTH_MM = 23.47
RADIUS_MM = 3.81
QUARTER_SETS = ('impact_face', 'rear_face', 'lateral', 'axis', 'sym_x', 'sym_y')
FULL_SETS = ('impact_face', 'rear_face', 'lateral', 'axis')


def _section(radius, n):
    """Quarter cross-section: node (x, y) array and quad cells (counter-clockwise rows)."""
    n_c = n // 2
    n_r = n - n_c
    a = radius * n_c / n
    pts, index = [], {}

    def node(key, xy):
        if key not in index:
            index[key] = len(pts)
            pts.append(xy)
        return index[key]

    for j in range(n_c + 1):
        for i in range(n_c + 1):
            node(('c', i, j), (a * i / n_c, a * j / n_c))
    # The square's outer edge, k = 0..2 n_c: x = a for k <= n_c, then y = a back to x = 0.
    edge = [('c', n_c, k) if k <= n_c else ('c', 2 * n_c - k, n_c) for k in range(2 * n_c + 1)]
    for k in range(2 * n_c + 1):
        inner = np.array(pts[index[edge[k]]])
        theta = 0.5 * math.pi * k / (2 * n_c)
        outer = radius * np.array([math.cos(theta), math.sin(theta)])
        for m in range(1, n_r + 1):
            node(('r', k, m), tuple(inner + (m / n_r) * (outer - inner)))

    def ring(k, m):
        return index[edge[k]] if m == 0 else index[('r', k, m)]

    quads = [[index[('c', i, j)], index[('c', i + 1, j)], index[('c', i + 1, j + 1)], index[('c', i, j + 1)]]
             for j in range(n_c) for i in range(n_c)]
    quads += [[ring(k, m), ring(k, m + 1), ring(k + 1, m + 1), ring(k + 1, m)]
              for k in range(2 * n_c) for m in range(n_r)]
    xy = np.array(pts, dtype=np.float64)
    # The ring's corner seams (k = 0 and k = 2 n_c) are exact; snap rounding there.
    xy[np.abs(xy) < 1e-12 * radius] = 0.0
    return xy, np.array(quads, dtype=np.int64)


def _merge(coords, conn, tol):
    """Merge nodes closer than tol (per coordinate); returns new coords and remapped conn."""
    keys = np.round(coords / tol).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    order = np.argsort(first)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return coords[first[order]], rank[inverse][conn]


def cylinder(radial=8, radius=RADIUS_MM, length=LENGTH_MM, quarter=True):
    """Cylinder mesh dict: coords (N, 3) in mm, conn (E, 8) zero-based rows in C3D8 order, nsets and
    elsets (name -> zero-based rows), and radial, n_z, radius_mm, length_mm, quarter, h_mm."""
    if radial < 2:
        raise ValueError('at least 2 elements across the radius')
    if not (radius > 0 and length > 0):
        raise ValueError('radius and length must be positive')
    xy, quads = _section(radius, radial)
    h = radius / radial
    n_z = max(1, int(round(length / h)))
    if not quarter:
        rot = [np.array([[c, -s], [s, c]]) for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1))]
        parts = [xy @ r.T for r in rot]
        xy_all = np.concatenate(parts)
        q_all = np.concatenate([quads + i * len(xy) for i in range(4)])
        xy, quads = _merge(xy_all, q_all, 1e-9 * radius)
    zs = length * np.arange(n_z + 1) / n_z
    n2 = len(xy)
    coords = np.column_stack([np.tile(xy, (n_z + 1, 1)), np.repeat(zs, n2)])
    conn = np.concatenate([np.hstack([quads + k * n2, quads + (k + 1) * n2]) for k in range(n_z)])
    x, y, z = coords.T
    r = np.hypot(x, y)
    eps = 1e-9 * radius
    nsets = {
        'impact_face': np.flatnonzero(z < eps),
        'rear_face': np.flatnonzero(z > length - eps),
        'lateral': np.flatnonzero(r > radius - 1e-6 * radius),
        'axis': np.flatnonzero(r < eps),
    }
    if quarter:
        nsets['sym_x'] = np.flatnonzero(np.abs(x) < eps)
        nsets['sym_y'] = np.flatnonzero(np.abs(y) < eps)
    return dict(coords=coords, conn=conn, nsets=nsets, elsets={'0': np.arange(len(conn), dtype=np.int64)},
                radial=int(radial), n_z=n_z, radius_mm=float(radius), length_mm=float(length),
                quarter=bool(quarter), h_mm=float(h))


def _id_lines(rows, per_line=8):
    labels = [str(int(r) + 1) for r in rows]
    return [', '.join(labels[i:i + per_line]) for i in range(0, len(labels), per_line)]


def write_inp(path, mesh, heading='V05'):
    """Write the mesh dict of cylinder() as an Abaqus .inp file with 1-based labels."""
    lines = ['*Heading', heading, '*Node']
    lines += [f'{i + 1}, {x!r}, {y!r}, {z!r}' for i, (x, y, z) in enumerate(mesh['coords'].tolist())]
    lines.append('*Element, type=C3D8')
    lines += [f'{e + 1}, ' + ', '.join(str(n + 1) for n in row) for e, row in enumerate(mesh['conn'].tolist())]
    for name in (QUARTER_SETS if mesh['quarter'] else FULL_SETS):
        lines.append(f'*Nset, nset={name}')
        lines += _id_lines(mesh['nsets'][name])
    for name, rows in mesh['elsets'].items():
        lines.append(f'*Elset, elset={name}')
        lines += _id_lines(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n')
    return path


def write(path, radial=8, radius=RADIUS_MM, length=LENGTH_MM, quarter=True):
    """Build and write the cylinder; return the mesh dict."""
    mesh = cylinder(radial, radius, length, quarter)
    kind = 'quarter' if quarter else 'full'
    write_inp(path, mesh, f'V05 Cu-1 {kind} cylinder R={radius!r} mm L={length!r} mm, {radial} elements '
                          f'across the radius, {mesh["n_z"]} layers; coordinates in mm')
    return mesh


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--radial', type=int, default=8, help='elements across the radius (case: 8, 16, 32)')
    p.add_argument('--radius', type=float, default=RADIUS_MM, help='radius in mm (Cu-1: 3.81)')
    p.add_argument('--length', type=float, default=LENGTH_MM, help='length in mm (Cu-1: 23.47)')
    p.add_argument('--full', action='store_true', help='full cylinder instead of the quarter model')
    p.add_argument('--out', type=Path, required=True, help='output .inp path')
    a = p.parse_args(argv)
    m = write(a.out, a.radial, a.radius, a.length, quarter=not a.full)
    print(f'{a.out}: {len(m["conn"])} HEX8, {len(m["coords"])} nodes, {m["n_z"]} layers, '
          f'h = {m["h_mm"]:g} mm, {"quarter" if m["quarter"] else "full"} model')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
