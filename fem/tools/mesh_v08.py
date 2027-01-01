"""Quarter-ring HEX8 mesh of the expanding SS304L cylinder (case V08), written as an Abaqus .inp file.

Same geometry, counts, node order and element order as the generator of NumerixWeave demo
fem/26 (gen_mesh.py), so node rows and the seeded probe choice agree with that demo: inner radius
1.75 mm, outer radius 2.5 mm, the quarter 0 <= theta <= 90 deg. n_r = round(wall / h) radial,
n_t = ceil(pi R_o / (2 h)) circumferential (outer arc at most h) and n_z axial elements. With
--nz 1 and no --height the slab is one element (h) high: the 2-D plane-strain model, u_z = 0 on
both faces. --height 1e-3 gives the 3-D shell; n_z = round(height / h) unless --nz is given.

Node row i + (n_r + 1) (j + (n_t + 1) k) sits at radius index i, angle index j, height index k;
labels are row + 1. Elements run radial fastest, then circumferential, then axial, in C3D8
order with positive Jacobians. Node sets: inner (r = R_i, pressure), outer (r = R_o, probes),
sym_x (x = 0, theta = 90 deg), sym_y (y = 0, theta = 0), z_min, z_max. Element set 0 holds every
element (material region 0); no other element set is written, since the solver maps every
element set name to a material region.

NumPy only. Examples:
    python tools/mesh_v08.py --h 25e-6 --nz 1 --out /tmp/v08_2d_h25um.inp
    python tools/mesh_v08.py --h 10e-6 --height 1e-3 --out /tmp/v08_3d_h10um.inp
"""
import argparse
import math
from pathlib import Path

import numpy as np

R_INNER = 1.75e-3
R_OUTER = 2.5e-3
NODE_SETS = ('inner', 'outer', 'sym_x', 'sym_y', 'z_min', 'z_max')


def ring_counts(h, nz=1, height=None):
    """(n_r, n_t, n_z, height) for a target edge h (m), as demo fem/26 computes them.

    height defaults to nz elements of h; nz defaults to round(height / h)."""
    if not h > 0:
        raise ValueError('element size must be positive')
    n_r = max(1, round((R_OUTER - R_INNER) / h))
    n_t = max(1, math.ceil(0.5 * math.pi * R_OUTER / h))
    if height is None:
        height = h * (nz or 1)
    if nz is None:
        nz = max(1, round(height / h))
    return n_r, n_t, int(nz), float(height)


def ring(n_r, n_t, n_z, height):
    """Mesh dict: coords (N, 3) in m, conn (E, 8) zero-based rows, nsets and elsets (name ->
    zero-based rows), the counts and the radial size h_r (m)."""
    r = np.linspace(R_INNER, R_OUTER, n_r + 1)
    th = np.linspace(0.0, 0.5 * math.pi, n_t + 1)
    z = np.linspace(0.0, height, n_z + 1)
    nr1, nt1 = n_r + 1, n_t + 1
    kk, jj, ii = np.meshgrid(np.arange(n_z + 1), np.arange(nt1), np.arange(nr1), indexing='ij')
    ii, jj, kk = ii.ravel(), jj.ravel(), kk.ravel()
    coords = np.stack([r[ii] * np.cos(th[jj]), r[ii] * np.sin(th[jj]), z[kk]], axis=1)
    # Exact zeros on the cut planes (cos(pi/2) is 6e-17), so the symmetry sets are clean.
    coords[jj == n_t, 0] = 0.0
    coords[jj == 0, 1] = 0.0

    def nid(i, j, k):
        return i + nr1 * (j + nt1 * k)

    k, j, i = np.meshgrid(np.arange(n_z), np.arange(n_t), np.arange(n_r), indexing='ij')
    i, j, k = i.ravel(), j.ravel(), k.ravel()
    conn = np.stack([nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
                     nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)],
                    axis=1).astype(np.int64)
    nsets = {'inner': np.flatnonzero(ii == 0), 'outer': np.flatnonzero(ii == n_r),
             'sym_x': np.flatnonzero(jj == n_t), 'sym_y': np.flatnonzero(jj == 0),
             'z_min': np.flatnonzero(kk == 0), 'z_max': np.flatnonzero(kk == n_z)}
    return dict(coords=coords, conn=conn, nsets=nsets, elsets={'0': np.arange(len(conn), dtype=np.int64)},
                n_r=n_r, n_t=n_t, n_z=n_z, height=float(height), h_r=(R_OUTER - R_INNER) / n_r)


def _id_lines(rows, per_line=16):
    labels = [str(int(r) + 1) for r in rows]
    return [', '.join(labels[i:i + per_line]) for i in range(0, len(labels), per_line)]


def write_inp(path, mesh, heading='V08'):
    """Write the mesh dict of ring() as an Abaqus .inp file with 1-based labels."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        f.write(f'*Heading\n{heading}\n*Node\n')
        for n, (x, y, z) in enumerate(mesh['coords'].tolist()):
            f.write(f'{n + 1}, {x!r}, {y!r}, {z!r}\n')
        f.write('*Element, type=C3D8\n')
        for e, row in enumerate((mesh['conn'] + 1).tolist()):
            f.write(f'{e + 1}, ' + ', '.join(map(str, row)) + '\n')
        for name in NODE_SETS:
            f.write(f'*Nset, nset={name}\n')
            f.write('\n'.join(_id_lines(mesh['nsets'][name])) + '\n')
        for name, rows in mesh['elsets'].items():
            f.write(f'*Elset, elset={name}\n')
            f.write('\n'.join(_id_lines(rows)) + '\n')
    return path


def write(path, h, nz=1, height=None):
    """Build and write the ring for target edge h (m); return the mesh dict."""
    mesh = ring(*ring_counts(h, nz, height))
    write_inp(path, mesh, f'V08 quarter ring h={h!r} m {mesh["n_r"]} x {mesh["n_t"]} x {mesh["n_z"]} HEX8, '
                          f'height {mesh["height"]!r} m')
    return mesh


def summary(mesh):
    n_el = len(mesh['conn'])
    return (f'{mesh["n_r"]} x {mesh["n_t"]} x {mesh["n_z"]} = {n_el:,} HEX8, {len(mesh["coords"]):,} nodes, '
            f'h_r = {mesh["h_r"] * 1e6:.2f} um, outer arc {0.5 * math.pi * R_OUTER / mesh["n_t"] * 1e6:.2f} um, '
            f'height {mesh["height"] * 1e3:g} mm')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--h', type=float, required=True, help='target edge in m')
    p.add_argument('--nz', type=int, default=None, help='axial elements (1 = 2-D slab)')
    p.add_argument('--height', type=float, default=None, help='axial height in m')
    p.add_argument('--out', type=Path, required=True, help='output .inp path')
    a = p.parse_args(argv)
    nz = a.nz if (a.nz is not None or a.height is not None) else 1
    m = write(a.out, a.h, nz, a.height)
    print(f'{a.out}: {summary(m)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
