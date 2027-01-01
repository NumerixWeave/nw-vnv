"""Half-model block of the plane-strain rigid punch case N08, one brick layer deep, written as an
Abaqus .inp file with 8-node (C3D8) or 20-node (C3D20) bricks.

The block fills 0 <= x <= W, 0 <= y <= H, 0 <= z <= t. x = 0 is the symmetry plane through the
punch centre line, y = H the loaded top surface and z the out-of-plane direction. The punch covers
0 <= x <= a of the top surface. The x direction has n_punch cells over [0, a] and n_out cells over
[a, W]; y has n_y cells. Cell sizes grow geometrically away from the punch edge x = a (both x
zones) and away from the top surface (y zone); `grading` is the ratio of the largest to the
smallest cell of each zone (1 gives uniform cells). The depth t is the smallest in-plane cell
size, so the layer stays close to cubic at the punch edge at every refinement.

Mid-edge nodes of C3D20 bricks sit at the midpoints of straight edges. Node sets: sym_x (x = 0),
bottom (y = 0), punch (top surface, x <= a, the edge node included), top_free (top surface,
x > a), right (x = W), punch_edge (top surface at x = a) and all (every node, used to hold the
out-of-plane displacement). Element set bulk holds every element.

NumPy only. Example: python tools/mesh_n08.py --ratio 2 --element hex20 --out /tmp/n08_r2.inp
"""
import argparse
from pathlib import Path

import numpy as np

from vvlib import fem, io

# Cells per zone at mesh ratio 1: across the punch, outside the punch, through the height.
BASE_CELLS = (4, 8, 8)
NODE_SETS = ('sym_x', 'bottom', 'punch', 'top_free', 'right', 'punch_edge', 'all')


def graded(n, length, grading, toward_end):
    """n + 1 points over [0, length] whose cell sizes form a geometric series with largest over
    smallest equal to `grading`; the smallest cell is at the end (toward_end) or at the start."""
    if n < 1 or not length > 0 or not grading >= 1.0:
        raise ValueError('need n >= 1, a positive length and grading >= 1')
    q = grading ** (1.0 / (n - 1)) if n > 1 else 1.0
    sizes = q ** np.arange(n, dtype=np.float64)
    sizes = sizes[::-1] if toward_end else sizes
    x = np.concatenate([[0.0], np.cumsum(sizes)])
    return x * (length / x[-1])


def lines(W, H, a, ratio=1, grading=1.0, cells=BASE_CELLS):
    """Corner coordinates along x and y (m) and the cell counts (n_punch, n_out, n_y)."""
    if not 0 < a < W or not H > 0:
        raise ValueError('need 0 < a < W and H > 0')
    n_p, n_o, n_y = (int(c * ratio) for c in cells)
    xa = graded(n_p, a, grading, toward_end=True)
    xb = a + graded(n_o, W - a, grading, toward_end=False)
    xs = np.concatenate([xa, xb[1:]])
    ys = graded(n_y, H, grading, toward_end=True)
    return xs, ys, (n_p, n_o, n_y)


def block(W, H, a, ratio=1, grading=1.0, element='hex20', cells=BASE_CELLS):
    """Mesh as an io.Mesh (labels from 1, conn in C3D8 or C3D20 order) and a dict with the cell
    counts, depth t (m) and smallest in-plane cell size (m)."""
    if element not in ('hex8', 'hex20'):
        raise ValueError(f'element {element!r} is not hex8 or hex20')
    xs, ys, (n_p, n_o, n_y) = lines(W, H, a, ratio, grading, cells)
    h_min = float(min(np.diff(xs).min(), np.diff(ys).min()))
    t = h_min
    nx, ny = n_p + n_o, n_y
    # Coordinates on the grid of half cells: even indices are corners, odd ones edge midpoints.
    xh = np.empty(2 * nx + 1)
    xh[0::2], xh[1::2] = xs, 0.5 * (xs[1:] + xs[:-1])
    yh = np.empty(2 * ny + 1)
    yh[0::2], yh[1::2] = ys, 0.5 * (ys[1:] + ys[:-1])
    zh = np.array([0.0, 0.5 * t, t])
    if element == 'hex8':
        grid = [(i, j, k) for k in (0, 2) for j in range(0, 2 * ny + 1, 2) for i in range(0, 2 * nx + 1, 2)]
        local = [tuple(int(v) for v in p) for p in fem.CORNERS + 1]
    else:
        full = [(i, j, k) for k in range(3) for j in range(2 * ny + 1) for i in range(2 * nx + 1)]
        grid = [q for q in full if sum(v % 2 for v in q) == 0] + [q for q in full if sum(v % 2 for v in q) == 1]
        local = [tuple(int(v) for v in p) for p in fem.HEX20_NODES + 1]
    row = {q: r for r, q in enumerate(grid)}
    conn = np.array([[row[2 * i + p, 2 * j + q, r] for p, q, r in local] for j in range(ny) for i in range(nx)],
                    dtype=np.int64)
    coords = np.array([[xh[i], yh[j], zh[k]] for i, j, k in grid], dtype=np.float64)
    ix = np.array([q[0] for q in grid])
    jy = np.array([q[1] for q in grid])
    top = jy == 2 * ny
    nsets = {
        'sym_x': np.flatnonzero(ix == 0),
        'bottom': np.flatnonzero(jy == 0),
        'punch': np.flatnonzero(top & (ix <= 2 * n_p)),
        'top_free': np.flatnonzero(top & (ix > 2 * n_p)),
        'right': np.flatnonzero(ix == 2 * nx),
        'punch_edge': np.flatnonzero(top & (ix == 2 * n_p)),
        'all': np.arange(len(grid), dtype=np.int64),
    }
    mesh = io.Mesh(node_ids=np.arange(1, len(grid) + 1), coords=coords, elem_ids=np.arange(1, len(conn) + 1),
                   conn=conn, nsets=nsets, elsets={'bulk': np.arange(len(conn), dtype=np.int64)})
    info = dict(n_punch=n_p, n_out=n_o, n_y=n_y, depth_m=t, h_min_m=h_min, ratio=ratio, grading=float(grading),
                element=element, W_m=float(W), H_m=float(H), a_m=float(a))
    return mesh, info


def _lines(labels, width):
    return [', '.join(str(int(v)) for v in labels[i:i + width]) for i in range(0, len(labels), width)]


def write_inp(path, mesh, heading='N08'):
    """Write the mesh with element set bulk and the node sets of NODE_SETS. An element record holds
    at most 16 numbers per line, so a C3D20 record takes two lines."""
    etype = 'C3D20' if mesh.nodes_per_element == 20 else 'C3D8'
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as w:
        w.write(f'*Heading\n{heading}\n*Node\n')
        for u, x in zip(mesh.node_ids, mesh.coords):
            w.write(f'{int(u)}, ' + ', '.join(f'{v:.17g}' for v in x) + '\n')
        w.write(f'*Element, type={etype}, elset=bulk\n')
        for e, c in zip(mesh.elem_ids, mesh.conn):
            w.write(',\n'.join(_lines([e, *mesh.node_ids[c]], 16)) + '\n')
        for name in NODE_SETS:
            w.write(f'*Nset, nset={name}\n' + '\n'.join(_lines(mesh.node_ids[mesh.nsets[name]], 12)) + '\n')
    return path


def write(path, W, H, a, ratio=1, grading=1.0, element='hex20'):
    """Build and write the block; return the mesh and its info dict."""
    mesh, info = block(W, H, a, ratio, grading, element)
    write_inp(path, mesh, f'N08 punch block ratio {ratio} grading {grading:g} {element}')
    return mesh, info


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--ratio', type=int, default=1, help='mesh ratio (cells per zone times BASE_CELLS)')
    p.add_argument('--grading', type=float, default=1.0, help='largest over smallest cell per zone')
    p.add_argument('--element', choices=['hex8', 'hex20'], default='hex20')
    p.add_argument('--W', type=float, default=0.01, help='block half-width in m')
    p.add_argument('--H', type=float, default=0.01, help='block height in m')
    p.add_argument('--a', type=float, default=0.0025, help='punch half-width in m')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(argv)
    mesh, info = write(a.out, a.W, a.H, a.a, a.ratio, a.grading, a.element)
    print(f'{a.out}: {len(mesh.conn)} {a.element}, {len(mesh.coords)} nodes, depth {info["depth_m"]:g} m')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
