"""Solid cylinder of V02 (finite torsion), HEX8 or HEX20, written as an Abaqus-style .inp file.

Geometry in m: radius R, length L, axis along z, the fixed end at z = 0 and the rotated end at
z = L. The cross-section is an O-grid: a square core of half-width a = CORE_FRACTION R with
n_c x n_c elements, surrounded by four ring blocks of n_r x n_c elements. A ring block maps its
radial parameter t linearly from the side of the core square to the circle, with the polar angle
of the circle point uniform along the side; nodes with t = 1 lie on the circle r = R to round-off.
The section is extruded in n_z equal layers.

Refinement level s gives n_c = 4 s, n_r = 2 s, n_z = 8 s; each level halves every element size.

HEX20 (C3D20) elements take every node from the same mapping at the half parameter, so the
mid-edge nodes on the outer surface also lie on the circle and the curved surface is represented
by quadratic edges. Node order within an element is C3D8 or C3D20 (vvlib.fem); every Jacobian
is positive.

Node sets: fixed_end (z = 0), rotated_end (z = L), side (r = R), mid_section (z = L / 2),
mid_side (r = R and z = L / 2), axis (r = 0). Element set bulk holds every element (solver
region 0). Nodes are labelled 1..N, elements 1..E.

NumPy only. Example: python tools/mesh_v02.py --level 1 --element hex8 --out /tmp/v02_l1.inp
"""
import argparse
import math
from pathlib import Path

import numpy as np

from vvlib import fem, io

RADIUS, LENGTH = 0.005, 0.02
CORE_FRACTION = 0.4
LEVELS = (1, 2, 4, 8)
ELEMENTS = {'hex8': 8, 'hex20': 20}
NODE_SETS = ('fixed_end', 'rotated_end', 'side', 'mid_section', 'mid_side', 'axis')
ELSET = 'bulk'


def divisions(level):
    """(n_c, n_r, n_z) of refinement level `level` (a positive integer)."""
    s = int(level)
    if s < 1:
        raise ValueError('level must be a positive integer')
    return 4 * s, 2 * s, 8 * s


def _blocks(R, n_c, n_r):
    """Cross-section blocks as (ni, nj, map), map(u, v) -> (x, y) for u, v in [0, 1]. The i, j
    axes and +z form a right-handed frame in every block, so the C3D8 order gives a positive
    Jacobian."""
    a = CORE_FRACTION * R

    def core(u, v):
        return -a + 2.0 * a * u, -a + 2.0 * a * v

    out = [(n_c, n_c, core)]
    for q in range(4):
        alpha = 0.5 * math.pi * q
        n = (math.cos(alpha), math.sin(alpha))
        e = (-n[1], n[0])

        def ring(t, s, n=n, e=e, alpha=alpha):
            x0 = a * n[0] + a * (2.0 * s - 1.0) * e[0]
            y0 = a * n[1] + a * (2.0 * s - 1.0) * e[1]
            phi = alpha + (2.0 * s - 1.0) * 0.25 * math.pi
            return (1.0 - t) * x0 + t * R * math.cos(phi), (1.0 - t) * y0 + t * R * math.sin(phi)

        out.append((n_r, n_c, ring))
    return out


def build(level=1, element='hex8', R=RADIUS, L=LENGTH):
    """Cylinder mesh as io.Mesh (coordinates in m, conn in C3D8 or C3D20 order, node sets and
    the element set bulk). Nodes shared by blocks are merged by position."""
    if element not in ELEMENTS:
        raise ValueError(f'element must be one of {", ".join(ELEMENTS)}')
    if not (R > 0 and L > 0):
        raise ValueError('radius and length must be positive')
    n_c, n_r, n_z = divisions(level)
    p = 1 if element == 'hex8' else 2
    local = fem.CORNERS if element == 'hex8' else fem.HEX20_NODES
    offsets = np.rint((local + 1.0) * 0.5 * p).astype(int)  # half-grid offsets of the element nodes
    quantum = 1e-9 * R
    index, coords, conn = {}, [], []

    def node(x, y, z):
        key = (int(round(x / quantum)), int(round(y / quantum)), int(round(z / quantum)))
        row = index.get(key)
        if row is None:
            row = index[key] = len(coords)
            coords.append((x, y, z))
        return row

    for ni, nj, mapping in _blocks(R, n_c, n_r):
        rows = {}
        for k in range(p * n_z + 1):
            z = L * k / (p * n_z)
            for j in range(p * nj + 1):
                for i in range(p * ni + 1):
                    # HEX20 uses corners and mid-edge points only (at most one odd half index).
                    if p == 2 and (i % 2) + (j % 2) + (k % 2) > 1:
                        continue
                    x, y = mapping(i / (p * ni), j / (p * nj))
                    rows[i, j, k] = node(x, y, z)
        for ek in range(n_z):
            for ej in range(nj):
                for ei in range(ni):
                    conn.append([rows[p * ei + o[0], p * ej + o[1], p * ek + o[2]] for o in offsets])
    X = np.array(coords, dtype=np.float64)
    C = np.array(conn, dtype=np.int64)
    mesh = io.Mesh(node_ids=np.arange(1, len(X) + 1), coords=X, elem_ids=np.arange(1, len(C) + 1), conn=C,
                   nsets=node_sets(X, R, L), elsets={ELSET: np.arange(len(C), dtype=np.int64)})
    return mesh


def node_sets(X, R, L, rtol=1e-9):
    """Node sets of the cylinder (rows of X) by position, tolerance rtol times R or L."""
    r = np.hypot(X[:, 0], X[:, 1])
    z = X[:, 2]
    side = np.abs(r - R) <= rtol * R
    mid = np.abs(z - 0.5 * L) <= rtol * L
    return {
        'fixed_end': np.flatnonzero(np.abs(z) <= rtol * L),
        'rotated_end': np.flatnonzero(np.abs(z - L) <= rtol * L),
        'side': np.flatnonzero(side),
        'mid_section': np.flatnonzero(mid),
        'mid_side': np.flatnonzero(side & mid),
        'axis': np.flatnonzero(r <= rtol * R),
    }


def expected_counts(level, element='hex8'):
    """(nodes, elements) of build(level, element), from the block sizes."""
    n_c, n_r, n_z = divisions(level)
    per_layer = n_c * n_c + 4 * n_r * n_c
    # Corner nodes of one section: core (n_c + 1)^2 plus four rings of n_r (n_c) new nodes each
    # (the shared corner lines are counted once).
    corners = (n_c + 1) ** 2 + 4 * n_r * n_c
    if element == 'hex8':
        return corners * (n_z + 1), per_layer * n_z
    # Section edges: core 2 n_c (n_c + 1); each ring n_r n_c tangential and n_r n_c radial edges
    # (the radial edges on the diagonals are shared with the next ring).
    edges = 2 * n_c * (n_c + 1) + 4 * (2 * n_r * n_c)
    return corners * (n_z + 1) + edges * (n_z + 1) + corners * n_z, per_layer * n_z


def summary(mesh, R=RADIUS, L=LENGTH):
    """Counts, smallest Jacobian determinant at the 2x2x2 points and volume against pi R^2 L."""
    _, det, _ = fem.geometry(mesh.coords[mesh.conn], fem.gauss_points()[0])  # ValueError if not positive
    vol = float(fem.volume(mesh.coords, mesh.conn))
    return dict(nodes=int(len(mesh.coords)), elements=int(len(mesh.conn)), nodes_per_element=mesh.nodes_per_element,
                min_jacobian=float(np.min(det)), volume_m3=vol,
                volume_rel_error=vol / (math.pi * R * R * L) - 1.0,
                nsets={k: int(len(v)) for k, v in mesh.nsets.items()})


def _lines(labels, width):
    return [', '.join(str(int(v)) for v in labels[i:i + width]) for i in range(0, len(labels), width)]


def write_inp(path, mesh, heading='V02 solid cylinder'):
    """Write the mesh with 1-based labels: *Node, one *Element block (C3D8 or C3D20) in element set
    bulk, then the node sets. A C3D20 record takes two lines."""
    etype = {8: 'C3D8', 20: 'C3D20'}[mesh.nodes_per_element]
    lines = ['*Heading', heading, '*Node']
    lines += [f'{int(u)}, ' + ', '.join(repr(float(v)) for v in x) for u, x in zip(mesh.node_ids, mesh.coords)]
    lines.append(f'*Element, type={etype}, elset={ELSET}')
    for e, c in zip(mesh.elem_ids, mesh.conn):
        lines.append(',\n'.join(_lines([e, *mesh.node_ids[c]], 16)))
    for name in NODE_SETS:
        lines.append(f'*Nset, nset={name}')
        lines += _lines(mesh.node_ids[mesh.nsets[name]], 16)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n')
    return path


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('--level', type=int, default=1, help='refinement level (1, 2, 4, 8 in the study)')
    P.add_argument('--element', choices=list(ELEMENTS), default='hex8')
    P.add_argument('--radius', type=float, default=RADIUS, help='m')
    P.add_argument('--length', type=float, default=LENGTH, help='m')
    P.add_argument('--out', type=Path, required=True)
    a = P.parse_args(argv)
    mesh = build(a.level, a.element, a.radius, a.length)
    write_inp(a.out, mesh, f'V02 solid cylinder level {a.level} {a.element}')
    s = summary(mesh, a.radius, a.length)
    print(f"{a.out}: {s['nodes']} nodes, {s['elements']} {a.element}, smallest Jacobian {s['min_jacobian']:.3g}, "
          f"volume error {s['volume_rel_error']:.3g}, node sets {s['nsets']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
