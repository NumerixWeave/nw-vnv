"""Quarter of the laminated strip of case N05 (NAFEMS R0031 test 1), with every ply meshed on its
own, written as an Abaqus .inp file with C3D8 or C3D20 elements.

Frame of the drawing: x along the strip with the support line A at x = 0 and the load line C at
x = L / 2 (the mid-span symmetry plane); y across the width with the mid-width symmetry plane at
y = 0 and the free edge at y = b / 2; z through the thickness, upwards, from -t / 2 to t / 2. The
strip runs from x = -overhang to x = L / 2.

The grid is structured: n_over elements over the overhang and n_span between A and C, equally
spaced in each part; n_width elements over the half width; the plies, bottom first, with
ply_elements[k] equal element layers in ply k. Plies share the nodes of their interfaces (a
bonded laminate with coincident nodes). HEX20 mid-edge nodes sit at the mid-points of straight
edges. Elements are ordered x fastest, then y, then z.

Node sets (every node, mid-edge nodes included, that meets the condition): sym_x (x = L / 2),
sym_y (y = 0), free_edge (y = b / 2), bottom, top, support_A (x = 0 on the bottom face), load_C
(x = L / 2 on the top face), point_E (x = L / 2, y = 0, bottom), column_D and column_E (the
through-thickness node lines at x = x_D and x = L / 2 on y = 0). Element set bulk holds every
element; the ply of an element follows from the height of its centre (vvlib.n05.element_plies).

NumPy only. Example: python tools/mesh_n05.py --span 12 --width 2 --ply 1 --out /tmp/n05.inp
"""
import argparse
from pathlib import Path

import numpy as np

import build_hex20
from vvlib import io
from vvlib.n05 import GEOMETRY


def axis_map(segments):
    """Coordinate as a function of the grid parameter s in [0, 1] for consecutive segments
    [(start, end, elements), ...]: equal spacing within each segment. Half-element parameters give
    the mid-points (for HEX20 mid-edge nodes)."""
    counts = np.array([n for _, _, n in segments], dtype=float)
    total = counts.sum()
    edges = np.concatenate([[0.0], np.cumsum(counts)])

    def f(s):
        u = s * total
        k = int(np.clip(np.searchsorted(edges, u, side='right') - 1, 0, len(segments) - 1))
        a, b, n = segments[k]
        return a + (u - edges[k]) * (b - a) / n
    return f


def ply_interfaces(thicknesses):
    """Interface heights z (n + 1,) in m of plies of the given thicknesses, centred on z = 0."""
    t = np.asarray(thicknesses, dtype=float)
    return np.concatenate([[0.0], np.cumsum(t)]) - t.sum() / 2


def ply_counts(n, thicknesses, scaled=False):
    """Element layers per ply: n in every ply, or with `scaled` n times the ply thickness over the
    thinnest ply (rounded), so every layer has about the same height."""
    t = np.asarray(thicknesses, dtype=float)
    if not scaled:
        return [int(n)] * len(t)
    return [int(n) * max(1, int(round(v / t.min()))) for v in t]


class Layout:
    """Element counts and coordinates of one mesh: x, y, z segment lists and the grid indices of
    the support line, the D column and the load plane (on the corner grid)."""

    def __init__(self, n_span, n_width, ply_elements, n_over=None, geometry=None):
        g = dict(GEOMETRY, **(geometry or {}))
        half = g['span_m'] / 2
        if n_over is None:
            n_over = max(1, int(round(n_span * g['overhang_m'] / half))) if g['overhang_m'] > 0 else 0
        if n_span < 2 or n_span % 2 or n_width < 1 or min(ply_elements) < 1 or n_over < 0:
            raise ValueError('n_span must be even and at least 2; other counts at least 1')
        if (n_over == 0) != (g['overhang_m'] == 0):
            raise ValueError('an overhang needs at least one element, and elements need an overhang')
        if len(ply_elements) != len(g['ply_thickness_m']):
            raise ValueError(f'{len(ply_elements)} ply element counts for {len(g["ply_thickness_m"])} plies')
        self.geometry, self.n_over, self.n_span, self.n_width = g, int(n_over), int(n_span), int(n_width)
        self.ply_elements = [int(v) for v in ply_elements]
        self.x_seg = ([(-g['overhang_m'], 0.0, self.n_over)] if self.n_over else []) + [(0.0, half, self.n_span)]
        self.y_seg = [(0.0, g['width_m'] / 2, self.n_width)]
        zi = ply_interfaces(g['ply_thickness_m'])
        self.z_seg = [(zi[k], zi[k + 1], n) for k, n in enumerate(self.ply_elements)]
        self.z_interfaces = zi
        self.nx, self.ny, self.nz = self.n_over + self.n_span, self.n_width, sum(self.ply_elements)
        self.i_A = self.n_over
        self.i_D = self.n_over + int(round(self.n_span * g['x_D_m'] / half))
        if not np.isclose(self.i_D - self.n_over, self.n_span * g['x_D_m'] / half):
            raise ValueError(f'x_D = {g["x_D_m"]} m is not a node line of {self.n_span} span elements')

    def position(self):
        fx, fy, fz = axis_map(self.x_seg), axis_map(self.y_seg), axis_map(self.z_seg)
        return lambda x, y, z: (fx(x), fy(y), fz(z))

    def tag(self, scale):
        """Node set tests on grid indices (corner grid times `scale`: 1 for HEX8, 2 for HEX20)."""
        iA, iD = scale * self.i_A, scale * self.i_D

        def t(i, j, k, i_max, j_max, k_max):
            column = j == 0
            return dict(sym_x=i == i_max, sym_y=j == 0, free_edge=j == j_max, bottom=k == 0, top=k == k_max,
                        support_A=(i == iA) and k == 0, load_C=(i == i_max) and k == k_max,
                        point_E=(i == i_max) and column and k == 0, column_D=(i == iD) and column,
                        column_E=(i == i_max) and column)
        return t


def hex8_grid(nx, ny, nz, position_fn, tag):
    """C3D8 mesh of nx x ny x nz elements; nodes x fastest, then y, then z."""
    coords, nsets = [], {}

    def node(i, j, k):
        return i + (nx + 1) * (j + (ny + 1) * k)
    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                coords.append(position_fn(i / nx, j / ny, k / nz))
                for label, inside in tag(i, j, k, nx, ny, nz).items():
                    if inside:
                        nsets.setdefault(label, []).append(node(i, j, k))
    conn = [[node(i + a, j + b, k + d) for d in (0, 1) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
            for k in range(nz) for j in range(ny) for i in range(nx)]
    return io.Mesh(node_ids=np.arange(1, len(coords) + 1), coords=np.array(coords, dtype=float),
                   elem_ids=np.arange(1, len(conn) + 1), conn=np.array(conn, dtype=np.int64),
                   nsets={k: np.array(v, dtype=np.int64) for k, v in nsets.items()})


def build(layout, element='hex8'):
    """Mesh of the quarter strip for a Layout (see the module docstring)."""
    pos = layout.position()
    if element == 'hex8':
        mesh = hex8_grid(layout.nx, layout.ny, layout.nz, pos, layout.tag(1))
    elif element == 'hex20':
        mesh = build_hex20.brick_grid(layout.nx, layout.ny, layout.nz, pos, layout.tag(2))
    else:
        raise ValueError(f'element {element!r} is not hex8 or hex20')
    mesh.elsets = {'bulk': np.arange(len(mesh.conn), dtype=np.int64)}
    return mesh


def line_load_forces(mesh, layout, q):
    """Consistent nodal forces (N, 3) in N of the line force q (N per m of width, downwards) at C.
    The load line lies on the mid-span symmetry plane, so the quarter carries q / 2 per m of its
    half width. Linear edges give each end half the edge load; quadratic edges give the ends 1/6
    and the mid-edge node 2/3."""
    rows = mesh.nsets['load_C']
    y = mesh.coords[rows, 1]
    order = np.argsort(y)
    rows, y = rows[order], y[order]
    F = np.zeros_like(mesh.coords)
    line = 0.5 * float(q)
    if mesh.nodes_per_element == 8:
        for a, b in zip(range(len(rows) - 1), range(1, len(rows))):
            h = y[b] - y[a]
            F[rows[a], 2] -= line * h / 2
            F[rows[b], 2] -= line * h / 2
    else:
        for a in range(0, len(rows) - 2, 2):
            h = y[a + 2] - y[a]
            F[rows[a], 2] -= line * h / 6
            F[rows[a + 1], 2] -= line * 2 * h / 3
            F[rows[a + 2], 2] -= line * h / 6
    return F


def write_inp(path, mesh, heading='N05'):
    """Write the mesh with element set bulk and its node sets."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    etype = {8: 'C3D8', 20: 'C3D20'}[mesh.nodes_per_element]
    build_hex20.write_inp(path, heading, mesh, etype)
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--span', type=int, required=True, help='elements between A and C (even)')
    p.add_argument('--width', type=int, required=True, help='elements over the half width')
    p.add_argument('--ply', type=int, required=True, help='element layers per ply')
    p.add_argument('--scaled-plies', action='store_true', help='layers in proportion to ply thickness')
    p.add_argument('--element', choices=['hex8', 'hex20'], default='hex8')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(argv)
    lay = Layout(a.span, a.width, ply_counts(a.ply, GEOMETRY['ply_thickness_m'], a.scaled_plies))
    m = build(lay, a.element)
    write_inp(a.out, m, f'N05 quarter strip {a.span}x{a.width}x{lay.nz} {a.element}')
    print(f'{a.out}: {len(m.conn)} {a.element}, {len(m.coords)} nodes')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
