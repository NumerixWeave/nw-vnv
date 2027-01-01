"""Quarter of the wrapped thick cylinder of case N06 (liner a <= r <= b, wrap b <= r <= c), one
element layer of height h along z, written as an Abaqus .inp file with C3D8 or C3D20 elements.

The grid is structured in (r, theta, z): n_liner elements across the liner and n_wrap across the
wrap, equally spaced in r within each layer, n_theta elements over 0 <= theta <= 90 degrees and one
element through the height. Liner and wrap share the nodes at r = b (a bonded interface with
coincident nodes). Element axis xi runs outwards in r, eta in theta, zeta in z, so the C3D8 and
C3D20 node orders give positive Jacobians. HEX8 corners lie on the circles (chordal faces); HEX20
mid-edge nodes sit at the half angle on the circles, so the curved faces are on the true geometry,
and at the mid-radius of radial edges.

Node sets (every node, mid-edge nodes included, that meets the condition): plane_y (theta = 0),
plane_x (theta = 90 degrees), bottom (z = 0), top (z = h), bore and r_inner (r = a), r_bond
(r = b), r_outer (r = c). Element set bulk holds every element (material region 0). Which layer
an element belongs to follows from the mean radius of its corners (vvlib.n06.element_layers).

NumPy only. Example: python tools/mesh_n06.py --radial 4 --angular 16 --element hex20 --out /tmp/n06.inp
"""
import argparse
import math
from pathlib import Path

import numpy as np

import build_hex20
from vvlib import fem, io

RADII_M = (0.023, 0.025, 0.027)
HEIGHT_M = 1.0e-3
BORE_FACE = build_hex20.BORE_FACE  # local face xi = -1 of fem.FACES / fem.HEX20_FACES


def radius_map(n_liner, n_wrap, radii=RADII_M):
    """Radius (m) as a function of the radial grid parameter x in [0, 1]: equal spacing within
    each layer, the bond at x = n_liner / (n_liner + n_wrap)."""
    a, b, c = radii
    n = n_liner + n_wrap

    def r(x):
        s = x * n
        if s <= n_liner:
            return a + s * (b - a) / n_liner
        return b + (s - n_liner) * (c - b) / n_wrap
    return r


def position(n_liner, n_wrap, height, radii=RADII_M):
    """Mapping of the unit cube to the quarter cylinder: x radial, y angular from the x axis, z axial."""
    r = radius_map(n_liner, n_wrap, radii)

    def pos(x, y, z):
        rho, phi = r(x), y * math.pi / 2
        return rho * math.cos(phi), rho * math.sin(phi), z * height
    return pos


def _tags(bond):
    """Node set tests on grid indices i, j, k with largest values i_max, j_max, k_max; `bond` is
    the radial index of r = b on that grid."""
    def tag(i, j, k, i_max, j_max, k_max):
        return dict(plane_y=j == 0, plane_x=j == j_max, bottom=k == 0, top=k == k_max, bore=i == 0,
                    r_inner=i == 0, r_bond=i == bond, r_outer=i == i_max)
    return tag


def hex8_grid(nx, ny, position_fn, tag):
    """C3D8 mesh of nx x ny x 1 elements in the node and element order of tools/build_starters.py."""
    nz = 1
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


def build(n_liner, n_wrap, n_theta, element='hex8', height=HEIGHT_M, radii=RADII_M):
    """Mesh of the quarter cylinder (see the module docstring); elements are ordered with the
    radial index fastest, then the angular index."""
    if min(n_liner, n_wrap, n_theta) < 1:
        raise ValueError('element counts must be at least 1')
    nx = n_liner + n_wrap
    pos = position(n_liner, n_wrap, height, radii)
    if element == 'hex8':
        mesh = hex8_grid(nx, n_theta, pos, _tags(n_liner))
    elif element == 'hex20':
        mesh = build_hex20.brick_grid(nx, n_theta, 1, pos, _tags(2 * n_liner))
    else:
        raise ValueError(f'element {element!r} is not hex8 or hex20')
    mesh.elsets = {'bulk': np.arange(len(mesh.conn), dtype=np.int64)}
    return mesh


def bore_elements(mesh, n_liner, n_wrap):
    """Element rows with a face on the bore (radial index 0)."""
    return np.arange(0, len(mesh.conn), n_liner + n_wrap)


def pressure_forces(mesh, n_liner, n_wrap, pressure):
    """Consistent nodal forces (N, 3) in N of a pressure (Pa) on the bore, pushing outwards, and the
    loaded area (m^2). HEX8: the chordal faces are planar, so each corner takes a quarter of p times
    the face area vector. HEX20: the curved 8-node faces with 3x3 Gauss points
    (build_hex20.face_forces)."""
    elements = bore_elements(mesh, n_liner, n_wrap)
    if mesh.nodes_per_element == 20:
        faces = mesh.conn[elements][:, np.array(fem.HEX20_FACES[BORE_FACE])]
        # The mapped element centres: on a coarse angular grid the mean of the corners lies
        # outside the curved bore face and would fail the outward-normal check.
        centres = np.einsum('a,eai->ei', fem.shape(np.zeros(3), 20), mesh.coords[mesh.conn[elements]])
        fe, area = build_hex20.face_forces(mesh.coords[faces], pressure, centres)
        F = np.zeros_like(mesh.coords)
        np.add.at(F, faces, fe)
        F[np.abs(F) <= 1e-13 * np.abs(F).max()] = 0.0
        return F, area
    F = np.zeros_like(mesh.coords)
    area = 0.0
    for e in elements:
        face = mesh.conn[e][list(fem.FACES[BORE_FACE])]
        X = mesh.coords[face]
        # Face (3, 0, 4, 7): the area vector of a planar quad is half the cross product of its diagonals.
        normal_in = 0.5 * np.cross(X[2] - X[0], X[3] - X[1])
        centre = mesh.coords[mesh.conn[e]].mean(axis=0)
        if np.dot(normal_in, centre - X.mean(axis=0)) < 0:
            normal_in = -normal_in
        area += float(np.linalg.norm(normal_in))
        for u in face:
            F[u] += pressure * normal_in / 4
    return F, area


def write_inp(path, mesh, heading='N06'):
    """Write the mesh with element set bulk and its node sets."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    etype = {8: 'C3D8', 20: 'C3D20'}[mesh.nodes_per_element]
    build_hex20.write_inp(path, heading, mesh, etype)
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--radial', type=int, required=True, help='elements across each layer')
    p.add_argument('--angular', type=int, required=True, help='elements over 90 degrees')
    p.add_argument('--element', choices=['hex8', 'hex20'], default='hex8')
    p.add_argument('--height', type=float, default=HEIGHT_M, help='axial height in m')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(argv)
    m = build(a.radial, a.radial, a.angular, a.element, a.height)
    write_inp(a.out, m, f'N06 quarter cylinder {a.radial}+{a.radial} x {a.angular} {a.element}')
    print(f'{a.out}: {len(m.conn)} {a.element}, {len(m.coords)} nodes')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
