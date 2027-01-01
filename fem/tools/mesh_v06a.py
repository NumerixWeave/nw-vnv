"""Mesh of the V06a double cantilever beam: two HEX8 arms and a zero-thickness cohesive interface
along the bonded length, written as an Abaqus-style .inp file that the solver reads with meshio.

Geometry in m. x runs from the load line (x = 0) to the root end (x = L). The lower arm spans
-h <= z <= 0, the upper arm 0 <= z <= h. Half the width is modelled, 0 <= y <= b/2, with the
symmetry plane at y = 0; full-width forces, energies and areas are twice the modelled ones.
The element size along x is dx everywhere; nz elements through each arm and ny across the half
width.

The two arms have separate nodes on z = 0 along the whole length. Over the unbonded segment
0 <= x <= a0 nothing joins them (no contact either). Over a0 <= x <= L every pair of facing
element faces is joined by one cohesive element.

Cohesive block, as the solver's mesh reader expects it (Mesh_base.populate_cohesive_block):
one S4 element block (read as meshio 'quad') holding first the faces on the lower arm, element
set COHESIVE_QUAD4, then the coincident faces on the upper arm, element set COHESIVE_QUAD4_top.
Face k of the first set is paired with face k of the second, node by node. Face nodes run
counter-clockwise seen from +z, so the interface normal is +z and the normal opening is the
upper-face displacement minus the lower-face displacement. Both face sets must sit in the same
element block: the reader indexes the first block of the face type with the set indices.

Element set region_0 holds all HEX8 elements (solver region 0, the bulk material). Node sets:
lower_line and upper_line, the nodes on x = 0 at mid-thickness of the lower and upper arm (this
needs an even nz); side_sym, all nodes on y = 0.

Nodes are labelled 1..N in output order, HEX8 elements 1..E, cohesive faces E+1..E+2C.
Needs numpy only.

Example: python tools/mesh_v06a.py /tmp/dcb.inp --dx 5e-4 --nz 2 --ny 2
"""
import argparse
from pathlib import Path

import numpy as np

COHESIVE_BLOCK = 'COHESIVE_QUAD4'
BULK_ELSET = 'region_0'
LENGTH, THICKNESS, WIDTH, CRACK = 0.12, 0.002, 0.02, 0.04


def _count(length, dx, what):
    n = int(round(length / dx))
    if n < 1 or abs(n * dx - length) > 1e-9 * max(length, dx):
        raise ValueError(f'{what} {length} m is not a whole number of elements of size {dx} m')
    return n


def sizes(dx, nz=2, ny=2, L=LENGTH, a0=CRACK):
    """Node, HEX8 and cohesive element counts of the mesh for element size dx (m)."""
    nx = _count(L, dx, 'length')
    nb = nx - _count(a0, dx, 'initial crack')
    nodes = 2 * (nx + 1) * (ny + 1) * (nz + 1)
    return dict(nodes=nodes, hex8=2 * nx * ny * nz, cohesive=nb * ny, nx=nx, ny=ny, nz=nz)


def build(dx, nz=2, ny=2, L=LENGTH, h=THICKNESS, b=WIDTH, a0=CRACK):
    """Mesh arrays (zero-based node indices): coords (N, 3), hex8 (E, 8) in C3D8 order, cohesive
    bottom and top faces (C, 4), node sets, and the geometry. dx, L, h, b, a0 in m."""
    if nz < 2 or nz % 2:
        raise ValueError('nz must be even (the load lines sit at mid-thickness)')
    if ny < 1:
        raise ValueError('ny must be at least 1')
    if not 0 < a0 < L:
        raise ValueError('the initial crack must be shorter than the beam')
    nx = _count(L, dx, 'length')
    ia0 = _count(a0, dx, 'initial crack')
    x = np.linspace(0.0, L, nx + 1)
    y = np.linspace(0.0, b / 2, ny + 1)
    per_arm = (nx + 1) * (ny + 1) * (nz + 1)

    def node(arm, i, j, k):
        return arm * per_arm + i + (nx + 1) * (j + (ny + 1) * k)

    coords = np.empty((2 * per_arm, 3))
    for arm, z0 in ((0, -h), (1, 0.0)):
        z = z0 + h * np.arange(nz + 1) / nz
        kk, jj, ii = np.meshgrid(np.arange(nz + 1), np.arange(ny + 1), np.arange(nx + 1), indexing='ij')
        idx = node(arm, ii, jj, kk).ravel()
        coords[idx] = np.stack([x[ii.ravel()], y[jj.ravel()], z[kk.ravel()]], axis=1)

    hexes = []
    for arm in (0, 1):
        for k in range(nz):
            for j in range(ny):
                for i in range(nx):
                    hexes.append([node(arm, i + p, j + q, k + r) for r in (0, 1)
                                  for p, q in ((0, 0), (1, 0), (1, 1), (0, 1))])
    quad = ((0, 0), (1, 0), (1, 1), (0, 1))
    bottom = [[node(0, i + p, j + q, nz) for p, q in quad] for j in range(ny) for i in range(ia0, nx)]
    top = [[node(1, i + p, j + q, 0) for p, q in quad] for j in range(ny) for i in range(ia0, nx)]
    mid = nz // 2
    nsets = {
        'lower_line': np.array([node(0, 0, j, mid) for j in range(ny + 1)]),
        'upper_line': np.array([node(1, 0, j, mid) for j in range(ny + 1)]),
        'side_sym': np.array(sorted(node(arm, i, 0, k) for arm in (0, 1) for k in range(nz + 1)
                                    for i in range(nx + 1))),
    }
    return dict(coords=coords, hex8=np.array(hexes), coh_bottom=np.array(bottom), coh_top=np.array(top),
                nsets=nsets, dx=dx, nx=nx, ny=ny, nz=nz, L=L, h=h, b=b, a0=a0, half_width=True)


def _ids(values, per_line=16):
    values = [str(int(v)) for v in values]
    return [', '.join(values[i:i + per_line]) for i in range(0, len(values), per_line)]


def write_inp(path, m):
    """Write mesh `m` from build() to `path` (keywords and parameter names in upper case)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ne, nc = len(m['hex8']), len(m['coh_bottom'])
    out = ['** V06a double cantilever beam, half width, two HEX8 arms and a cohesive interface',
           f"** dx={float(m['dx'])!r} nx={m['nx']} ny={m['ny']} nz={m['nz']} L={float(m['L'])!r} "
           f"h={float(m['h'])!r} b={float(m['b'])!r} a0={float(m['a0'])!r} (m)",
           '*NODE']
    out += [f'{n + 1}, {float(c[0])!r}, {float(c[1])!r}, {float(c[2])!r}' for n, c in enumerate(m['coords'])]
    out.append('*ELEMENT, TYPE=C3D8')
    out += [f'{e + 1}, ' + ', '.join(str(v + 1) for v in row) for e, row in enumerate(m['hex8'])]
    out.append('*ELEMENT, TYPE=S4')
    faces = np.concatenate([m['coh_bottom'], m['coh_top']])
    out += [f'{ne + e + 1}, ' + ', '.join(str(v + 1) for v in row) for e, row in enumerate(faces)]
    out.append(f'*ELSET, ELSET={BULK_ELSET}')
    out += _ids(range(1, ne + 1))
    out.append(f'*ELSET, ELSET={COHESIVE_BLOCK}')
    out += _ids(range(ne + 1, ne + nc + 1))
    out.append(f'*ELSET, ELSET={COHESIVE_BLOCK}_top')
    out += _ids(range(ne + nc + 1, ne + 2 * nc + 1))
    for name, rows in m['nsets'].items():
        out.append(f'*NSET, NSET={name}')
        out += _ids(np.asarray(rows) + 1)
    path.write_text('\n'.join(out) + '\n')
    return path


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('out', type=Path)
    P.add_argument('--dx', type=float, default=5e-4, help='element size along x in m')
    P.add_argument('--nz', type=int, default=2, help='elements through each arm thickness (even)')
    P.add_argument('--ny', type=int, default=2, help='elements across the half width')
    a = P.parse_args(argv)
    m = build(a.dx, a.nz, a.ny)
    write_inp(a.out, m)
    s = sizes(a.dx, a.nz, a.ny)
    print(f"{a.out}: {s['nodes']} nodes, {s['hex8']} HEX8, {s['cohesive']} cohesive elements")


if __name__ == '__main__':
    main()
