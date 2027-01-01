"""Mesh of the V06b end-notched flexure specimen: two HEX8 arms, a zero-thickness cohesive
interface over the bonded length and pre-cracked contact faces over the notch, written as an
Abaqus-style .inp file that the solver reads with meshio. tools/mesh_v06c.py adds the
mixed-mode bending lever to the same arms.

Geometry in m. x runs from the left support (x = 0) to the right support (x = S, the span); the
load line is at midspan, x = S / 2. The notch is measured from the left support: the arms are
unbonded over 0 <= x <= a0. The lower arm spans -h <= z <= 0, the upper arm 0 <= z <= h. Half
the width is modelled, 0 <= y <= b/2, with the symmetry plane at y = 0; full-width forces,
energies and areas are twice the modelled ones. The element size along x is dx everywhere; nz
elements through each arm and ny across the half width. S / dx must be even (a node line at
midspan) and a0 / dx whole.

The arms have separate nodes on z = 0 along the whole length. Every pair of facing element faces
is joined by one cohesive element: over a0 <= x <= S an intact one (set COHESIVE_QUAD4), over
0 <= x <= a0 one that starts fully failed (set PRECRACK_QUAD4, the deck's mesh.precrack_block).
A failed face carries no shear and no tension and keeps the normal penalty in compression, so
the notch faces cannot pass through each other when the specimen closes them.

Cohesive block, as the solver's mesh reader expects it (Mesh_base.populate_cohesive_block): one
S4 element block (read as meshio 'quad') holding, in this order, the lower faces of the intact
interface (COHESIVE_QUAD4), their upper partners (COHESIVE_QUAD4_top), the lower faces of the
failed ones (PRECRACK_QUAD4) and their partners (PRECRACK_QUAD4_top). Face k of a lower set is
paired with face k of its _top set, node by node. Face nodes run counter-clockwise seen from +z,
so the interface normal is +z and the opening is the upper-face displacement minus the lower-face
displacement. The solver puts the intact rows first and the failed rows after them in one
cohesive element.

Element set region_0 holds the arm elements (solver region 0). Node sets: support_left and
support_right, the nodes of the lower face (z = -h) at x = 0 and x = S; load_line, the nodes of
the upper face (z = h) at x = S / 2; lower_end_mid and upper_end_mid, the nodes on x = 0 at
mid-thickness of each arm (needs an even nz); side_sym, all nodes on y = 0.

Nodes are labelled 1..N in output order, HEX8 elements 1..E, cohesive faces from E + 1.
Needs numpy only.

Example: python tools/mesh_v06b.py /tmp/enf.inp --dx 5e-4 --nz 2 --ny 2
"""
import argparse
from pathlib import Path

import numpy as np

COHESIVE_BLOCK = 'COHESIVE_QUAD4'
PRECRACK_BLOCK = 'PRECRACK_QUAD4'
BULK_ELSET = 'region_0'
SPAN, THICKNESS, WIDTH, CRACK = 0.12, 0.002, 0.02, 0.04
QUAD = ((0, 0), (1, 0), (1, 1), (0, 1))


def count(length, dx, what):
    """Number of elements of size dx (m) in `length` (m); ValueError when it is not whole."""
    n = int(round(length / dx))
    if n < 1 or abs(n * dx - length) > 1e-9 * max(length, dx):
        raise ValueError(f'{what} {length} m is not a whole number of elements of size {dx} m')
    return n


def sizes(dx, nz=2, ny=2, S=SPAN, a0=CRACK):
    """Node, HEX8, intact and pre-cracked cohesive element counts for element size dx (m)."""
    nx = count(S, dx, 'span')
    na = count(a0, dx, 'initial crack')
    return dict(nodes=2 * (nx + 1) * (ny + 1) * (nz + 1), hex8=2 * nx * ny * nz, cohesive=(nx - na) * ny,
                precrack=na * ny, nx=nx, ny=ny, nz=nz)


def build(dx, nz=2, ny=2, S=SPAN, h=THICKNESS, b=WIDTH, a0=CRACK):
    """Mesh arrays (zero-based node indices): coords (N, 3), hex8 (E, 8) in C3D8 order, region
    (E,) solver region of each HEX8, intact cohesive bottom and top faces (C, 4), pre-cracked
    bottom and top faces (P, 4), node sets and the geometry. dx, S, h, b, a0 in m."""
    if nz < 2 or nz % 2:
        raise ValueError('nz must be even (the end lines sit at mid-thickness)')
    if ny < 1:
        raise ValueError('ny must be at least 1')
    if not 0 < a0 < S:
        raise ValueError('the initial crack must be shorter than the span')
    nx = count(S, dx, 'span')
    if nx % 2:
        raise ValueError(f'span {S} m over dx {dx} m gives an odd element count; midspan needs a node line')
    ia0 = count(a0, dx, 'initial crack')
    x = np.linspace(0.0, S, nx + 1)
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

    hexes = [[node(arm, i + p, j + q, k + r) for r in (0, 1) for p, q in QUAD]
             for arm in (0, 1) for k in range(nz) for j in range(ny) for i in range(nx)]

    def faces(arm, k, i0, i1):
        return [[node(arm, i + p, j + q, k) for p, q in QUAD] for j in range(ny) for i in range(i0, i1)]

    mid = nz // 2
    lines = {
        'support_left': [node(0, 0, j, 0) for j in range(ny + 1)],
        'support_right': [node(0, nx, j, 0) for j in range(ny + 1)],
        'load_line': [node(1, nx // 2, j, nz) for j in range(ny + 1)],
        'lower_end_mid': [node(0, 0, j, mid) for j in range(ny + 1)],
        'upper_end_mid': [node(1, 0, j, mid) for j in range(ny + 1)],
    }
    nsets = {k: np.array(v) for k, v in lines.items()}
    nsets['side_sym'] = np.flatnonzero(np.isclose(coords[:, 1], 0.0))
    return dict(coords=coords, hex8=np.array(hexes), region=np.zeros(len(hexes), dtype=int),
                coh_bottom=np.array(faces(0, nz, ia0, nx)), coh_top=np.array(faces(1, 0, ia0, nx)),
                pre_bottom=np.array(faces(0, nz, 0, ia0)), pre_top=np.array(faces(1, 0, 0, ia0)),
                nsets=nsets, dx=dx, nx=nx, ny=ny, nz=nz, S=S, L=S / 2, h=h, b=b, a0=a0, half_width=True,
                n_crack_faces=ia0 * ny, node_index=node)


def solver_connectivity(m):
    """Cohesive connectivity (rows, 8) in the solver's row order: intact rows, then failed rows."""
    return np.concatenate([np.concatenate([m['coh_bottom'], m['coh_top']], axis=1),
                           np.concatenate([m['pre_bottom'], m['pre_top']], axis=1)])


def _ids(values, per_line=16):
    values = [str(int(v)) for v in values]
    return [', '.join(values[i:i + per_line]) for i in range(0, len(values), per_line)]


def write_inp(path, m, title='V06b end-notched flexure, half width, two HEX8 arms, cohesive interface and '
                             'pre-cracked faces'):
    """Write mesh `m` from build() (or mesh_v06c.build()) to `path`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ne = len(m['hex8'])
    nc, npre = len(m['coh_bottom']), len(m['pre_bottom'])
    out = [f'** {title}',
           f"** dx={float(m['dx'])!r} nx={m['nx']} ny={m['ny']} nz={m['nz']} S={float(m['S'])!r} "
           f"h={float(m['h'])!r} b={float(m['b'])!r} a0={float(m['a0'])!r} (m)",
           '*NODE']
    out += [f'{n + 1}, {float(c[0])!r}, {float(c[1])!r}, {float(c[2])!r}' for n, c in enumerate(m['coords'])]
    out.append('*ELEMENT, TYPE=C3D8')
    out += [f'{e + 1}, ' + ', '.join(str(v + 1) for v in row) for e, row in enumerate(m['hex8'])]
    out.append('*ELEMENT, TYPE=S4')
    faces = np.concatenate([m['coh_bottom'], m['coh_top'], m['pre_bottom'], m['pre_top']])
    out += [f'{ne + e + 1}, ' + ', '.join(str(v + 1) for v in row) for e, row in enumerate(faces)]
    for r in sorted(set(int(v) for v in m['region'])):
        out.append(f'*ELSET, ELSET=region_{r}')
        out += _ids(np.flatnonzero(m['region'] == r) + 1)
    first = ne + 1
    for name, n in ((COHESIVE_BLOCK, nc), (COHESIVE_BLOCK + '_top', nc), (PRECRACK_BLOCK, npre),
                    (PRECRACK_BLOCK + '_top', npre)):
        out.append(f'*ELSET, ELSET={name}')
        out += _ids(range(first, first + n))
        first += n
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
    write_inp(a.out, build(a.dx, a.nz, a.ny))
    s = sizes(a.dx, a.nz, a.ny)
    print(f"{a.out}: {s['nodes']} nodes, {s['hex8']} HEX8, {s['cohesive']} intact and {s['precrack']} "
          f"pre-cracked cohesive elements")


if __name__ == '__main__':
    main()
