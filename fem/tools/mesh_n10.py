"""Curved cantilever of N10 (NAFEMS 3DNLG-5), HEX8 or HEX20 solids, written as an Abaqus-style
.inp file.

Geometry in mm (the units of the benchmark): the centreline is a circular arc of radius R = 100
and opening angle 45 degrees in the x-y plane, the section a square of side h = 1. The root
centroid sits at the origin with the centreline tangent along +y, and the arc bends towards +x
about the centre of curvature C = (R, 0, 0):

    X(a, b, phi) = (R - (R + a) cos phi, (R + a) sin phi, b),   phi in [0, pi/4],
                   a, b in [-h/2, h/2],

with a the radial coordinate (outward from C) and b along z. The undeformed tip centroid is
(R (1 - cos 45), R sin 45, 0) = (29.29, 70.71, 0). Pz acts along +z, normal to the plane of the
arc. vvlib/n10.py gives the reasons for this frame.

Divisions: n_arc elements along the arc, n_sec x n_sec across the section, all equal in their
parameter. Element axes (xi_1, xi_2, xi_3) follow (a, b, phi), a right-handed frame, so the C3D8
order gives positive Jacobians. HEX20 mid-edge nodes take the same mapping at the half
parameter, so the arc edges are quadratic and the curved faces are close to the true cylinders.

Node sets: root (phi = 0), tip (phi = pi/4), and root_centroid / tip_centroid (a = b = 0) when
such a node exists (n_sec even, or HEX20 with n_sec odd has none). Element set bulk holds every
element (solver region 0). Nodes are labelled 1..N, elements 1..E.

tip_weights() gives the consistent weights int N_a dA of the tip face nodes; the driver applies
the end load as P times these weights over the face area, which is a uniform dead traction, so
its resultant is P e_z through the face centroid.

NumPy only. Example: python tools/mesh_n10.py --arc 16 --sec 2 --element hex20 --out /tmp/n10.inp
"""
import argparse
import math
from pathlib import Path

import numpy as np

from vvlib import fem, io

RADIUS_MM, ANGLE_RAD, SIDE_MM = 100.0, 0.25 * math.pi, 1.0
ELEMENTS = {'hex8': 8, 'hex20': 20}
NODE_SETS = ('root', 'tip', 'root_centroid', 'tip_centroid')
ELSET = 'bulk'


def point(a, b, phi, R=RADIUS_MM):
    """Reference coordinates (mm) of section point (a, b) at arc angle phi; arrays broadcast."""
    a, b, phi = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float), np.asarray(phi, float))
    return np.stack([R - (R + a) * np.cos(phi), (R + a) * np.sin(phi), b], axis=-1)


def build(n_arc=16, n_sec=2, element='hex20', R=RADIUS_MM, angle=ANGLE_RAD, h=SIDE_MM):
    """Curved cantilever mesh as io.Mesh (coordinates in mm, conn in C3D8 or C3D20 order, node
    sets and the element set bulk)."""
    if element not in ELEMENTS:
        raise ValueError(f'element must be one of {", ".join(ELEMENTS)}')
    if int(n_arc) < 1 or int(n_sec) < 1:
        raise ValueError('n_arc and n_sec must be positive integers')
    if not (R > 0 and h > 0 and 0 < angle < math.pi):
        raise ValueError('radius and side must be positive and the angle in (0, pi)')
    n_arc, n_sec = int(n_arc), int(n_sec)
    p = 1 if element == 'hex8' else 2
    local = fem.CORNERS if element == 'hex8' else fem.HEX20_NODES
    offsets = np.rint((local + 1.0) * 0.5 * p).astype(int)
    rows, coords = {}, []
    for k in range(p * n_arc + 1):
        phi = angle * k / (p * n_arc)
        for j in range(p * n_sec + 1):
            b = h * (j / (p * n_sec) - 0.5)
            for i in range(p * n_sec + 1):
                if p == 2 and (i % 2) + (j % 2) + (k % 2) > 1:
                    continue  # HEX20 uses corners and mid-edge points only
                a = h * (i / (p * n_sec) - 0.5)
                rows[i, j, k] = len(coords)
                coords.append(point(a, b, phi, R))
    conn = [[rows[p * ei + o[0], p * ej + o[1], p * ek + o[2]] for o in offsets]
            for ek in range(n_arc) for ej in range(n_sec) for ei in range(n_sec)]
    X = np.array(coords, dtype=np.float64)
    C = np.array(conn, dtype=np.int64)
    return io.Mesh(node_ids=np.arange(1, len(X) + 1), coords=X, elem_ids=np.arange(1, len(C) + 1), conn=C,
                   nsets=node_sets(X, R, angle, h), elsets={ELSET: np.arange(len(C), dtype=np.int64)})


def section_coords(X, R=RADIUS_MM):
    """(a, b, phi) of reference points X (N, 3): radial offset from the centreline, z, arc angle."""
    dx, dy = X[:, 0] - R, X[:, 1]
    return np.hypot(dx, dy) - R, X[:, 2], np.arctan2(dy, -dx)


def node_sets(X, R=RADIUS_MM, angle=ANGLE_RAD, h=SIDE_MM, rtol=1e-9):
    """Node sets of the cantilever (rows of X) by position; tolerance rtol times h or the angle."""
    a, b, phi = section_coords(X, R)
    root = np.abs(phi) <= rtol * angle
    tip = np.abs(phi - angle) <= rtol * angle
    centre = (np.abs(a) <= rtol * h) & (np.abs(b) <= rtol * h)
    return {'root': np.flatnonzero(root), 'tip': np.flatnonzero(tip),
            'root_centroid': np.flatnonzero(root & centre), 'tip_centroid': np.flatnonzero(tip & centre)}


def expected_counts(n_arc, n_sec, element='hex20'):
    """(nodes, elements) of build(n_arc, n_sec, element)."""
    m, s = int(n_arc), int(n_sec)
    corner_layer = (s + 1) ** 2
    if element == 'hex8':
        return corner_layer * (m + 1), m * s * s
    edge_layer = corner_layer + 2 * s * (s + 1)  # corners and in-section mid-edge nodes
    return edge_layer * (m + 1) + corner_layer * m, m * s * s


def tip_weights(mesh, n_gauss=3):
    """Consistent weights w (N,) of the tip face, w_a = int N_a dA over the faces xi_3 = +1 of the
    last element layer (mm^2); zero off the tip. Sums to the face area h^2. A uniform traction
    t e_z on the face gives the nodal forces t w_a e_z; for HEX20 the corner weights are
    negative, as for any serendipity face."""
    n = mesh.nodes_per_element
    tip = np.zeros(len(mesh.coords), dtype=bool)
    tip[mesh.nsets['tip']] = True
    ab, wq = fem.face_rule(n_gauss)
    xi = np.column_stack([ab, np.ones(len(ab))])
    N, dN = fem.shape(xi, n), fem.dshape(xi, n)
    w = np.zeros(len(mesh.coords))
    for conn in mesh.conn:
        on = tip[conn]
        if not np.any(on):
            continue
        Xe = mesh.coords[conn]
        J = np.einsum('ai,qaj->qij', Xe, dN)
        area = np.linalg.norm(np.cross(J[:, :, 0], J[:, :, 1]), axis=1)
        contrib = np.einsum('qa,q->a', N, wq * area)
        if np.any(np.abs(contrib[~on]) > 1e-12 * np.abs(contrib[on]).max()):
            raise ValueError('a face xi_3 = +1 of a tip element has nodes off the tip set')
        np.add.at(w, conn, np.where(on, contrib, 0.0))
    return w


def summary(mesh, R=RADIUS_MM, angle=ANGLE_RAD, h=SIDE_MM):
    """Counts, smallest Jacobian determinant at the 2x2x2 points, volume against R angle h^2 and
    the tip face area from tip_weights."""
    _, det, _ = fem.geometry(mesh.coords[mesh.conn], fem.gauss_points()[0])
    vol = float(fem.volume(mesh.coords, mesh.conn))
    return dict(nodes=int(len(mesh.coords)), elements=int(len(mesh.conn)), nodes_per_element=mesh.nodes_per_element,
                min_jacobian=float(np.min(det)), volume_mm3=vol, volume_rel_error=vol / (R * angle * h * h) - 1.0,
                tip_area_mm2=float(tip_weights(mesh).sum()), nsets={k: int(len(v)) for k, v in mesh.nsets.items()})


def _lines(labels, width):
    return [', '.join(str(int(v)) for v in labels[i:i + width]) for i in range(0, len(labels), width)]


def write_inp(path, mesh, heading='N10 curved cantilever', extra_nsets=None):
    """Write the mesh with 1-based labels: *Node, one *Element block (C3D8 or C3D20) in element set
    bulk, the node sets of NODE_SETS that are not empty, then `extra_nsets` ({name: rows})."""
    etype = {8: 'C3D8', 20: 'C3D20'}[mesh.nodes_per_element]
    lines = ['*Heading', heading, '*Node']
    lines += [f'{int(u)}, ' + ', '.join(repr(float(v)) for v in x) for u, x in zip(mesh.node_ids, mesh.coords)]
    lines.append(f'*Element, type={etype}, elset={ELSET}')
    for e, c in zip(mesh.elem_ids, mesh.conn):
        lines.append(',\n'.join(_lines([e, *mesh.node_ids[c]], 16)))
    sets = {k: mesh.nsets[k] for k in NODE_SETS if len(mesh.nsets.get(k, ()))}
    sets.update(extra_nsets or {})
    for name, rows in sets.items():
        lines.append(f'*Nset, nset={name}')
        lines += _lines(mesh.node_ids[np.asarray(rows, dtype=np.int64)], 16)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n')
    return path


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('--arc', type=int, default=16, help='elements along the arc (16, 32, 64 in the study)')
    P.add_argument('--sec', type=int, default=2, help='elements across each side of the section')
    P.add_argument('--element', choices=list(ELEMENTS), default='hex20')
    P.add_argument('--out', type=Path, required=True)
    a = P.parse_args(argv)
    mesh = build(a.arc, a.sec, a.element)
    write_inp(a.out, mesh, f'N10 curved cantilever arc {a.arc} section {a.sec} {a.element}')
    s = summary(mesh)
    print(f"{a.out}: {s['nodes']} nodes, {s['elements']} {a.element}, smallest Jacobian {s['min_jacobian']:.3g}, "
          f"volume error {s['volume_rel_error']:.3g}, tip area {s['tip_area_mm2']:.12g} mm^2, node sets {s['nsets']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
