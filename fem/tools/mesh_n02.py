"""Meshes of N02 (NAFEMS LE11): the solid of revolution and the patch-test cube, HEX8 or HEX20,
written as Abaqus-style .inp files.

Solid of revolution. The meridian section lies in the (r, z) plane, axis of revolution z. It is a
chain of zones from the face on z = 0 to the end face HIH'I'; each zone has an inner and an outer
boundary curve (a line or a circular arc), both parametrised by s in [0, 1], and every section point
is (1 - t) inner(s) + t outer(s), t in [0, 1] through the wall. Consecutive zones share their
through-wall edge. The section is revolved over the quarter 0 <= theta <= 90 degrees, so the
symmetry planes are y = 0 (theta = 0) and x = 0 (theta = 90 degrees).

The meridian comes from a geometry dict (built in: GEOMETRY_LE11; or a JSON file with the same
keys). Its 'status' says what it rests on: 'vendor_transcription' (the built-in table), 'p18' (read
from the original NAFEMS P18 drawing) or 'placeholder' (made up, for tests). The extraction judges
the axial stress at A only for the first two (vendor_transcription provisionally).

GEOMETRY_LE11 is the LE11 drawing as transcribed in the ESRD StressCheck benchmark guide (2018,
p. 32 figure), with the boundary conditions and the target of the Abaqus LE11 page; ESRD's axis y
is z here and its (x, z) are (x, y). In (r, z), m: base on z = 0 from r = 1.0 (point A) to 1.4;
inner surface a sphere of radius 1.0 about the origin up to 45 degrees, (1/sqrt 2, 1/sqrt 2), then
the cylinder r = 1/sqrt 2 to the top z = 1.79; outer surface a sphere of radius 1.4 about the
origin up to z = 0.7 (r = sqrt(1.96 - 0.49)), a straight taper to (1.0, 1.39) and the cylinder
r = 1.0 to z = 1.79. The top face z = 1.79 is HIH'I' (ESRD BCDE). Zones: the spherical zone, the
two 0.345 m bands of the taper (the line at z = 1.045 is a zone boundary) and the top cylinder.
The inner sphere ends at z = 0.7071 and the outer one at z = 0.7, so the first zone boundary runs
from the 45 degree point of the inner sphere to the start of the taper, (1.2124, 0.7); it is a
mesh line, not a feature of the body, and both curved boundaries stay exact.

Refinement level s multiplies every division count of the geometry file by s (wall, hoop and the
divisions of each zone). HEX20 (C3D20) elements take every node from the same mapping at the half
parameter, so mid-edge nodes lie on the arcs of the meridian and on the circles of revolution;
through-wall edges are straight. Every Jacobian at the 2x2x2 points is positive (checked).

Node sets of the solid: plane_x (x = 0), plane_y (y = 0), plane_z (z = 0), end_face (the last
zone's s = 1 face, HIH'I'), point_a (the node at point A of the geometry file, which must be a
node), all. Element set bulk holds every element (solver region 0).

Cube. The block [X0, X0 + L] x [0, L] x [0, L] with n elements per side, X0 = 0.5 m and L = 1 m,
so r > 0 everywhere. Node sets: all, corner_o (X0, 0, 0), corner_x (X0 + L, 0, 0), corner_y
(X0, L, 0) for 3-2-1 supports, centre (the node at the cube centre, n even), plane_x0, plane_y0,
plane_z0.

Coordinates in m; nodes labelled 1..N, elements 1..E. NumPy only.
Example: python tools/mesh_n02.py --level 1 --element hex8 --out work/n02_l1.inp
"""
import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np

from vvlib import fem, io

ELEMENTS = {'hex8': 8, 'hex20': 20}
ELSET = 'bulk'
SOLID_SETS = ('plane_x', 'plane_y', 'plane_z', 'end_face', 'point_a', 'all')
CUBE_SETS = ('all', 'corner_o', 'corner_x', 'corner_y', 'centre', 'plane_x0', 'plane_y0', 'plane_z0')
CUBE_X0, CUBE_L = 0.5, 1.0

_R2 = math.sqrt(0.5)
_RT = math.sqrt(1.96 - 0.49)  # outer sphere at z = 0.7
_RM = 0.5 * (_RT + 1.0)  # taper at z = 1.045
GEOMETRY_LE11 = {
    'source': ('LE11 as transcribed by the ESRD StressCheck benchmark guide (2018), p. 32 figure, ESRD y -> z; '
               'boundary conditions and target from the Abaqus LE11 page; not checked against the P18 original'),
    'status': 'vendor_transcription',
    'axis': 'z',
    'point_a_m': [1.0, 0.0, 0.0],
    'wall_divisions': 2,
    'hoop_divisions': 6,
    'zones': [
        {'name': 'sphere', 'divisions': 4,
         'inner': {'type': 'arc', 'centre': [0.0, 0.0], 'radius': 1.0, 'from_deg': 0.0, 'to_deg': 45.0},
         'outer': {'type': 'arc', 'centre': [0.0, 0.0], 'radius': 1.4, 'from_deg': 0.0, 'to_deg': 30.0}},
        {'name': 'taper_lower', 'divisions': 2,
         'inner': {'type': 'line', 'from': [_R2, _R2], 'to': [_R2, 1.045]},
         'outer': {'type': 'line', 'from': [_RT, 0.7], 'to': [_RM, 1.045]}},
        {'name': 'taper_upper', 'divisions': 2,
         'inner': {'type': 'line', 'from': [_R2, 1.045], 'to': [_R2, 1.39]},
         'outer': {'type': 'line', 'from': [_RM, 1.045], 'to': [1.0, 1.39]}},
        {'name': 'cylinder', 'divisions': 2,
         'inner': {'type': 'line', 'from': [_R2, 1.39], 'to': [_R2, 1.79]},
         'outer': {'type': 'line', 'from': [1.0, 1.39], 'to': [1.0, 1.79]}},
    ],
}
STATUSES = ('vendor_transcription', 'p18', 'placeholder')


def load_geometry(path=None):
    """Geometry dict from a JSON file, or a copy of GEOMETRY_LE11 when path is None; checked
    by check_geometry."""
    g = copy.deepcopy(GEOMETRY_LE11) if path is None else json.loads(Path(path).read_text())
    check_geometry(g)
    return g


def curve_point(c, s):
    """(r, z) of curve c at parameter s in [0, 1]: a line from 'from' to 'to', or an arc of
    'radius' about 'centre' from polar angle 'from_deg' to 'to_deg' (degrees from +r towards +z)."""
    if c['type'] == 'line':
        a, b = np.asarray(c['from'], float), np.asarray(c['to'], float)
        return a + s * (b - a)
    if c['type'] == 'arc':
        phi = math.radians(c['from_deg'] + s * (c['to_deg'] - c['from_deg']))
        return np.asarray(c['centre'], float) + c['radius'] * np.array([math.cos(phi), math.sin(phi)])
    raise ValueError(f'unknown curve type {c["type"]!r}')


def check_geometry(g, tol=1e-9):
    """Raise ValueError when the geometry dict is not usable: axis other than z, missing keys,
    division counts below 1, a first zone not starting on z = 0, zones that do not join, or a
    boundary point with r < 0."""
    for k in ('source', 'status', 'axis', 'point_a_m', 'wall_divisions', 'hoop_divisions', 'zones'):
        if k not in g:
            raise ValueError(f'geometry: missing key {k!r}')
    if g['status'] not in STATUSES:
        raise ValueError(f'geometry: status must be one of {", ".join(STATUSES)}')
    if g['axis'] != 'z':
        raise ValueError('geometry: the axis of revolution must be z (the frame of the Abaqus LE11 model)')
    if int(g['wall_divisions']) < 1 or int(g['hoop_divisions']) < 1 or not g['zones']:
        raise ValueError('geometry: division counts must be at least 1 and there must be a zone')
    prev = None
    for z in g['zones']:
        if int(z['divisions']) < 1:
            raise ValueError(f'geometry: zone {z.get("name")} needs at least one division')
        lo = (curve_point(z['inner'], 0.0), curve_point(z['outer'], 0.0))
        hi = (curve_point(z['inner'], 1.0), curve_point(z['outer'], 1.0))
        if prev is None and (abs(lo[0][1]) > tol or abs(lo[1][1]) > tol):
            raise ValueError('geometry: the first zone must start on z = 0')
        if prev is not None and (np.abs(lo[0] - prev[0]).max() > tol or np.abs(lo[1] - prev[1]).max() > tol):
            raise ValueError(f'geometry: zone {z.get("name")} does not start where the previous one ends')
        for s in np.linspace(0.0, 1.0, 9):
            if curve_point(z['inner'], s)[0] < -tol or curve_point(z['outer'], s)[0] < -tol:
                raise ValueError(f'geometry: zone {z.get("name")} reaches r < 0')
        prev = hi


class _Builder:
    """Collects nodes merged by position, connectivity and node-set flags of structured blocks."""

    def __init__(self, element, size):
        if element not in ELEMENTS:
            raise ValueError(f'element must be one of {", ".join(ELEMENTS)}')
        self.p = 1 if element == 'hex8' else 2
        local = fem.CORNERS if element == 'hex8' else fem.HEX20_NODES
        self.offsets = np.rint((local + 1.0) * 0.5 * self.p).astype(int)
        self.quantum = 1e-9 * size
        self.index, self.coords, self.conn = {}, [], []
        self.flags = {}

    def node(self, x):
        key = tuple(int(round(v / self.quantum)) for v in x)
        row = self.index.get(key)
        if row is None:
            row = self.index[key] = len(self.coords)
            self.coords.append(tuple(float(v) for v in x))
        return row

    def block(self, ni, nj, nk, mapping, tags=None):
        """Block of ni x nj x nk elements; mapping(u, v, w) -> (x, y, z) for u, v, w in [0, 1] and
        a right-handed (u, v, w) frame. tags(u, v, w) returns names of node sets the point is in."""
        p = self.p
        rows = {}
        for k in range(p * nk + 1):
            for j in range(p * nj + 1):
                for i in range(p * ni + 1):
                    if p == 2 and (i % 2) + (j % 2) + (k % 2) > 1:
                        continue
                    u, v, w = i / (p * ni), j / (p * nj), k / (p * nk)
                    r = rows[i, j, k] = self.node(mapping(u, v, w))
                    for name in (tags(u, v, w) if tags else ()):
                        self.flags.setdefault(name, set()).add(r)
        for ek in range(nk):
            for ej in range(nj):
                for ei in range(ni):
                    self.conn.append([rows[p * ei + o[0], p * ej + o[1], p * ek + o[2]] for o in self.offsets])

    def mesh(self, sets):
        X = np.array(self.coords, dtype=np.float64)
        C = np.array(self.conn, dtype=np.int64)
        fem.check_jacobians(X, C)
        return io.Mesh(node_ids=np.arange(1, len(X) + 1), coords=X, elem_ids=np.arange(1, len(C) + 1), conn=C,
                       nsets=sets, elsets={ELSET: np.arange(len(C), dtype=np.int64)})


def _nearest(X, point, tol, what):
    d = np.linalg.norm(X - np.asarray(point, float), axis=1)
    k = int(np.argmin(d))
    if d[k] > tol:
        raise ValueError(f'{what} {list(point)} is not a mesh node (nearest node {d[k]:.3g} m away)')
    return np.array([k], dtype=np.int64)


def build_solid(level=1, element='hex8', geometry=None):
    """Quarter solid of revolution as io.Mesh for the geometry dict (default: GEOMETRY_LE11)."""
    g = load_geometry() if geometry is None else geometry
    check_geometry(g)
    s = int(level)
    if s < 1:
        raise ValueError('level must be a positive integer')
    zones = g['zones']
    size = max(max(abs(v) for c in ('inner', 'outer') for v in curve_point(z[c], q))
               for z in zones for q in (0.0, 0.5, 1.0))
    b = _Builder(element, size)
    nw, nh = s * int(g['wall_divisions']), s * int(g['hoop_divisions'])
    half = 0.5 * math.pi
    last = len(zones) - 1
    for zi, z in enumerate(zones):
        def mapping(t, v, w, z=z):
            r, zz = (1.0 - t) * curve_point(z['inner'], w) + t * curve_point(z['outer'], w)
            th = half * v
            # cos(pi/2) is not exactly 0; put the x = 0 plane on x = 0.
            return (0.0 if v == 1.0 else r * math.cos(th)), (0.0 if v == 0.0 else r * math.sin(th)), zz

        def tags(t, v, w, zi=zi):
            out = ['all']
            if v == 0.0:
                out.append('plane_y')
            if v == 1.0:
                out.append('plane_x')
            if zi == 0 and w == 0.0:
                out.append('plane_z')
            if zi == last and w == 1.0:
                out.append('end_face')
            return out

        b.block(nw, nh, s * int(z['divisions']), mapping, tags)
    sets = {k: np.array(sorted(b.flags.get(k, ())), dtype=np.int64) for k in SOLID_SETS if k != 'point_a'}
    X = np.array(b.coords)
    sets['point_a'] = _nearest(X, g['point_a_m'], 1e-9 * size, 'point A')
    return b.mesh({k: sets[k] for k in SOLID_SETS})


def build_cube(n=2, element='hex8', x0=CUBE_X0, L=CUBE_L):
    """Cube [x0, x0 + L] x [0, L] x [0, L] with n elements per side as io.Mesh."""
    if int(n) < 1:
        raise ValueError('n must be a positive integer')
    n = int(n)
    b = _Builder(element, x0 + L)

    def mapping(u, v, w):
        return x0 + L * u, L * v, L * w

    def tags(u, v, w):
        out = ['all']
        if u == 0.0:
            out.append('plane_x0')
        if v == 0.0:
            out.append('plane_y0')
        if w == 0.0:
            out.append('plane_z0')
        if (u, v, w) == (0.0, 0.0, 0.0):
            out.append('corner_o')
        if (u, v, w) == (1.0, 0.0, 0.0):
            out.append('corner_x')
        if (u, v, w) == (0.0, 1.0, 0.0):
            out.append('corner_y')
        if (u, v, w) == (0.5, 0.5, 0.5):
            out.append('centre')
        return out

    b.block(n, n, n, mapping, tags)
    sets = {k: np.array(sorted(b.flags.get(k, ())), dtype=np.int64) for k in CUBE_SETS}
    if not len(sets['centre']):
        raise ValueError('the cube needs an even number of elements per side for its centre node')
    return b.mesh(sets)


def summary(mesh):
    """Counts, smallest Jacobian determinant at the 2x2x2 points, volume (m^3) and set sizes."""
    _, det, _ = fem.geometry(mesh.coords[mesh.conn], fem.gauss_points()[0])
    return dict(nodes=int(len(mesh.coords)), elements=int(len(mesh.conn)), nodes_per_element=mesh.nodes_per_element,
                min_jacobian=float(np.min(det)), volume_m3=float(fem.volume(mesh.coords, mesh.conn)),
                nsets={k: int(len(v)) for k, v in mesh.nsets.items()})


def section_volume(geometry, n=2000):
    """Volume (m^3) of the quarter solid of revolution, by Pappus with the trapezoidal rule on
    the closed boundary of the meridian section (n points per curve)."""
    g = geometry
    pts = []
    for z in g['zones']:
        pts += [curve_point(z['inner'], s) for s in np.linspace(0, 1, n, endpoint=False)]
    pts.append(curve_point(g['zones'][-1]['inner'], 1.0))
    for z in reversed(g['zones']):
        pts += [curve_point(z['outer'], s) for s in np.linspace(1, 0, n, endpoint=False)]
    pts.append(curve_point(g['zones'][0]['outer'], 0.0))
    P = np.array(pts)
    r, z = P[:, 0], P[:, 1]
    r1, z1 = np.roll(r, -1), np.roll(z, -1)
    # Integral of r dA over the section by Green's theorem: oint -r^2/2 dz.
    first = -0.5 * np.sum((r * r + r * r1 + r1 * r1) / 3.0 * (z1 - z))
    return abs(first) * 0.5 * math.pi


def _lines(labels, width):
    return [', '.join(str(int(v)) for v in labels[i:i + width]) for i in range(0, len(labels), width)]


def write_inp(path, mesh, heading='N02'):
    """Write the mesh with 1-based labels: *Node, one *Element block (C3D8 or C3D20) in element set
    bulk, then every node set. A C3D20 record takes two lines."""
    etype = {8: 'C3D8', 20: 'C3D20'}[mesh.nodes_per_element]
    lines = ['*Heading', heading, '*Node']
    lines += [f'{int(u)}, ' + ', '.join(repr(float(v)) for v in x) for u, x in zip(mesh.node_ids, mesh.coords)]
    lines.append(f'*Element, type={etype}, elset={ELSET}')
    for e, c in zip(mesh.elem_ids, mesh.conn):
        lines.append(',\n'.join(_lines([e, *mesh.node_ids[c]], 16)))
    for name, rows in mesh.nsets.items():
        lines.append(f'*Nset, nset={name}')
        lines += _lines(mesh.node_ids[rows], 16)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines) + '\n')
    return path


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('--body', choices=['solid', 'cube'], default='solid')
    P.add_argument('--level', type=int, default=1, help='refinement level (solid; 1, 2, 4, 8 in the study)')
    P.add_argument('--n', type=int, default=2, help='elements per side (cube, even)')
    P.add_argument('--element', choices=list(ELEMENTS), default='hex8')
    P.add_argument('--geometry', type=Path, default=None, help='geometry JSON (default: GEOMETRY_LE11)')
    P.add_argument('--out', type=Path, required=True)
    a = P.parse_args(argv)
    if a.body == 'solid':
        g = load_geometry(a.geometry)
        mesh = build_solid(a.level, a.element, g)
        write_inp(a.out, mesh, f'N02 solid of revolution level {a.level} {a.element}')
        s = summary(mesh)
        exact = section_volume(g)
        extra = f', volume {s["volume_m3"]:.6g} m^3 (section {exact:.6g}), geometry status {g["status"]}'
    else:
        mesh = build_cube(a.n, a.element)
        write_inp(a.out, mesh, f'N02 patch cube n {a.n} {a.element}')
        s = summary(mesh)
        extra = ''
    print(f"{a.out}: {s['nodes']} nodes, {s['elements']} {a.element}, smallest Jacobian {s['min_jacobian']:.3g}, "
          f"node sets {s['nsets']}{extra}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
