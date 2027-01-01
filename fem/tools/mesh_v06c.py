"""Mesh of the V06c mixed-mode bending specimen: the arms, interface and pre-cracked notch faces
of tools/mesh_v06b.py plus an elastic loading lever, written as an Abaqus-style .inp file.

The lever reproduces the mixed-mode bending fixture. It lies above the specimen, from x = -s to
the load point x = L + c (L the half span, c the lever arm beyond the saddle), and touches the
specimen in two places only:
- the hinge: a post at -s <= x <= 0 whose lower edge shares the node line of the upper arm on
  x = 0 at mid-thickness (node set upper_end_mid). One shared node line transmits force but no
  moment, so it acts as a pin about the width direction;
- the saddle: a post over L - dx <= x <= L + dx whose lower face is joined to the upper face of
  the upper arm by failed cohesive faces (they join the PRECRACK_QUAD4 set after the notch faces).
  They push the arm down in compression, carry no tension and no shear, so the saddle can slide
  and lift off like the roller of the real fixture.
The lever is statically determinate on these two supports, so the arm receives the hinge force
c / L P upwards and the saddle force (c + L) / L P downwards, whatever the lever stiffness; P is
the load at the lever end. Lever and posts are element set region_2 (solver region 2). With a
cohesive interface the solver accepts one bulk material card, so the lever has the arm material
and is made stiff by its height: 8 h against the 2 h of the bonded specimen, 64 times the
bending stiffness.

Lever geometry: lower face at z = h + g, height H, nzl elements through it (even, the load line
sits at mid-height), element length about s_l along x, the y grid of the arms. Defaults: g = h,
H = 8 h, s = h, s_l = max(2.5 mm, dx).

Node sets: hinge_upper (= upper_end_mid, shared with the lever post) and hinge_lower (=
lower_end_mid), the mid-thickness lines of the two arms on x = 0; support_right, the lower face
of the lower arm at x = 2 L; lever_load, the lever nodes on x = L + c at mid-height;
saddle_center, the upper face of the upper arm at x = L; saddle_arm, the same face at x = L - dx,
L and L + dx; side_sym, all nodes on y = 0 (lever included).

Needs numpy only.

Example: python tools/mesh_v06c.py /tmp/mmb.inp --dx 5e-4 --c 0.0524
"""
import argparse
from pathlib import Path

import numpy as np

import mesh_v06b
from mesh_v06b import CRACK, QUAD, SPAN, THICKNESS, WIDTH

LEVER_REGION = 2


def lever_c_beam(m, L):
    """Lever arm c (m) beyond the saddle that gives the mode fraction m = G_II / (G_I + G_II) in
    beam theory (Reeder and Crews): G_I / G_II = 4/3 ((3c - L) / (c + L))^2, so with
    q = sqrt(3 (1 - m) / (4 m)), c = L (1 + q) / (3 - q). m = 1 gives c = L / 3 (pure mode II)."""
    if not 0 < m <= 1:
        raise ValueError('the mode fraction must lie in (0, 1]')
    q = np.sqrt(3 * (1 - m) / (4 * m))
    if q >= 3:
        raise ValueError(f'mode fraction {m} needs a lever arm beyond any finite length')
    return float(L * (1 + q) / (3 - q))


def build(dx, c, nz=2, ny=2, S=SPAN, h=THICKNESS, b=WIDTH, a0=CRACK, gap=None, height=None, nzl=2,
          post=None, lever_dx=None):
    """Arms and interface of mesh_v06b.build() plus the lever (see the module docstring). c is the
    lever arm beyond the saddle (m); gap, height, post and lever_dx default to h, 8 h, h and
    max(2.5 mm, dx)."""
    m = mesh_v06b.build(dx, nz, ny, S, h, b, a0)
    L, nx = S / 2, m['nx']
    gap = h if gap is None else gap
    height = 8 * h if height is None else height
    post = h if post is None else post
    lever_dx = max(2.5e-3, dx) if lever_dx is None else lever_dx
    if nzl < 2 or nzl % 2:
        raise ValueError('nzl must be even (the lever load line sits at mid-height)')
    if not c > dx:
        raise ValueError('the lever arm c must be longer than one element')
    node = m['node_index']
    coords = [m['coords']]
    n_next = [len(m['coords'])]

    def new(points):
        idx = np.arange(n_next[0], n_next[0] + len(points))
        coords.append(np.asarray(points, dtype=float))
        n_next[0] += len(points)
        return idx

    n1 = max(1, int(round((L - dx) / lever_dx)))
    n2 = max(1, int(round((c - dx) / lever_dx)))
    xl = np.concatenate([[-post], np.linspace(0.0, L - dx, n1 + 1), [L, L + dx],
                         np.linspace(L + dx, L + c, n2 + 1)[1:]])
    iS = n1 + 2  # lever x index of the saddle centre (x = L)
    y = np.linspace(0.0, b / 2, ny + 1)
    z_low = h + gap
    zl = z_low + height * np.arange(nzl + 1) / nzl
    nxl = len(xl) - 1
    lever = new([[xl[i], y[j], zl[k]] for k in range(nzl + 1) for j in range(ny + 1) for i in range(nxl + 1)])

    def lnode(i, j, k):
        return lever[i + (nxl + 1) * (j + (ny + 1) * k)]

    region = [m['region']]
    hexes = [m['hex8']]

    def column(i0, i1, z, bottom):
        """Post of HEX8 elements between lever x indices i0 < i1 and heights z (bottom to the
        lever's lower face); `bottom(i, j)` gives the node of the lowest level, or None for a new one."""
        levels = []
        for k, zk in enumerate(z):
            if k == len(z) - 1:
                levels.append({(i, j): lnode(i, j, 0) for i in range(i0, i1 + 1) for j in range(ny + 1)})
                continue
            lev = {}
            for i in range(i0, i1 + 1):
                for j in range(ny + 1):
                    shared = bottom(i, j) if k == 0 else None
                    lev[(i, j)] = shared if shared is not None else int(new([[xl[i], y[j], zk]])[0])
            levels.append(lev)
        out = []
        for k in range(len(z) - 1):
            for j in range(ny):
                for i in range(i0, i1):
                    out.append([levels[k + r][(i + p, j + q)] for r in (0, 1) for p, q in QUAD])
        return out, levels[0]

    mid = nz // 2
    n_hinge = max(1, int(round((z_low - h / 2) / (h / 2))))
    hinge_hex, _ = column(0, 1, np.linspace(h / 2, z_low, n_hinge + 1),
                          lambda i, j: node(1, 0, j, mid) if i == 1 else None)
    n_saddle = max(2, int(round(gap / max(4 * dx, h / 4))))
    saddle_hex, saddle_low = column(iS - 1, iS + 1, np.linspace(h, z_low, n_saddle + 1), lambda i, j: None)
    lever_hex = [[lnode(i + p, j + q, k + r) for r in (0, 1) for p, q in QUAD]
                 for k in range(nzl) for j in range(ny) for i in range(nxl)]
    extra = lever_hex + hinge_hex + saddle_hex
    hexes.append(np.array(extra))
    region.append(np.full(len(extra), LEVER_REGION))

    # Saddle contact faces: lower side on the arm, upper side on the post.
    ic = nx // 2
    sad_bottom = [[node(1, ic - 1 + d + p, j + q, nz) for p, q in QUAD] for j in range(ny) for d in (0, 1)]
    sad_top = [[saddle_low[(iS - 1 + d + p, j + q)] for p, q in QUAD] for j in range(ny) for d in (0, 1)]

    m['coords'] = np.concatenate(coords)
    m['hex8'] = np.concatenate(hexes)
    m['region'] = np.concatenate(region)
    m['pre_bottom'] = np.concatenate([m['pre_bottom'], np.array(sad_bottom)])
    m['pre_top'] = np.concatenate([m['pre_top'], np.array(sad_top)])
    ns = m['nsets']
    ns['hinge_upper'] = ns.pop('upper_end_mid')
    ns['hinge_lower'] = ns.pop('lower_end_mid')
    del ns['support_left'], ns['load_line']
    ns['saddle_center'] = np.array([node(1, ic, j, nz) for j in range(ny + 1)])
    ns['saddle_arm'] = np.array([node(1, ic + d, j, nz) for d in (-1, 0, 1) for j in range(ny + 1)])
    ns['lever_load'] = np.array([lnode(nxl, j, nzl // 2) for j in range(ny + 1)])
    ns['side_sym'] = np.flatnonzero(np.isclose(m['coords'][:, 1], 0.0))
    m.update(c=float(c), lever_gap=gap, lever_height=height, lever_post=post, lever_dx=lever_dx, nzl=nzl,
             n_saddle_faces=len(sad_bottom), x_load=float(L + c))
    return m


def sizes(dx, c, nz=2, ny=2, **kw):
    """Node, HEX8 (arms and lever), intact and failed cohesive element counts."""
    m = build(dx, c, nz, ny, **kw)
    return dict(nodes=len(m['coords']), hex8=len(m['hex8']), lever_hex8=int((m['region'] == LEVER_REGION).sum()),
                cohesive=len(m['coh_bottom']), precrack=m['n_crack_faces'], saddle=m['n_saddle_faces'],
                nx=m['nx'], ny=ny, nz=nz)


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('out', type=Path)
    P.add_argument('--dx', type=float, default=5e-4, help='element size along x in m')
    P.add_argument('--c', type=float, default=None, help='lever arm beyond the saddle in m (default: beam '
                                                          'theory at mode fraction 0.5)')
    P.add_argument('--nz', type=int, default=2, help='elements through each arm thickness (even)')
    P.add_argument('--ny', type=int, default=2, help='elements across the half width')
    a = P.parse_args(argv)
    c = lever_c_beam(0.5, SPAN / 2) if a.c is None else a.c
    m = build(a.dx, c, a.nz, a.ny)
    mesh_v06b.write_inp(a.out, m, title='V06c mixed-mode bending, half width, arms, interface, notch faces and lever')
    print(f"{a.out}: {len(m['coords'])} nodes, {len(m['hex8'])} HEX8 ({int((m['region'] == 2).sum())} in the "
          f"lever), {len(m['coh_bottom'])} intact and {len(m['pre_bottom'])} failed cohesive elements, c = {c:.6g} m")


if __name__ == '__main__':
    main()
