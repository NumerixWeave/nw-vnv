"""Energy that the rate-independent bilinear Benzeggagh-Kenane cohesive law dissipates along the
opening paths of a run, integrated independently of the solver.

The law takes the mode mixity B of the current opening (Turon et al. 2006), so for a point whose
mix changes while it opens the dissipated energy depends on the path; it can lie above or below
the toughness of any one mix. A run is therefore compared with this integral, which separates the
error of the solver (and its viscosity) from the path dependence of the law.

Separations come from the written displacements at the coincident node pairs of the interface.
The nodal (Newton-Cotes) rule puts the cohesive points on these pairs. Units: m, Pa, J/m^2.
"""
import numpy as np

SUBSTEPS = 40  # linear sub-steps between two written steps


def law_of(card):
    """(sigma_n, sigma_s, G_Ic, G_IIc, bk_eta, K_n, K_s) of a deck's Cohesive card; bk law only."""
    if card.get('law', 'bk') != 'bk':
        raise ValueError(f'cohesive law {card.get("law")!r}; the path integral covers bk only')
    return tuple(float(card[k]) for k in ('sigma_n', 'sigma_s', 'G_Ic', 'G_IIc', 'bk_eta', 'K_n', 'K_s'))


def trial_damage(dn, ds, law):
    """Damage of the law at normal opening dn and slip ds, for a point with no earlier damage."""
    sn, ss, g1, g2, eta, kn, ks = law
    p = np.maximum(dn, 0.0)
    m2 = p**2 + ds**2
    m = np.sqrt(m2)
    B = np.divide(ds**2, m2, out=np.zeros_like(m2), where=m2 > 0)
    onset = 1.0 / np.sqrt((1 - B) * (kn / sn)**2 + B * (ks / ss)**2)
    final = 2 * (g1 + (g2 - g1) * B**eta) / (((1 - B) * kn + B * ks) * onset)
    if np.any(final <= onset):
        raise ValueError('the law has no softening branch at a mixity of the path')
    d = np.divide(final * (m - onset), m * (final - onset), out=np.zeros_like(m), where=m > onset)
    return np.minimum(d, 1.0)


def dissipation(dn, ds, law, substeps=SUBSTEPS):
    """(normal, shear) dissipated energy per area and final damage of each path. dn, ds: arrays
    (steps, points) of normal opening and slip, starting from the closed state before step 0."""
    dn, ds = np.asarray(dn, dtype=float), np.asarray(ds, dtype=float)
    kn, ks = law[5], law[6]
    a_n, a_s = np.zeros(dn.shape[1:]), np.zeros(dn.shape[1:])
    d, w_n, w_s = np.zeros_like(a_n), np.zeros_like(a_n), np.zeros_like(a_n)
    for b_n, b_s in zip(dn, ds):
        for j in range(substeps):
            f, mid = (j + 1) / substeps, (j + 0.5) / substeps
            new = np.maximum(d, trial_damage(a_n + f * (b_n - a_n), a_s + f * (b_s - a_s), law))
            w_n += 0.5 * kn * np.maximum(a_n + mid * (b_n - a_n), 0.0)**2 * (new - d)
            w_s += 0.5 * ks * (a_s + mid * (b_s - a_s))**2 * (new - d)
            d = new
        a_n, a_s = b_n, b_s
    return w_n, w_s, d


def _side(mesh, nodes):
    """Mean z of the bricks around each node (the interface lies in the plane z = const)."""
    centre = mesh.coords[mesh.conn].mean(1)[:, 2]
    total = np.bincount(mesh.conn.ravel(), np.repeat(centre, mesh.conn.shape[1]), len(mesh.coords))
    count = np.bincount(mesh.conn.ravel(), minlength=len(mesh.coords))
    return total[nodes] / count[nodes]


def node_pairs(mesh, x, y):
    """(lower, upper) node numbers of the coincident pair at each interface position (x, y)."""
    size = np.ptp(mesh.coords, axis=0).max()
    keys = {}
    used = np.unique(mesh.conn)
    for n, p in zip(used, np.round(mesh.coords[used] / size, 8)):
        keys.setdefault(tuple(p + 0.0), []).append(n)
    pairs = {k[:2]: v for k, v in keys.items() if len(v) == 2}
    want = [tuple(p + 0.0) for p in np.round(np.column_stack([x, y]) / size, 8)]
    missing = sum(k not in pairs for k in want)
    if missing:
        raise ValueError(f'{missing} interface points have no coincident node pair in the mesh')
    out = np.array([pairs[k] for k in want])
    z = _side(mesh, out.ravel()).reshape(-1, 2)
    return np.where(z[:, :1] < z[:, 1:], out, out[:, ::-1])


def run_dissipation(mesh, displacements, points, law, damage_full, substeps=SUBSTEPS):
    """Path-integrated energy of a run's fully separated interface points.

    points: x, y, area, damage of the interface points at the last step (cohesive_final.npz).
    Returns dict(energy (J), area (m^2), short: how many of these points the rate-independent law
    leaves below full damage). Energies are those of the modelled width."""
    full = np.asarray(points['damage']) >= damage_full
    if not full.any():
        raise ValueError('no fully separated interface point')
    area = np.asarray(points['area'])[full]
    pairs = node_pairs(mesh, np.asarray(points['x'])[full], np.asarray(points['y'])[full])
    unique, back = np.unique(pairs, axis=0, return_inverse=True)
    gap = np.stack([u[unique[:, 1]] - u[unique[:, 0]] for u in displacements])
    w_n, w_s, d = dissipation(gap[..., 2], np.hypot(gap[..., 0], gap[..., 1]), law, substeps)
    back = back.ravel()
    return dict(energy=float(np.sum(area * (w_n + w_s)[back])), area=float(area.sum()),
                short=int(np.sum(d[back] < damage_full)))
