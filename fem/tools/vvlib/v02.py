"""V02: finite torsion of a solid cylinder at fixed length, and the finite-difference tangent check.

The cylinder (radius R, length L, axis z) is clamped at z = 0. Every node of the end z = L is
given the displacement of a rigid rotation about the axis, u = (Rot(theta) - I) X, with u_z = 0,
so the length stays fixed. theta follows the case path 0 -> 1 -> 0 -> -1 rad, one unit of load
time per leg, linear in time within a leg. The side is free.

Reference (case): with twist per length k = theta / L the torque tends to T = pi mu R^4 k / 2 and
the tensile-positive axial force to N = -pi mu R^4 k^2 / 4. For an incompressible neo-Hookean
solid both hold at any k (the deformation r = R', phi = Phi + k Z, z = Z is isochoric and in
equilibrium with a pressure field); the compressible solid of the run (bulk modulus kappa) and
the discretisation depart from them. The case asks to judge them only after the departure due to
compressibility and to locking is bounded, so the extractor reports the errors with the case
limits and the radial change at mid-length; tools/compare_v02.py sets runs side by side for the
kappa and mesh trends.

Resultants on an end: torque about the axis from the nodal reactions (internal force at the held
nodes) and the current lever arms, T = sum (x f_y - y f_x) with x = X + u; axial force
N = sum f_z. On the rotated end these are the moments and forces the grip applies; on the fixed
end they are their opposites up to the residual of the free nodes.

Finite-difference check: at a converged state u0 and a direction v that is zero on the held
degrees of freedom, the tangent action K v is compared with the centred difference
(r(u0 + h v) - r(u0 - h v)) / (2 h) over the free degrees of freedom, h = eps * scale for every
eps of the case sweep, scale the largest displacement component of u0. Every probe starts from u0.
The relative error is ||K v - D||_2 / ||K v||_2; the case limit applies to its smallest value
over the sweep.

Plastic branch (inputs/V02_plastic.yaml, the J2 power-law card of NumerixWeave demo 10): the same
end rotation and theta path, so the first leg twists the bar well into the plastic range, the
second unloads it to theta = 0 (residual torque) and the third yields it in reverse. The case
gives no reference for this branch. The extractor compares the torque with the small-strain
elastic-plastic solution of the same path (small_strain_torque_path: pure shear with
gamma = k r at every radius, the J2 radial return of the card's hardening, integrated over the
section), with no limit: it bounds the material part of the response, and the finite-strain part
grows with the twist. The case limit on the finite-difference check applies to the consistent
tangent (physics.mechanics.tl_tangent = consistent); the symmetric and exact tangents are
reported against it without a limit. A centred difference whose two probes put a Gauss point on
different sides of the yield surface (branch_flips > 0) straddles a yield transition and is left
out of the best error, as the case asks.

Reads a run folder written by tools/run_v02.py: resolved.yaml, run_info.json, probes.csv and
fd_check.csv. A run whose probes do not reach the deck's total time is refused (ValueError)
unless allow_partial is set.
"""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from . import io
from .common import blocked, load_case, metric, result, scalar_pct

SRC = 'cases/V02.yaml reference'
LEG_TIME = 1.0  # load time of one leg of the theta path
PROBE_COLUMNS = ('step', 'time_s', 'leg', 'theta_rad', 'twist_per_m', 'torque_Nm', 'axial_N', 'torque_fixed_Nm',
                 'axial_fixed_N', 'torque_ref_Nm', 'axial_ref_N', 'bc_error_m', 'residual_free_N',
                 'reaction_norm_N', 'radial_mid_rel', 'converged', 'iterations', 'newton_residual', 'substeps',
                 'cuts', 'peeq_max')
P0_DEFAULT = 1e-4  # plastic-strain shift of the PowerLawSimp card when the deck gives none
FD_COLUMNS = ('probe', 'step', 'time_s', 'theta_rad', 'eps_relative', 'step_m', 'rel_error', 'kv_norm',
              'fd_norm', 'scale_m', 'seed', 'branch_flips', 'state_restored')
BRANCHES = {'neo_hookean': 'V02', 'plastic': 'V02_plastic'}  # branch -> deck name under inputs/
TANGENTS = ('symmetric', 'exact', 'consistent')
_BOOL = {'True': 1.0, 'False': 0.0, 'true': 1.0, 'false': 0.0}


def theta_path(t, values=(0.0, 1.0, 0.0, -1.0), leg_time=LEG_TIME):
    """Angle (rad) at load time t: linear between values[i] at t = i leg_time and values[i + 1] at
    t = (i + 1) leg_time; held at the last value after the end."""
    v = np.asarray(values, dtype=float)
    knots = leg_time * np.arange(len(v))
    return float(np.interp(float(t), knots, v))


def leg_of(t, n_legs, leg_time=LEG_TIME):
    """1-based leg of load time t; the end of a leg belongs to that leg; 0 for t <= 0."""
    if t <= 0.0:
        return 0
    return int(min(n_legs, math.ceil(t / leg_time - 1e-9)))


def rotation_displacement(X, theta):
    """(N, 3) displacement of a rigid rotation by theta (rad) about the z axis of the points X
    (N, 3) in m: u = (Rot(theta) - I) X, u_z = 0."""
    X = np.asarray(X, dtype=float)
    s = math.sin(theta)
    u = np.zeros_like(X)
    # cos(theta) - 1 is formed as -2 sin^2(theta / 2) to keep its relative accuracy for small theta.
    cm1 = -2.0 * math.sin(0.5 * theta) ** 2
    u[:, 0] = cm1 * X[:, 0] - s * X[:, 1]
    u[:, 1] = s * X[:, 0] + cm1 * X[:, 1]
    return u


def end_resultants(x, f):
    """(torque about the z axis in N m, axial force in N) of nodal forces f (N, 3) in N acting at
    current positions x (N, 3) in m."""
    x, f = np.asarray(x, dtype=float), np.asarray(f, dtype=float)
    return float(np.sum(x[:, 0] * f[:, 1] - x[:, 1] * f[:, 0])), float(np.sum(f[:, 2]))


def reference_torque(mu, R, k):
    """Torque limit pi mu R^4 k / 2 (N m) for shear modulus mu (Pa), radius R (m), twist k (1/m)."""
    return math.pi * mu * R ** 4 * k / 2.0


def reference_axial(mu, R, k):
    """Tensile-positive axial force limit -pi mu R^4 k^2 / 4 (N)."""
    return -math.pi * mu * R ** 4 * k * k / 4.0


def fd_direction(free, seed=0):
    """Random direction (shape of `free`) with standard normal entries on the free degrees of
    freedom and zero on the held ones, scaled to a largest entry of 1."""
    rng = np.random.default_rng(seed)
    free = np.asarray(free, dtype=bool)
    v = np.where(free, rng.standard_normal(free.shape), 0.0)
    m = np.abs(v).max()
    return v / m if m > 0 else v


def fd_sweep(residual, u0, v, kv, eps_list, free, scale, branch=None):
    """Centred-difference rows for each relative step in eps_list.

    residual(u) returns the residual at u (same shape as u0), always evaluated from the given u, so
    every probe starts from u0. kv is the tangent action at u0. free selects the compared degrees
    of freedom. The step is h = eps * scale (m). branch(), when given, returns a boolean array
    (one entry per Gauss point: plastic in the last residual evaluation); branch_flips counts the
    entries that differ between the two probes. Each row: eps_relative, step_m, rel_error =
    ||K v - D||_2 / ||K v||_2 over the free entries, kv_norm, fd_norm (NaN error when K v is zero),
    branch_flips (0 without branch)."""
    free = np.asarray(free, dtype=bool)
    u0, v, kv = (np.asarray(a, dtype=float) for a in (u0, v, kv))
    nkv = float(np.linalg.norm(kv[free]))
    rows = []
    for eps in eps_list:
        h = float(eps) * float(scale)
        r_plus = np.asarray(residual(u0 + h * v))
        b_plus = None if branch is None else np.asarray(branch(), dtype=bool)
        r_minus = np.asarray(residual(u0 - h * v))
        flips = 0 if branch is None else int(np.count_nonzero(b_plus != np.asarray(branch(), dtype=bool)))
        d = (r_plus - r_minus) / (2.0 * h)
        err = float(np.linalg.norm((d - kv)[free])) / nkv if nkv > 0 else float('nan')
        rows.append(dict(eps_relative=float(eps), step_m=h, rel_error=err, kv_norm=nkv,
                         fd_norm=float(np.linalg.norm(d[free])), branch_flips=flips))
    return rows


def shear_modulus(E, nu):
    """G = E / (2 (1 + nu)) in Pa."""
    return float(E) / (2.0 * (1.0 + float(nu)))


def flow_stress(peeq, sigma0, K, n, p0=P0_DEFAULT):
    """Flow stress sigma0 + K [(peeq + p0)^n - p0^n] (Pa) of the PowerLawSimp card, peeq >= 0. The
    shift p0 bounds the hardening slope at first yield; for n < 1 it also lowers the whole curve by
    about K p0^n, so a reference without it is not the card's."""
    return sigma0 + K * (np.power(np.maximum(peeq, 0.0) + p0, n) - p0 ** n)


def _shear_return(tau_trial, peeq_n, G, sigma0, K, n, p0=P0_DEFAULT, iters=100):
    """J2 radial return in pure shear, vectorised: (tau, peeq) after an elastic trial shear stress
    tau_trial (Pa) from the plastic strain peeq_n. Solves sqrt(3)|tau_tr| - 3 G dp = flow(peeq_n + dp)
    for dp >= 0 by Newton inside a shrinking bracket, with a bisection step whenever Newton would
    leave it (with n < 1 the slope is steep near peeq = 0)."""
    s_tr = math.sqrt(3.0) * np.abs(tau_trial)
    plastic = s_tr > flow_stress(peeq_n, sigma0, K, n, p0)
    lo = np.zeros_like(s_tr)
    hi = np.where(plastic, s_tr / (3.0 * G), 0.0)
    dp = 0.5 * hi
    with np.errstate(divide='ignore', invalid='ignore'):
        for _ in range(iters):
            p = peeq_n + dp
            g = s_tr - 3.0 * G * dp - flow_stress(p, sigma0, K, n, p0)
            if np.all(~plastic | (np.abs(g) <= 1e-13 * s_tr)):
                break
            lo = np.where(plastic & (g > 0), dp, lo)
            hi = np.where(plastic & (g <= 0), dp, hi)
            slope = 3.0 * G + n * K * np.power(p + p0, n - 1.0)
            new = dp + g / slope
            new = np.where(np.isfinite(new) & (new > lo) & (new < hi), new, 0.5 * (lo + hi))
            dp = np.where(plastic, new, 0.0)
    tau = np.sign(tau_trial) * (s_tr - 3.0 * G * dp) / math.sqrt(3.0)
    return np.where(plastic, tau, tau_trial), peeq_n + dp


def small_strain_torque_path(times, path, R, L, E, nu, sigma0, K, n, p0=P0_DEFAULT, n_radius=48,
                             substeps=200, leg_time=LEG_TIME):
    """Small-strain elastic-plastic torque (N m) at each load time of `times` (ascending) for the
    theta path `path` (rad).

    Every radius r carries the shear strain gamma = k r, k = theta / L; the J2 card in pure shear
    gives tau(gamma history) by the radial return with isotropic power-law hardening, and
    T = 2 pi int_0^R tau r^2 dr (Gauss-Legendre over n_radius points). The history is integrated
    from t = 0 in sub-steps of at most leg_time / substeps that end at the path knots, so
    every sub-step is monotone in gamma and the backward-Euler return is the exact solution of the
    shear model. The model has no axial force and no finite-strain effect."""
    G = shear_modulus(E, nu)
    xg, wg = np.polynomial.legendre.leggauss(int(n_radius))
    r = 0.5 * R * (xg + 1.0)
    w = 0.5 * R * wg * 2.0 * math.pi * r * r
    tau = np.zeros_like(r)
    gp = np.zeros_like(r)  # plastic shear strain
    pe = np.zeros_like(r)  # equivalent plastic strain
    t_now = 0.0
    out = []
    knots = leg_time * np.arange(len(path))
    for t_end in times:
        t_end = float(t_end)
        if t_end < t_now - 1e-12:
            raise ValueError('times must be ascending')
        marks = [t_now] + [k for k in knots if t_now < k < t_end] + [t_end]
        for a, b in zip(marks[:-1], marks[1:]):
            m = max(1, int(math.ceil((b - a) / leg_time * substeps - 1e-9)))
            for j in range(1, m + 1):
                t = a + (b - a) * j / m
                gamma = theta_path(t, path, leg_time) / L * r
                tau_tr = G * (gamma - gp)
                tau, pe_new = _shear_return(tau_tr, pe, G, sigma0, K, n, p0)
                gp = gamma - tau / G
                pe = pe_new
        t_now = t_end
        out.append(float(np.sum(w * tau)))
    return out


def _read_csv(path):
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    return {k: np.array([_BOOL.get(r[k], None) if r[k] in _BOOL else float(r[k]) if r[k] != '' else np.nan
                         for r in rows], dtype=float) for k in rows[0]}


def read_probes(path):
    """probes.csv as a dict of float arrays (converged as 1.0 / 0.0)."""
    return _read_csv(path)


def read_fd(path):
    """fd_check.csv as a dict of float arrays, {} when the file is absent or empty."""
    return _read_csv(path) if Path(path).exists() else {}


def load(run_dir, case_spec, allow_partial=False):
    """Probes, finite-difference rows, run_info, resolved deck and case of a run folder."""
    run_dir = Path(run_dir)
    spec = load_case(case_spec)
    deck = io.read_yaml(run_dir / 'resolved.yaml')
    info = json.loads((run_dir / 'run_info.json').read_text())
    pr = read_probes(run_dir / 'probes.csv')
    if not pr or not np.any(pr['step'] >= 0):
        raise ValueError('probes.csv holds no load step')
    total = float(deck['solver']['time']['total'])
    t_last = float(pr['time_s'][-1])
    if t_last < total * (1 - 1e-9) and not allow_partial:
        raise ValueError(f'run ends at t = {t_last:g} before the total time {total:g}; partial run')
    return dict(spec=spec, deck=deck, info=info, probes=pr, fd=read_fd(run_dir / 'fd_check.csv'))


def branch_of(deck):
    """'neo_hookean' or 'plastic' for the single material card of a V02 deck."""
    cards = deck['materials']
    if len(cards) != 1:
        raise ValueError('a V02 deck holds exactly one material card')
    if cards[0].get('HyperElastic'):
        return 'neo_hookean'
    if cards[0].get('type') == 'PowerLawSimp':
        return 'plastic'
    raise ValueError(f"material type {cards[0].get('type')!r} is neither HyperElastic nor PowerLawSimp")


def material(deck):
    """(mu, kappa) in Pa of the single HyperElastic card."""
    cards = [m for m in deck['materials'] if m.get('HyperElastic')]
    if len(cards) != 1:
        raise ValueError('the deck must hold exactly one HyperElastic card')
    he = cards[0]['HyperElastic']
    if he.get('model', 'neo_hookean') != 'neo_hookean':
        raise ValueError(f"HyperElastic model {he.get('model')!r} is not neo_hookean")
    return float(he['mu']), float(he['kappa'])


def plastic_material(deck):
    """dict(E, nu, sigma0, K, n, p0) in Pa (n, p0 dimensionless) of the single PowerLawSimp card."""
    cards = [m for m in deck['materials'] if m.get('type') == 'PowerLawSimp']
    if len(cards) != 1:
        raise ValueError('the deck must hold exactly one PowerLawSimp card')
    el, pl = cards[0]['Elastic'], cards[0]['Plastic']
    return dict(E=float(el['E']), nu=float(el['nu']), sigma0=float(pl['sigma0']), K=float(pl['K']),
                n=float(pl['n']),
                p0=float(pl.get('p0', P0_DEFAULT)))


def tangent_of(deck):
    """physics.mechanics.tl_tangent of the deck (the solver default 'symmetric' when absent)."""
    return (deck.get('physics', {}).get('mechanics') or {}).get('tl_tangent', 'symmetric')


def solver_digest(mechanical):
    """sha256 (hex) of a solver.mechanical block: Newton, Krylov, preconditioner and forcing-term
    settings. Key order does not matter; any changed value changes the digest."""
    text = json.dumps(mechanical, sort_keys=True, separators=(',', ':'), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def solver_mismatches(rows):
    """Messages for plastic rows of trend_table that share element, level and steps per leg, cover
    more than one tangent and do not share one solver_id (or lack it). The case compares the
    tangents with the same Krylov method and preconditioning."""
    groups = {}
    for r in rows:
        if r.get('branch') == 'plastic':
            groups.setdefault((str(r['element']), r['level'], r['steps_per_leg']), []).append(r)
    out = []
    for (element, level, spl), rs in sorted(groups.items(), key=lambda kv: str(kv[0])):
        if len({r['tangent'] for r in rs}) < 2:
            continue
        where = f'{element}, level {level}, {spl} steps per leg'
        missing = [r['run'] for r in rs if not r.get('solver_id')]
        if missing:
            out.append(f'{where}: solver settings not recorded for {", ".join(missing)}')
        elif len({r['solver_id'] for r in rs}) > 1:
            out.append(f'{where}: tangents run with different solver settings: '
                       + ', '.join(f"{r['run']} ({r['tangent']}, {r['solver_id']})" for r in rs))
    return out


def _at_time(pr, t, rtol=1e-9):
    hit = np.flatnonzero((pr['step'] >= 0) & (np.abs(pr['time_s'] - t) <= rtol * max(abs(t), 1.0)))
    return int(hit[-1]) if len(hit) else None


def _finite(*vals):
    return all(v is not None and np.isfinite(v) for v in vals)


def _leg_ends(pr, path):
    return {leg: _at_time(pr, leg * LEG_TIME) for leg in range(1, len(path))}


def _neo_hookean_rows(spec, deck, info, pr, path, tag, warnings):
    """Limit rows of the neo-Hookean branch and its elastic path checks."""
    par, acc = spec['parameters'], spec['proposed_acceptance']
    R, L = float(par['radius_m']), float(par['length_m'])
    mu, kappa = material(deck)
    if not math.isclose(mu, float(par['mu_Pa']), rel_tol=1e-12):
        warnings.append(f"deck mu {mu:g} Pa differs from the case value {par['mu_Pa']:g} Pa")
    ratio = kappa / mu
    if not any(math.isclose(ratio, float(r), rel_tol=1e-9) for r in par['kappa_over_mu']):
        warnings.append(f'kappa / mu = {ratio:g} is not one of the case values {par["kappa_over_mu"]}')
    rows = []
    lim_t, lim_n = acc['limit_torque_error_pct_max'], acc['limit_axial_error_pct_max']
    caveat = ('small-twist, incompressible limit: judge only with the kappa and mesh trends '
              '(tools/compare_v02.py); ' + tag)
    pos = 'rotated end, current lever arms'
    ends = _leg_ends(pr, path)
    for leg, i in ends.items():
        t = leg * LEG_TIME
        theta = path[leg]
        if theta == 0.0:
            continue
        k = theta / L
        T_ref, N_ref = reference_torque(mu, R, k), reference_axial(mu, R, k)
        var = f'theta={theta:g} rad (end of leg {leg})'
        if i is None:
            why = f'no probe row at t = {t:g}'
            rows.append(blocked('limit_torque', 'N m', T_ref, 'scalar_pct', lim_t, why, pos, t, var, SRC))
            rows.append(blocked('limit_axial_force', 'N', N_ref, 'scalar_pct', lim_n, why, pos, t, var, SRC))
            continue
        T, N = float(pr['torque_Nm'][i]), float(pr['axial_N'][i])
        conv = '' if pr['converged'][i] > 0 else '; step not converged'
        if _finite(T):
            rows.append(metric('limit_torque', 'N m', T, T_ref, 'scalar_pct', scalar_pct(T, T_ref), lim_t, pos, t,
                               var, caveat + conv, SRC))
        else:
            rows.append(blocked('limit_torque', 'N m', T_ref, 'scalar_pct', lim_t, 'non-finite torque', pos, t, var,
                                SRC))
        if _finite(N):
            rows.append(metric('limit_axial_force', 'N', N, N_ref, 'scalar_pct', scalar_pct(N, N_ref), lim_n, pos, t,
                               var, caveat + conv, SRC))
        else:
            rows.append(blocked('limit_axial_force', 'N', N_ref, 'scalar_pct', lim_n, 'non-finite axial force', pos,
                                t, var, SRC))
        rm = float(pr['radial_mid_rel'][i])
        rows.append(metric('radial_change_mid_length', '1', rm, 0.0, 'abs', abs(rm), None, 'side at z = L / 2', t,
                           var, 'mean (r - R) / R of the side nodes at mid-length; zero for an incompressible solid; '
                           'no limit in the case; ' + tag))

    # Path checks of the elastic response: back to zero torque at theta = 0, odd torque and even
    # axial force under theta -> -theta.
    i0, i1, i3 = ends.get(2), ends.get(1), ends.get(3)
    if i0 is not None and i1 is not None:
        T0, T1 = float(pr['torque_Nm'][i0]), float(pr['torque_Nm'][i1])
        rows.append(metric('torque_after_return', 'N m', T0, 0.0, 'abs_over_peak_pct', 100 * abs(T0) / abs(T1), None,
                           pos, float(pr['time_s'][i0]), 'theta=0 rad (end of leg 2)',
                           'percent of the torque at theta = 1 rad; no limit in the case; ' + tag))
    if i1 is not None and i3 is not None:
        T1, T3 = float(pr['torque_Nm'][i1]), float(pr['torque_Nm'][i3])
        N1, N3 = float(pr['axial_N'][i1]), float(pr['axial_N'][i3])
        rows.append(metric('torque_reversal_asymmetry', '%', 100 * abs(T1 + T3) / abs(T1), 0.0, 'pct',
                           100 * abs(T1 + T3) / abs(T1), None, pos, variant='theta=+1 against -1 rad',
                           note='|T(+1) + T(-1)| / |T(+1)|; no limit in the case; ' + tag))
        rows.append(metric('axial_reversal_asymmetry', '%', 100 * abs(N1 - N3) / abs(N1), 0.0, 'pct',
                           100 * abs(N1 - N3) / abs(N1), None, pos, variant='theta=+1 against -1 rad',
                           note='|N(+1) - N(-1)| / |N(+1)|; no limit in the case; ' + tag))
    return rows


SRC_PLASTIC = 'small-strain J2 torsion of the deck card (vvlib.v02.small_strain_torque_path)'


def _plastic_rows(spec, deck, info, pr, path, tag, warnings):
    """Rows of the plastic branch at the ends of the legs: torque against the small-strain
    elastic-plastic solution, axial force (zero at small strain), largest plastic strain. No limit
    in the case for any of them."""
    par = spec['parameters']
    R, L = float(par['radius_m']), float(par['length_m'])
    mat = plastic_material(deck)
    ends = _leg_ends(pr, path)
    times = [leg * LEG_TIME for leg in sorted(ends)]
    T_ss = dict(zip(sorted(ends), small_strain_torque_path(times, path, R, L, **mat)))
    peak = max(abs(v) for v in T_ss.values()) or 1.0
    pos = 'rotated end, current lever arms'
    caveat = ('small-strain reference: bounds the material part only, finite-strain effects grow with the '
              'twist; no limit in the case; ' + tag)
    rows = []
    for leg, i in ends.items():
        t = leg * LEG_TIME
        var = f'theta={path[leg]:g} rad (end of leg {leg})'
        ref = T_ss[leg]
        if i is None:
            rows.append(blocked('small_strain_torque', 'N m', ref, 'pct_of_peak', None, f'no probe row at t = {t:g}',
                                pos, t, var, SRC_PLASTIC))
            continue
        T, N = float(pr['torque_Nm'][i]), float(pr['axial_N'][i])
        conv = '' if pr['converged'][i] > 0 else '; step not converged'
        if _finite(T):
            rows.append(metric('small_strain_torque', 'N m', T, ref, 'pct_of_peak', 100 * abs(T - ref) / peak, None,
                               pos, t, var, f'percent of the largest |reference| ({peak:.6g} N m); ' + caveat + conv,
                               SRC_PLASTIC))
        else:
            rows.append(blocked('small_strain_torque', 'N m', ref, 'pct_of_peak', None, 'non-finite torque', pos, t,
                                var, SRC_PLASTIC))
        if _finite(N):
            rows.append(metric('axial_force', 'N', N, 0.0, 'abs', abs(N), None, pos, t, var,
                               'tensile positive; zero in the small-strain model, a finite-twist (Swift) effect '
                               'otherwise; no limit in the case; ' + tag + conv))
        pm = float(pr['peeq_max'][i]) if 'peeq_max' in pr else float('nan')
        rows.append(metric('peeq_max', '1', pm, None, 'none', None, None, 'Gauss points', t, var,
                           'largest equivalent plastic strain; no limit in the case; ' + tag))
    i1, i3 = ends.get(1), ends.get(3)
    if i1 is not None and i3 is not None:
        T1, T3 = float(pr['torque_Nm'][i1]), float(pr['torque_Nm'][i3])
        ratio = abs(T3) / abs(T1) if T1 else float('nan')
        ref = abs(T_ss[3]) / abs(T_ss[1]) if T_ss[1] else float('nan')
        rows.append(metric('reverse_to_forward_torque_ratio', '1', ratio, ref, 'abs', abs(ratio - ref), None, pos,
                           variant='theta=-1 against +1 rad',
                           note='|T(-1)| / |T(+1)|; above 1 from the isotropic hardening of the first leg; reference '
                                'from the small-strain model; ' + caveat, source=SRC_PLASTIC))
    return rows


def _common_rows(pr, R, tag):
    """End balances, boundary-value error and unconverged steps over the whole path."""
    rows = []
    sel = pr['step'] >= 0
    T, Tf = pr['torque_Nm'][sel], pr['torque_fixed_Nm'][sel]
    N, Nf = pr['axial_N'][sel], pr['axial_fixed_N'][sel]
    scale_T = max(float(np.max(np.abs(T))), 1e-300)
    scale_N = max(float(np.max(np.abs(N))), 1e-300)
    rows.append(metric('end_torque_balance', 'N m', float(np.max(np.abs(T + Tf))), 0.0, 'abs_over_peak',
                       float(np.max(np.abs(T + Tf))) / scale_T, None, 'both ends',
                       note='largest |T_rotated + T_fixed| over the steps, divided by the largest |T|; ' + tag))
    rows.append(metric('end_axial_balance', 'N', float(np.max(np.abs(N + Nf))), 0.0, 'abs_over_peak',
                       float(np.max(np.abs(N + Nf))) / scale_N, None, 'both ends',
                       note='largest |N_rotated + N_fixed| over the steps, divided by the largest |N|; ' + tag))
    bc = float(np.max(pr['bc_error_m'][sel]))
    rows.append(metric('rotation_bc_error', 'm', bc, 0.0, 'abs', bc / R, None, 'rotated end, current lever arms',
                       note='largest |u - (Rot(theta) - I) X| on the rotated end over the steps, error column '
                            'divided by R; ' + tag))
    unconv = int(np.sum(pr['converged'][sel] <= 0))
    rows.append(metric('unconverged_steps', '1', unconv, 0, 'count', unconv, None,
                       note=f'of {int(sel.sum())} load steps; ' + tag))
    iters = float(np.sum(pr['iterations'][sel]))
    rows.append(metric('newton_iterations_total', '1', iters, None, 'none', None, None,
                       note=f'sum of the Newton iterations over {int(sel.sum())} load steps; ' + tag))
    return rows


def _fd_name(tangent, branch='plastic'):
    """Metric name of the finite-difference check (see _fd_rows)."""
    if branch == 'neo_hookean' or tangent == 'consistent':
        return 'consistent_min_relative_Kv_error'
    return 'tangent_min_relative_Kv_error'


def _fd_rows(fd, eps_case, lim_fd, tangent, tag, branch='plastic'):
    """Best relative K v error per probed state and the largest of them.

    The case limit applies to a tangent that is meant to be the Jacobian of the residual
    ('consistent_min_relative_Kv_error'): any tangent of the neo-Hookean branch (the TL
    hyperelastic tangent with geometric stiffness is exact) and the consistent one of the plastic
    branch. The symmetric and exact plastic tangents give 'tangent_min_relative_Kv_error' without
    a limit. Rows of the sweep whose probes straddle a yield transition (branch_flips > 0) are left
    out of the best value."""
    consistent = branch == 'neo_hookean' or tangent == 'consistent'
    name = _fd_name(tangent, branch)
    lim = lim_fd if consistent else None
    src = 'cases/V02.yaml proposed_acceptance' if consistent else ''
    label = f'tl_tangent {tangent}; '
    if not fd:
        return [blocked(name, '1', 0.0, 'min_rel_l2', lim, 'no fd_check.csv rows (run_v02.py --fd-steps none?)')]
    rows = []
    probes = sorted(set(int(p) for p in fd['probe']))
    worst = None
    flips_all = fd['branch_flips'] if 'branch_flips' in fd else np.zeros_like(fd['probe'])
    restored_all = fd['state_restored'] if 'state_restored' in fd else np.ones_like(fd['probe'])
    for p in probes:
        m = fd['probe'] == p
        errs = fd['rel_error'][m]
        flips = flips_all[m]
        smooth = np.isfinite(errs) & ~(flips > 0)
        t = float(fd['time_s'][m][0])
        var = f"probe {p}: step {int(fd['step'][m][0])}, theta={fd['theta_rad'][m][0]:.6g} rad"
        missing = sorted(set(eps_case) - set(float(e) for e in fd['eps_relative'][m]))
        if not smooth.any():
            why = ('every step of the sweep straddles a yield transition' if np.isfinite(errs).any()
                   else 'no finite error in the sweep')
            rows.append(blocked(name, '1', 0.0, 'min_rel_l2', lim, why, variant=var, time_s=t))
            continue
        j = int(np.argmin(np.where(smooth, errs, np.inf)))
        best = float(errs[j])
        n_flip = int(np.sum(flips > 0))
        not_restored = int(np.sum(restored_all[m] <= 0))
        note = (label + f"best at eps {fd['eps_relative'][m][j]:g} (h = {fd['step_m'][m][j]:.3g} m) over "
                f"{int(m.sum())} steps of the sweep" + (f'; {n_flip} left out across a yield transition' if n_flip
                                                        else '')
                + (f'; eps missing: {missing}' if missing else '')
                + (f'; committed state NOT restored after {not_restored} rows' if not_restored else '') + '; ' + tag)
        rows.append(metric(name, '1', best, 0.0, 'min_rel_l2', best, lim, 'free degrees of freedom', t, var, note, src))
        worst = best if worst is None else max(worst, best)
    if worst is not None:
        rows.append(metric(name, '1', worst, 0.0, 'min_rel_l2', worst, lim, 'free degrees of freedom',
                           variant='largest over the probed states',
                           note=label + f'{len(probes)} probed states; ' + tag, source=src))
    return rows


def extract(run_dir, case_spec, conventions=None, mesh_file=None, allow_partial=False):
    data = load(run_dir, case_spec, allow_partial)
    spec, deck, info, pr, fd = data['spec'], data['deck'], data['info'], data['probes'], data['fd']
    par, acc = spec['parameters'], spec['proposed_acceptance']
    warnings = []
    R, L = float(par['radius_m']), float(par['length_m'])
    for key, want in (('radius_m', R), ('length_m', L)):
        if key in info and not math.isclose(float(info[key]), want, rel_tol=1e-12):
            warnings.append(f'run_info {key} {info[key]} differs from the case value {want}')
    path = [float(v) for v in par['theta_rad']]
    branch = branch_of(deck)
    tangent = tangent_of(deck)
    if branch == 'neo_hookean':
        mu, kappa = material(deck)
        tag = (f"level {info.get('level')}, {info.get('element')}, kappa/mu {kappa / mu:g}, "
               f"{info.get('steps_per_leg')} steps per leg")
        rows = _neo_hookean_rows(spec, deck, info, pr, path, tag, warnings)
    else:
        tag = (f"plastic, level {info.get('level')}, {info.get('element')}, tl_tangent {tangent}, "
               f"{info.get('steps_per_leg')} steps per leg")
        rows = _plastic_rows(spec, deck, info, pr, path, tag, warnings)
    rows += _common_rows(pr, R, tag)
    rows += _fd_rows(data['fd'], [float(e) for e in par['epsilon_relative']],
                     acc['consistent_min_relative_Kv_error_max'], tangent, tag, branch)

    sel = pr['step'] >= 0
    cols = ('torque_Nm', 'torque_ref_Nm', 'axial_N', 'axial_ref_N', 'radial_mid_rel', 'peeq_max')
    series = [dict(step=int(pr['step'][sel][k]), time_s=float(pr['time_s'][sel][k]),
                   theta_rad=float(pr['theta_rad'][sel][k]),
                   **{c: float(pr[c][sel][k]) for c in cols if c in pr},
                   converged=bool(pr['converged'][sel][k] > 0)) for k in range(int(sel.sum()))]
    out = {'probes': series}
    if fd:
        out['fd_check'] = [{c: float(fd[c][k]) for c in FD_COLUMNS if c in fd} for k in range(len(fd['probe']))]
    return result('V02', branch, rows, warnings, series=out)


def trend_table(runs):
    """Rows (one per run) for the trends.

    Neo-Hookean runs: level, element, kappa / mu, steps per leg, torque and axial errors (percent)
    at theta = +1 rad, radial change at mid-length and the best finite-difference error.
    Plastic runs: level, element, tangent, steps per leg, torque at theta = +1, 0 and -1 rad, the
    torque error against the small-strain model at theta = +1 rad, the total Newton iterations, the
    best finite-difference error and solver_id, the first 12 hex digits of run_info's
    mechanical_solver_sha256 (None when absent). `runs` is a list of (name, extract() output,
    run_info)."""
    out = []
    for name, ext, info in runs:
        by = {(r['quantity'], r['variant']): r for r in ext['metrics']}
        largest = 'largest over the probed states'
        newton = by.get(('newton_iterations_total', ''))
        if ext['variant'] == 'plastic':
            tangent = info.get('tangent')
            fd = by.get((_fd_name(tangent), largest))
            tq = {leg: by.get(('small_strain_torque', f'theta={th:g} rad (end of leg {leg})'))
                  for leg, th in ((1, 1.0), (2, 0.0), (3, -1.0))}
            out.append(dict(run=name, branch='plastic', level=info.get('level'), element=info.get('element'),
                            tangent=tangent, steps_per_leg=info.get('steps_per_leg'),
                            torque_p1_Nm=None if tq[1] is None else tq[1]['observed'],
                            torque_0_Nm=None if tq[2] is None else tq[2]['observed'],
                            torque_m1_Nm=None if tq[3] is None else tq[3]['observed'],
                            small_strain_err_pct=None if tq[1] is None else tq[1]['error'],
                            newton_total=None if newton is None else newton['observed'],
                            fd_min_rel_error=None if fd is None else fd['observed'],
                            solver_id=(info.get('mechanical_solver_sha256') or '')[:12] or None))
            continue
        var = 'theta=1 rad (end of leg 1)'
        tq, ax = by.get(('limit_torque', var)), by.get(('limit_axial_force', var))
        rad = by.get(('radial_change_mid_length', var))
        fd = by.get(('consistent_min_relative_Kv_error', largest))
        out.append(dict(run=name, level=info.get('level'), element=info.get('element'),
                        kappa_over_mu=info.get('kappa_over_mu'), steps_per_leg=info.get('steps_per_leg'),
                        torque_err_pct=None if tq is None else tq['error'],
                        axial_err_pct=None if ax is None else ax['error'],
                        radial_mid_rel=None if rad is None else rad['observed'],
                        fd_min_rel_error=None if fd is None else fd['observed']))
    if any(r.get('branch') == 'plastic' for r in out):
        if not all(r.get('branch') == 'plastic' for r in out):
            raise ValueError('compare neo-Hookean and plastic runs separately')
        out.sort(key=lambda r: (str(r['element']), str(r['tangent']), r['steps_per_leg'] or 0, r['level'] or 0))
    else:
        out.sort(key=lambda r: (str(r['element']), r['kappa_over_mu'] or 0, r['steps_per_leg'] or 0,
                                r['level'] or 0))
    return out
