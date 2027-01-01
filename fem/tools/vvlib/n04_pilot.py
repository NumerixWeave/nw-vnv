"""N04 independent pilot: uniaxial J2 reversal on a cube against the scalar return map."""
import numpy as np

from . import fem
from .common import (blocked, check_deck_values, dirichlet_residual, largest, load_case, load_run, metric,
                     reference, result)
from .conventions import missing, resolve

SRC_J2 = 'tools/reference.py j2'


def _drive(deck):
    for bc in deck['boundary_conditions']['dirichlet']:
        if bc['field'] == 'displacement' and bc['region'] == 'z1':
            return bc['value']
    raise ValueError('no displacement condition on z1')


def step_state(mesh, step, conv):
    """Axial strain (mean u_z on z1 over the cube height), PEEQ mean and spread over all Gauss
    points, and axial stress sigma_zz (Pa) averaged over all Gauss points (None when the stress
    component order is not settled). The averages do not depend on the Gauss point order."""
    L = float(np.ptp(mesh.coords[:, 2]))
    eps = float(step.fields['displacement'][mesh.nsets['z1'], 2].mean()) / L
    pq = step.fields['peeq']
    szz = None
    if 'stress' in step.fields and not missing(conv, 'stress_components'):
        szz = float(fem.voigt_to_tensor(step.fields['stress'], conv['stress_components'])[..., 2, 2].mean())
    return eps, float(pq.mean()), float(np.ptp(pq)), szz


def unloading_step(mesh, res, i, conv, E, H, Y, p1):
    """Axial strains and stresses (Pa) at written step i (the first turning point) and the next
    written step, the time (s) of the latter, and the reason the pair cannot give the elastic
    unloading slope, or None. A pair is refused when the next written step is not the next solver
    step, when the strain does not decrease, or when the strain decrease exceeds the elastic
    unloading range 2 (Y + H p1) / E, p1 being the reference PEEQ at the turning point."""
    s0, s1 = res.steps[i], res.steps[i + 1]
    e0, _, _, sig0 = step_state(mesh, s0, conv)
    e1, _, _, sig1 = step_state(mesh, s1, conv)
    elastic = 2 * (Y + H * p1) / E
    why = None
    if s1.step != s0.step + 1:
        why = f'written steps {s0.step} and {s1.step} are not consecutive solver steps'
    elif not e1 < e0:
        why = f'axial strain does not decrease after the turning point ({e0:.6g} to {e1:.6g})'
    elif e0 - e1 > elastic:
        why = f'strain decrease {e0 - e1:.6g} exceeds the elastic unloading range {elastic:.6g}'
    return e0, e1, sig0, sig1, s1.time, why


def extract(run_dir, case_spec, conventions=None, mesh_file=None):
    spec = load_case(case_spec)
    par, acc = spec['parameters'], spec['proposed_acceptance']
    conv = resolve(conventions)
    deck, mesh, res, _, warnings = load_run(run_dir, ['displacement', 'stress', 'peeq'], mesh_file)
    fem.check_jacobians(mesh.coords, mesh.conn)
    j2 = reference().j2
    E, nu, H, Y = par['E_Pa'], par['nu'], par['H_Pa'], par['sigma0_Pa']
    mat = deck['materials'][0]
    check_deck_values({'E': (mat['Elastic'].get('E'), E), 'nu': (mat['Elastic'].get('nu'), nu),
                       'sigma0': (mat['Plastic'].get('sigma0'), Y), 'K': (mat['Plastic'].get('K'), H),
                       'n': (mat['Plastic'].get('n'), 1.0)})
    path = [float(s) for s in par['axial_strain']]
    ref = list(j2(path, E, H, Y))
    peak = max(abs(r['sigma_Pa']) for r in ref)
    L = float(np.ptp(mesh.coords[:, 2]))
    table = np.asarray(_drive(deck)['table'], dtype=float)
    if table.shape[0] != len(path) or not np.allclose(table[:, 1] / L, path, rtol=0, atol=1e-12):
        warnings.append('deck displacement table divided by the cube height differs from the case strain path')
    no_stress = ('field stress not written' if 'stress' not in res.steps[0].fields else
                 'convention not settled: stress_components' if missing(conv, 'stress_components') else None)
    rows = []
    for k in range(1, len(path)):
        t = float(table[k, 0]) if k < table.shape[0] else None
        s = res.at_time(t) if t is not None else None
        r = ref[k]
        pos = f'turning point {k}, strain {path[k]}'
        if s is None:
            why = f'no step written at t = {t} s' if t is not None else 'turning point not in the deck table'
            rows.append(blocked('axial_stress', 'Pa', r['sigma_Pa'], 'peak_normalized_pct',
                                acc['peak_normalized_stress_error_pct_max'], why, pos, t, source=SRC_J2))
            rows.append(blocked('peeq', '1', r['peeq'], 'abs', acc['peeq_abs_error_max'], why, pos, t,
                                source=SRC_J2))
            continue
        eps, pq, spread, szz = step_state(mesh, s, conv)
        rows.append(metric('axial_strain', '1', eps, path[k], 'abs', abs(eps - path[k]), position=pos, time_s=s.time,
                           note='mean u_z on z1 over the cube height', source='cases/N04.yaml axial_strain'))
        if szz is None:
            rows.append(blocked('axial_stress', 'Pa', r['sigma_Pa'], 'peak_normalized_pct',
                                acc['peak_normalized_stress_error_pct_max'], no_stress, pos, s.time, source=SRC_J2))
        else:
            rows.append(metric('axial_stress', 'Pa', szz, r['sigma_Pa'], 'peak_normalized_pct',
                               100 * abs(szz - r['sigma_Pa']) / peak, acc['peak_normalized_stress_error_pct_max'],
                               pos, s.time, note=f'error divided by the peak reference |stress| {peak:.6g} Pa',
                               source=SRC_J2))
        rows.append(metric('peeq', '1', pq, r['peeq'], 'abs', abs(pq - r['peeq']), acc['peeq_abs_error_max'],
                           pos, s.time, note=f'mean over Gauss points; spread {spread:.3g}', source=SRC_J2))

    t1 = float(table[1, 0])
    s_t1 = res.at_time(t1)
    i = next((n for n, s in enumerate(res.steps) if s is s_t1), None)
    lim = acc['unload_slope_error_pct_max']
    src_e = 'cases/N04.yaml E_Pa'
    if i is None or i + 1 >= len(res.steps):
        rows.append(blocked('unloading_slope', 'Pa', E, 'scalar_pct', lim, 'turning point or next step not written',
                            source=src_e))
    elif no_stress:
        rows.append(blocked('unloading_slope', 'Pa', E, 'scalar_pct', lim, no_stress, time_s=t1, source=src_e))
    else:
        e0, e1, sig0, sig1, t_next, why = unloading_step(mesh, res, i, conv, E, H, Y, ref[1]['peeq'])
        if why:
            rows.append(blocked('unloading_slope', 'Pa', E, 'scalar_pct', lim, why, time_s=t_next, source=src_e))
        else:
            slope = (sig1 - sig0) / (e1 - e0)
            rows.append(metric('unloading_slope', 'Pa', slope, E, 'scalar_pct', 100 * abs(slope - E) / E, lim,
                               time_s=t_next, source=src_e,
                               note='d(sigma_zz)/d(axial strain) over the first solver step after the first '
                                    'turning point, against the elastic modulus'))
    last = res.steps[-1]
    bc = largest(dirichlet_residual(deck, mesh, 'displacement', s.fields['displacement'], s.time) for s in res.steps)
    rows.append(metric('dirichlet_residual_displacement', 'm', bc, 0.0, 'abs', bc, time_s=last.time,
                       note='largest |u - prescribed| over all written steps, tabular z1 included',
                       source='resolved.yaml dirichlet'))
    rows.append(blocked('plastic_work_nonnegative', 'J', None, 'sign', None, 'not computed by this extractor'))
    return result('N04_pilot', 'pilot', rows, warnings)
