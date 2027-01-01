"""N03 (NAFEMS T3): temperature at x = 0.08 m and t = 32 s against the continuum series."""
import numpy as np

from . import fem
from .common import (blocked, check_deck_values, dirichlet_residual, largest, load_case, load_run, metric,
                     reference, result)

KELVIN_AT_0C = 273.15
SERIES_TERMS = 20000
SRC_SERIES = 'tools/reference.py t3'


def extract(run_dir, case_spec, conventions=None, mesh_file=None):
    """Temperature in deg C (nodal temperature in K minus 273.15) interpolated at x = x_m on the
    bar axis for every written step, the series value and the absolute error in K. The row at
    time_s (32 s) carries the case limit; the per-step rows carry no limit."""
    spec = load_case(case_spec)
    par, acc = spec['parameters'], spec['proposed_acceptance']
    deck, mesh, res, _, warnings = load_run(run_dir, ['temperature'], mesh_file)
    fem.check_jacobians(mesh.coords, mesh.conn)
    mat = deck['materials'][0]
    check_deck_values({'rho': (mat['Elastic'].get('rho'), par['rho_kg_m3']),
                       'specific_heat': (mat['Thermal'].get('specific_heat'), par['cp_J_kgK']),
                       'conductivity': (mat['Thermal'].get('conductivity'), par['k_W_mK']),
                       'initial_temperature': (deck['physics']['thermal'].get('initial_temperature'), KELVIN_AT_0C)})
    ref = reference()
    x, w, t_target = float(par['x_m']), float(par['width_m']), float(par['time_s'])
    point = np.array([x, w / 2, w / 2])
    limit = acc['temperature_abs_max_K']
    rows, history, bc = [], [], []
    for s in res.steps:
        T = s.fields['temperature']
        obs = float(fem.interpolate(mesh.coords, mesh.conn, T, point)) - KELVIN_AT_0C
        tref = ref.t3(SERIES_TERMS, s.time, x)
        history.append(dict(step=s.step, time_s=s.time, temperature_C=obs, series_C=tref, error_K=obs - tref))
        bc.append(dirichlet_residual(deck, mesh, 'temperature', T, s.time))
        rows.append(metric('temperature_C', 'degC', obs, tref, 'abs_K', abs(obs - tref),
                           position=f'x={x} m', time_s=s.time, variant='history', source=SRC_SERIES))
    target = res.at_time(t_target)
    if target is None:
        last = res.steps[-1]
        rows.insert(0, blocked('temperature_C', 'degC', ref.t3(SERIES_TERMS, t_target, x), 'abs_K', limit,
                               f't = {t_target} s not written; last written step {last.step} at t = {last.time} s',
                               position=f'x={x} m', time_s=t_target, variant='target', source=SRC_SERIES))
    else:
        h = next(r for r in history if r['step'] == target.step)
        rows.insert(0, metric('temperature_C', 'degC', h['temperature_C'], h['series_C'], 'abs_K',
                              abs(h['error_K']), limit, position=f'x={x} m', time_s=target.time,
                              variant='target', note=f'published target {par.get("target_C")} degC',
                              source=SRC_SERIES))
    bc_worst = largest(bc)
    rows.append(metric('dirichlet_residual_temperature', 'K', bc_worst, 0.0, 'abs', bc_worst,
                       note='largest |T - prescribed| on cold and hot sets over all written steps; '
                            'checks node order and tabular values in K', source='resolved.yaml dirichlet'))
    rows.append(blocked('heat_balance', 'J', None, 'rel', None,
                        'boundary heat flows are not in the solver output; stored heat minus the heat '
                        'through the cold and hot faces needs them'))
    rows.append(blocked('finest_pair_abs_change', 'K', None, 'abs_K', acc.get('finest_pair_abs_change_K'),
                        'needs a refinement series, not a single run'))
    return result('N03', 'pilot', rows, warnings, series={'history': history})
