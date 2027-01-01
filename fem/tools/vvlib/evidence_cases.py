"""Evidence folders of the signed cases: what is particular to each case.

Every case gives its runs, the judged rows that need two runs, the data and panels of its figures, the
values of its page and the figures its claim in CLAIMS.md states. All numbers come from the runs, the
case file and the reference formulas of the kit.
"""
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import v01, v06a, v07, v08
from .common import PACKAGE_ROOT, reference, scalar_pct
from .evidence import inside_from, number, pick, shown, sig, study_row, table, thin
from .io import read_inp, read_yaml

ELEMENTS = {'hex8': 'HEX8', 'hex20': 'HEX20', 'tet4': 'Tet4', 'tet10': 'Tet10'}


@dataclass
class Context:
    """One case: its file, its runs and their rows. `source` is None when only the evidence folder is read."""
    case: str
    spec: dict
    metrics: dict
    source: object = None
    results: list = field(default_factory=list)

    @property
    def par(self):
        return self.spec['parameters']

    @property
    def acc(self):
        return self.spec['proposed_acceptance']

    def row(self, run, quantity, variant=None, position=None):
        return pick([r for r in self.results if r['run'] == run], quantity, variant, position)

    def value(self, run, quantity, variant=None, position=None, key='observed'):
        return number(pick(self.metrics[run], quantity, variant, position)[key])

    def study(self, quantity):
        return [r for r in self.results if '|' in r['run'] and r['quantity'] == quantity]


@dataclass
class Case:
    title: str
    tests: str                  # front page: what the case tests
    kind: str                   # front page: kind of reference
    study: object               # judged rows that need two runs
    series: object              # figure data
    figures: dict               # {file name: panels}
    values: object              # values of the page
    front: object               # judged rows covered by the signature, for the worst figure of the front page
    claims: object              # figures the claim states
    replaced: tuple = ()        # quantities the study rows give in place of blocked rows
    poster: str = None          # file name of the rendered picture
    select: object = None       # filter of run names within the case


def levels(C):
    """{element: {level: run name}} of the refinement series, elements in the order of ELEMENTS."""
    out = {e: {} for e in ELEMENTS}
    for name in C.metrics:
        m = re.fullmatch(r'\w+?_(hex8|hex20|tet4|tet10)_L(\d+)', name)
        out[m.group(1)][int(m.group(2))] = name
    return {e: dict(sorted(v.items())) for e, v in out.items() if v}


def span(names):
    names = list(names)
    return f'{names[0]} to {names[-1]}' if len(names) > 1 else str(names[0])


def level_ticks(values):
    return {v: str(v) for v in values}


def limit_line(name, xs, value):
    return name, [min(xs), max(xs)], [value, value]


def rows_of(items):
    return [(r['run'], float(r['error']), r) for r in items]


def damage_rows(C):
    return rows_of(r for r in C.results if r['quantity'] == 'damage_decrease')


# N01 -----------------------------------------------------------------------------------------------

def n01_rows(C):
    return {e: {k: C.row(run, 'sigma_yy', 'solver_extrapolated') for k, run in runs.items()}
            for e, runs in levels(C).items()}


def n01_study(C):
    out = []
    for e, runs in levels(C).items():
        a, b = list(runs.values())[-2:]
        va, vb = (C.value(x, 'sigma_yy', 'solver_extrapolated') for x in (a, b))
        change = scalar_pct(va, vb)
        out.append(study_row((a, b), 'finest_pair_change', va, vb, change, 'scalar_pct', C.acc['finest_pair_change_pct_max'],
                             variant=e, position='D', units='Pa'))
    return out


def n01_series(C):
    rows = n01_rows(C)
    out = [('error', ELEMENTS[e], list(r), [float(x['error']) for x in r.values()]) for e, r in rows.items()]
    xs = sorted({k for r in rows.values() for k in r})
    limit = C.acc['sigma_yy_relative_pct_max']
    out.append(('error', *limit_line(f'limit {limit:g} %', xs, limit)))
    out += [('stress', ELEMENTS[e], list(r), [float(x['observed']) / 1e6 for x in r.values()]) for e, r in rows.items()]
    out.append(('stress', *limit_line(f'reference: NAFEMS target {C.par["target_Pa"] / 1e6:g} MPa', xs, C.par['target_Pa'] / 1e6)))
    return out


def n01_values(C):
    rows, change = n01_rows(C), {r['variant']: r for r in C.study('finest_pair_change')}
    body = []
    for e, r in rows.items():
        for k, x in r.items():
            body.append((ELEMENTS[e], k, sig(float(x['observed']) / 1e6, 4), shown(x),
                         shown(change[e], 2) if k == list(r)[-1] else ''))
    near = [r for r in C.results if r['variant'] == 'solver_nearest_gp']
    return dict(results=table(('Element', 'Level', 'Stress at D, MPa', 'Error, % (limit '
                               f'{C.acc["sigma_yy_relative_pct_max"]:g})', 'Change between the two finest levels, % (limit '
                               f'{C.acc["finest_pair_change_pct_max"]:g})'), body),
                target=f'{C.par["target_Pa"] / 1e6:g}', pressure=f'{C.par["pressure_Pa"] / 1e6:g}',
                thickness=f'{C.par["thickness_m"]:g}', inner=' m and '.join(f'{v:g}' for v in C.par['inner_axes_m']),
                outer=' m and '.join(f'{v:g}' for v in C.par['outer_axes_m']),
                D=', '.join(f'{v:g}' for v in C.par['D_m']), E=f'{C.par["E_Pa"] / 1e9:g}', nu=f'{C.par["nu"]:g}',
                outside=', '.join(f'{ELEMENTS[e]} at level {k} ({sig(float(x["error"]))} %)' for e, r in rows.items()
                                  for k, x in r.items() if x['inside'] != 'true'),
                near_min=sig(min(float(r['error']) for r in near)), near_max=sig(max(float(r['error']) for r in near)),
                near_n=len(near))


def n01_front(C):
    out = C.study('finest_pair_change')
    for r in n01_rows(C).values():
        start = inside_from(r)
        out += [x for k, x in r.items() if start is not None and k >= start]
    return out


def n01_claims(C):
    rows, change = n01_rows(C), {r['variant']: r for r in C.study('finest_pair_change')}
    lim, lim2 = (C.acc['sigma_yy_relative_pct_max'], '%'), (C.acc['finest_pair_change_pct_max'], '%')
    num = r'[-\d., ]+'

    def stress(e, ks):
        return [(rows[e][k]['run'], float(rows[e][k]['observed']) / 1e6, rows[e][k]) for k in ks]

    def error(e, ks):
        return rows_of(rows[e][k] for k in ks)

    fine = {e: [k for k in rows[e] if k >= inside_from(rows[e])] for e in rows}
    bricks, tets20 = 'Thick plate under pressure, HEX20', 'Thick plate under pressure, Tet10'
    both = 'Thick plate under pressure, HEX8 at levels'
    return [
        (bricks, 'HEX20 stress at D', rf'Stress at D (?P<v>{num}) MPa', stress('hex20', rows['hex20']), None, 'each'),
        (bricks, 'HEX20 stress error', rf'\((?P<v>{num}) %; limit (?P<limit>\d+ %)\)', error('hex20', rows['hex20']), lim, 'each'),
        (bricks, 'HEX20 change of the finest pair', r'change between levels \d+ and \d+ (?P<v>[\d.]+) % \(limit (?P<limit>\d+ %)\)',
         rows_of([change['hex20']]), lim2, 'each'),
        (tets20, 'Tet10 stress at D', rf'Stress at D (?P<v>{num}) MPa', stress('tet10', rows['tet10']), None, 'each'),
        (tets20, 'Tet10 stress error', rf'\((?P<v>{num}) %; limit (?P<limit>\d+ %)\)', error('tet10', rows['tet10']), lim, 'each'),
        (both, 'HEX8 stress at D', rf'HEX8 (?P<v>{num}) MPa', stress('hex8', fine['hex8']), None, 'each'),
        (both, 'HEX8 stress error', rf'HEX8 {num} MPa \((?P<v>{num}) %\)', error('hex8', fine['hex8']), None, 'each'),
        (both, 'HEX8 change of the finest pair', r'levels 8 and 16 (?P<v>[\d.]+) % \(limit (?P<limit>\d+ %)\)',
         rows_of([change['hex8']]), lim2, 'each'),
        (both, 'Tet4 stress at D', rf'Tet4 (?P<v>{num}) MPa', stress('tet4', fine['tet4']), None, 'each'),
        (both, 'Tet4 stress error', rf'Tet4 {num} MPa \((?P<v>{num}) %\)', error('tet4', fine['tet4']), None, 'each'),
        (both, 'Tet4 change of the finest pair', r'levels 16 and 32 (?P<v>[\d.]+) % \(limit (?P<limit>\d+ %)\)',
         rows_of([change['tet4']]), lim2, 'each')]


# N03 -----------------------------------------------------------------------------------------------

def n03_rows(C):
    return {k: C.row(run, 'temperature_C', 'target') for k, run in levels(C)['hex8'].items()}


def n03_study(C):
    a, b = list(levels(C)['hex8'].values())[-2:]
    va, vb = (C.value(x, 'temperature_C', 'target') for x in (a, b))
    return [study_row((a, b), 'finest_pair_abs_change', va, vb, abs(va - vb), 'abs_K', C.acc['finest_pair_abs_change_K'],
                      position=f'x={C.par["x_m"]:g} m', units='degC')]


def n03_series(C):
    out, runs = [], levels(C)['hex8']
    for k in (min(runs), max(runs)):
        rows = C.source.series(runs[k], 'history')
        t = [float(r['time_s']) for r in rows]
        out.append(('history', f'level {k}', *thin(t, [float(r['temperature_C']) for r in rows], 200)))
    out.append(('history', 'reference: series solution', *thin(t, [float(r['series_C']) for r in rows], 200)))
    rows, limit = n03_rows(C), C.acc['temperature_abs_max_K']
    out.append(('error', 'HEX8', list(rows), [float(r['error']) for r in rows.values()]))
    out.append(('error', *limit_line(f'limit {limit:g} K', list(rows), limit)))
    return out


def n03_values(C):
    rows, change = n03_rows(C), C.study('finest_pair_abs_change')[0]
    body = [(k, C.par['nx'][i], C.par['dt_s'][i], sig(float(r['observed']), 4), shown(r),
             shown(change) if k == max(rows) else '') for i, (k, r) in enumerate(rows.items())]
    first = next(iter(rows.values()))
    return dict(results=table(('Level', 'Elements along the bar', 'Time step, s', 'Temperature, °C',
                               f'Error, K (limit {C.acc["temperature_abs_max_K"]:g})',
                               f'Change between the two finest levels, K (limit {C.acc["finest_pair_abs_change_K"]:g})'), body),
                length=f'{C.par["length_m"] * 1e3:g}', x=f'{C.par["x_m"] * 1e3:g}', t=f'{C.par["time_s"]:g}',
                target=f'{C.par["target_C"]:g}', series=sig(float(first['reference']), 6), start=inside_from(rows),
                outside=' and '.join(f'level {k}' for k, r in rows.items() if r['inside'] != 'true'),
                k=f'{C.par["k_W_mK"]:g}', cp=f'{C.par["cp_J_kgK"]:g}', rho=f'{C.par["rho_kg_m3"]:g}')


def n03_front(C):
    rows = n03_rows(C)
    return C.study('finest_pair_abs_change') + [r for k, r in rows.items() if k >= inside_from(rows)]


def n03_claims(C):
    name = 'Transient conduction'
    return [(name, 'temperature error', r's: (?P<v>[\d., ]+) K over levels \d+ to \d+ \(limit (?P<limit>[\d.]+ K)',
             rows_of(n03_rows(C).values()), (C.acc['temperature_abs_max_K'], 'K'), 'each'),
            (name, 'change of the finest pair', r'change between levels \d+ and \d+ (?P<v>[\d.]+) K \(limit (?P<limit>[\d.]+ K)\)',
             rows_of(C.study('finest_pair_abs_change')), (C.acc['finest_pair_abs_change_K'], 'K'), 'each')]


# N04 pilot -----------------------------------------------------------------------------------------

def n04_rows(C, quantity):
    return [r for r in C.results if r['quantity'] == quantity]


def n04_series(C):
    corners = C.par['axial_strain']
    path = [corners[0] + 0.0]
    for a, b in zip(corners, corners[1:]):
        path += list(np.linspace(a, b, 121)[1:])
    exact = [r['sigma_Pa'] / 1e6 for r in reference().j2(path, C.par['E_Pa'], C.par['H_Pa'], C.par['sigma0_Pa'])]
    out = [('path', 'reference: exact stress path', [100 * e for e in path], exact)]
    run = next(iter(C.metrics))
    strain = [number(r['observed']) * 100 for r in C.metrics[run] if r['quantity'] == 'axial_strain']
    stress = [float(r['observed']) / 1e6 for r in n04_rows(C, 'axial_stress')]
    out.append(('path', 'solver, turning points', strain, stress))
    for name, q in (('stress', 'axial_stress'), ('plastic strain', 'peeq')):
        rows = n04_rows(C, q)
        out.append(('error', name, range(1, len(rows) + 1), [float(r['error']) / float(r['limit']) for r in rows]))
    out.append(('error', *limit_line('limit', range(1, len(rows) + 1), 1.0)))
    return out


def n04_values(C):
    body = []
    for s, p in zip(n04_rows(C, 'axial_stress'), n04_rows(C, 'peeq')):
        point, _, strain = s['position'].partition(', strain ')
        body.append((point, f'{float(strain):g}', sig(float(s['observed']) / 1e6, 4), shown(s, 2),
                     sig(float(p['observed']), 4), shown(p, 2)))
    slope = n04_rows(C, 'unloading_slope')[0]
    return dict(results=table(('Point', 'Axial strain', 'Stress, MPa',
                               f'Stress error, % of the peak stress (limit {C.acc["peak_normalized_stress_error_pct_max"]:g})',
                               'Plastic strain', f'Plastic strain error (limit {C.acc["peeq_abs_error_max"]:g})'), body),
                slope=sig(float(slope['observed']) / 1e9, 4), slope_error=shown(slope, 2),
                slope_limit=f'{float(slope["limit"]):g}', E=f'{C.par["E_Pa"] / 1e9:g}', Y=f'{C.par["sigma0_Pa"] / 1e6:g}',
                H=f'{C.par["H_Pa"] / 1e9:g}', peak=f'{max(C.par["axial_strain"]) * 100:g}')


def n04_claims(C):
    name = 'J2 pilot path'
    bound = r'within (?P<v>\de-\d+)'
    return [(name, 'stress at the turning points, %', rf'Stress at the turning points {bound} % \(limit (?P<limit>[\d.]+ %)\)',
             rows_of(n04_rows(C, 'axial_stress')), (C.acc['peak_normalized_stress_error_pct_max'], '%'), 'most'),
            (name, 'plastic strain', rf'plastic strain {bound} \(limit (?P<limit>[\de-]+)\)', rows_of(n04_rows(C, 'peeq')),
             None, 'most'),
            (name, 'unloading slope, %', rf'unloading slope {bound} % \(limit (?P<limit>[\d.]+ %)\)',
             rows_of(n04_rows(C, 'unloading_slope')), (C.acc['unload_slope_error_pct_max'], '%'), 'most')]


# V01 -----------------------------------------------------------------------------------------------

V01_ERRORS = (('displacement_L2_relative', 'displacement_L2_order'), ('energy_norm_relative', 'energy_norm_order'))


def v01_sizes(C, element, ks):
    """In-plane element sizes (m) by level. The mesh of level 1 in meshes/ gives the size and the number
    of elements around the bore. Refinement halves both in-plane directions; on elements with straight
    edges the polygon at a finer level also fills more of the circle. Each brick is split into six
    tetrahedra."""
    mesh = read_inp(PACKAGE_ROOT / 'meshes' / 'V01.inp')
    x = mesh.coords[mesh.nsets['bore']]
    n = len(np.unique(np.round(np.arctan2(x[:, 1], x[:, 0]), 9))) - 1
    fill = lambda k: math.sin(math.pi / (2 * n * k)) / (math.pi / (2 * n * k))  # noqa: E731
    h1 = v01.element_size(mesh, C.par['depth_m']) / (math.sqrt(6) if element.startswith('tet') else 1.0)
    straight = element in v01.LINEAR
    return [h1 / k * math.sqrt((fill(k) if straight else 1.0) / fill(1)) for k in ks]


def v01_study(C):
    out = []
    for e, runs in levels(C).items():
        names, h = list(runs.values()), v01_sizes(C, e, runs)
        for (error, order), gate in zip(V01_ERRORS, v01.order_gates(e, C.acc)):
            values = [C.value(n, error) for n in names]
            for pair, p in zip(zip(names, names[1:]), v01.observed_orders(h, values)):
                out.append(study_row(pair, order, p, None, None, 'order_min', gate, variant=e, units='1', minimum=True))
    return out


def v01_rows(C):
    return {e: {k: C.row(run, 'bore_hoop_stress', 'solver_stress') for k, run in runs.items()}
            for e, runs in levels(C).items()}


def v01_series(C):
    rows, out = v01_rows(C), []
    xs = list(next(iter(rows.values())))
    for e, r in rows.items():
        out.append(('hoop', ELEMENTS[e], list(r), [float(x['error']) for x in r.values()]))
    out.append(('hoop', *limit_line(f'limit {C.acc["bore_error_pct_max"]:g} %', xs, C.acc['bore_error_pct_max'])))
    for panel, (error, order) in zip(('L2', 'energy'), V01_ERRORS):
        for e, runs in levels(C).items():
            out.append((panel, ELEMENTS[e], list(runs), [C.value(n, error) for n in runs.values()]))
        for e in rows:
            p = [float(r['observed']) for r in C.study(order) if r['variant'] == e]
            out.append((f'{panel} order', ELEMENTS[e], range(1, len(p) + 1), p))
        for kind, e in (('HEX8 and Tet4', 'hex8'), ('HEX20 and Tet10', 'hex20')):
            gate = v01.order_gates(e, C.acc)[0 if panel == 'L2' else 1]
            out.append((f'{panel} order', *limit_line(f'gate {gate:g}, {kind}', range(1, len(p) + 1), gate)))
    return out


def v01_values(C):
    rows, body = v01_rows(C), []
    for e, r in rows.items():
        l2, en = ([x for x in C.study(q) if x['variant'] == e] for _, q in V01_ERRORS)
        for i, (k, x) in enumerate(r.items()):
            body.append((ELEMENTS[e], k, shown(x), *(shown(o[i - 1], key='observed') if i else '' for o in (l2, en))))
    acc = C.acc
    return dict(results=table(('Element', 'Level', f'Hoop stress error at the bore, % (limit {acc["bore_error_pct_max"]:g})',
                               'Displacement order', 'Energy order'), body),
                gates=table(('Elements', 'Displacement order, at least', 'Energy order, at least'),
                            [('HEX8 and Tet4 (linear)', *(f'{g:g}' for g in v01.order_gates('hex8', acc))),
                             ('HEX20 and Tet10 (quadratic)', *(f'{g:g}' for g in v01.order_gates('hex20', acc)))]),
                a=f'{C.par["a_m"] * 1e3:g}', b=f'{C.par["b_m"] * 1e3:g}', p=f'{C.par["p_Pa"] / 1e6:g}',
                E=f'{C.par["E_Pa"] / 1e9:g}', nu=f'{C.par["nu"]:g}',
                hoop=sig(float(next(iter(rows['hex8'].values()))['reference']) / 1e6, 4),
                outside=', '.join(f'{ELEMENTS[e]} at level {k} ({sig(float(x["error"]))} %)' for e, r in rows.items()
                                  for k, x in r.items() if x['inside'] != 'true'))


def v01_front(C):
    out = [r for _, q in V01_ERRORS for r in C.study(q)]
    for r in v01_rows(C).values():
        out += [x for k, x in r.items() if k >= inside_from(r)]
    return out


def v01_claims(C):
    rows, num, acc = v01_rows(C), r'[\d., ]+', C.acc
    out = []
    for claim, e, head in (('Lamé cylinder, HEX8', 'hex8', r'HEX8: '), ('Lamé cylinder, HEX8', 'hex20', r'HEX20: '),
                           ('Lamé cylinder, Tet10', 'tet10', r'Tet10: '), ('Lamé cylinder, Tet10', 'tet4', r'Tet4: ')):
        name = ELEMENTS[e]
        for (_, q), gate, text in zip(V01_ERRORS, v01.order_gates(e, acc), ('displacement L2 orders', 'energy-norm orders')):
            values = [(r['run'], float(r['observed']), r) for r in C.study(q) if r['variant'] == e]
            out.append((claim, f'{name} {text}', rf'{head}[^H]*?{text} (?P<v>{num}) \(gate (?P<limit>[\d.]+)\)', values,
                        (gate, ''), 'each'))
        fine = [x for k, x in rows[e].items() if k >= inside_from(rows[e])]
        out.append((claim, f'{name} bore hoop stress error', rf'{head}[^H]*?bore hoop stress error (?P<v>{num}) %[^(]*\(limit (?P<limit>\d+ %)\)',
                    rows_of(fine), (acc['bore_error_pct_max'], '%'), 'each'))
    return out


# V03 -----------------------------------------------------------------------------------------------

V03_ROWS = (('free_face_first_peak_time', None, 'peak time'), ('free_face_first_peak_velocity', None, 'peak velocity'),
            ('gauge_reflected_peak_velocity', None, 'reflected pulse'),
            ('post_drive_energy_drift', 'lumped_mass', 'energy drift, lumped mass'),
            ('post_drive_energy_drift', 'consistent_mass', 'energy drift, consistent mass'))


def v03_series(C):
    runs, out = levels(C)['hex8'], []
    for k in (max(runs), min(runs)):
        rows = C.source.series(runs[k], 'velocity')
        t = [float(r['velocity_time_s']) * 1e6 for r in rows]
        if k == max(runs):
            exact = ('trace', 'reference: exact solution', *thin(t, [float(r['free_face_reference_m_s']) for r in rows], 351))
        out.append(('trace', f'level {k}', *thin(t, [float(r['free_face_vz_m_s']) for r in rows], 351)))
    out.append(exact)
    for q, variant, label in V03_ROWS:
        rows = [C.row(run, q, variant) for run in runs.values()]
        out.append(('share', label, list(runs), [100 * float(r['error']) / float(r['limit']) for r in rows]))
    out.append(('share', *limit_line('limit', list(runs), 100.0)))
    return out


def v03_values(C):
    runs = levels(C)['hex8']
    limits = [float(C.row(runs[min(runs)], q, v)['limit']) for q, v, _ in V03_ROWS]
    body = [(k, C.par['nz'][i], *(shown(C.row(run, q, v)) for q, v, _ in V03_ROWS)) for i, (k, run) in enumerate(runs.items())]
    signs = [C.row(run, 'gauge_reflected_sign') for run in runs.values()]
    return dict(results=table(('Level', 'Elements along the bar', *(f'{label[0].upper() + label[1:]}, % (limit {x:g})'
                                                                   for (_, _, label), x in zip(V03_ROWS, limits))), body),
                signs='has the right sign at every level' if all(r['inside'] == 'true' for r in signs)
                else 'does not have the right sign at every level',
                length=f'{C.par["length_m"]:g}', c=sig(C.par['c_m_s'], 4), t=sig(C.par['peak_time_s'] * 1e6, 5),
                v=f'{C.par["peak_m_s"]:g}', stop=f'{C.par["stop_s"] * 1e6:g}', E=f'{C.par["E_Pa"] / 1e9:g}',
                nu=f'{C.par["nu"]:g}', rho=f'{C.par["rho_kg_m3"]:g}')


def v03_claims(C):
    runs = levels(C)['hex8'].values()
    get = lambda q, v=None: rows_of(C.row(run, q, v) for run in runs)  # noqa: E731
    drift = lambda mass: rows_of(r for r in C.results if (r['quantity'], r['variant']) == ('post_drive_energy_drift', mass))  # noqa: E731
    acc, name = C.acc, 'Longitudinal pulse'
    return [(name, 'peak time error', r'peak time error (?P<v>[\d., ]+) % over levels \d+ to \d+ \(limit (?P<limit>[\d.]+ %)\)',
             get('free_face_first_peak_time'), (acc['peak_time_error_pct_max'], '%'), 'each'),
            (name, 'amplitude', r'amplitude within (?P<v>[\d.]+) % \(limit (?P<limit>[\d.]+ %)\)',
             get('free_face_first_peak_velocity'), (acc['amplitude_error_pct_max'], '%'), 'most'),
            (name, 'reflected pulse', r'right sign and within (?P<v>[\d.]+) % \(limit (?P<limit>[\d.]+ %)\)',
             get('gauge_reflected_peak_velocity') + get('gauge_reflected_sign'), (acc['amplitude_error_pct_max'], '%'), 'most'),
            (name, 'energy drift, lumped mass', r'energy drift at every level at most (?P<v>[\d.]+) % with the lumped mass',
             drift('lumped_mass'), None, 'most'),
            (name, 'energy drift, consistent mass',
             r'and (?P<v>[\d.]+) % with the consistent mass \(limit (?P<limit>[\d.]+ %)\)',
             drift('consistent_mass'), (acc['post_drive_energy_drift_pct_max'], '%'), 'most')]


# V06a ----------------------------------------------------------------------------------------------

# Runs whose peak forces are compared, the more resolved or stiffer run second.
V06A_PAIRS = (('v06a_deck', 'v06a_dx2.5e-4', 'element size 0.5 to 0.25 mm', 'size\n0.5 to\n0.25 mm'),
              ('v06a_dx2.5e-4', 'v06a_dx1.25e-4', 'element size 0.25 to 0.125 mm', 'size\n0.25 to\n0.125 mm'),
              ('v06a_deck', 'v06a_n800', 'load steps 400 to 800', 'steps\n400 to\n800'), ('v06a_K1e13', 'v06a_deck', 'interface stiffness 1e13 to 1e14 Pa/m', 'stiffness\n1e13 to\n1e14'),
              ('v06a_deck', 'v06a_K1e15', 'interface stiffness 1e14 to 1e15 Pa/m', 'stiffness\n1e14 to\n1e15'))
V06A_SOLVERS = (('v06a_deck_direct', 'v06a_deck'), ('v06a_dx1.25e-4_direct', 'v06a_dx1.25e-4'))
V06A_LABELS = {'v06a_deck': 'reference settings', 'v06a_dx2.5e-4': 'element size 0.25 mm', 'v06a_dx1.25e-4': 'element size 0.125 mm',
               'v06a_n800': '800 load steps', 'v06a_K1e13': 'interface stiffness 1e13 Pa/m',
               'v06a_K1e15': 'interface stiffness 1e15 Pa/m', 'v06a_deck_direct': 'reference settings, direct solver',
               'v06a_dx1.25e-4_direct': 'element size 0.125 mm, direct solver'}


def v06a_study(C):
    out = []
    for a, b in [p[:2] for p in V06A_PAIRS] + list(V06A_SOLVERS):
        pa, pb = (C.value(x, 'peak_force', '') for x in (a, b))
        change = scalar_pct(pa, pb)
        out.append(study_row((a, b), 'peak_force_change', pa, pb, change, 'scalar_pct', C.acc['resolved_peak_change_pct_max'],
                             position='load line, full width', units='N'))
    return out


def v06a_opening():
    """Opening (m) prescribed at the end of the deck in inputs/."""
    ends = read_yaml(PACKAGE_ROOT / 'inputs' / 'V06a.yaml')['boundary_conditions']['dirichlet']
    return next(b['value']['end'] for b in ends if isinstance(b['value'], dict))


def v06a_beam(C, corrected):
    """Force (N) and opening (mm) of beam theory: elastic up to the critical load, then crack growth."""
    d, E, G = C.par['proposed_dimensions_m'], C.par['E_Pa'], C.par['GIc_J_m2']
    b, h = d['width'], d['arm_thickness']
    _, EI = v06a.beam(E, b, h)
    a = np.linspace(d['initial_crack'], d['span_or_length'], 400)
    a = a + (v06a.root_rotation_chi(E, C.par['nu']) * h if corrected else 0.0)
    force = np.sqrt(G * b * EI) / a
    opening = 1e3 * force * 2 * a ** 3 / (3 * EI)
    keep = opening <= 1e3 * v06a_opening()
    x, y = thin(list(opening[keep]), list(force[keep]), 100)
    return [0.0, *x], [0.0, *y]


def v06a_series(C):
    out = []
    for name, label in (('v06a_deck', '0.5 mm'), ('v06a_dx2.5e-4', '0.25 mm'), ('v06a_dx1.25e-4', '0.125 mm')):
        rows = C.source.series(name, 'probes')
        out.append(('load', label, *thin([float(r['opening_m']) * 1e3 for r in rows], [float(r['P_full_N']) for r in rows], 400)))
    out.append(('load', 'reference: beam theory', *v06a_beam(C, False)))
    out.append(('load', 'reference: beam theory, corrected', *v06a_beam(C, True)))
    rows = [C.row(f'{a}|{b}', 'peak_force_change') for a, b, *_ in V06A_PAIRS]
    xs = range(1, len(rows) + 1)
    out.append(('change', 'change of the peak force', xs, [float(r['error']) for r in rows]))
    limit = C.acc['resolved_peak_change_pct_max']
    out.append(('change', *limit_line(f'limit {limit:g} %', xs, limit)))
    return out


def whole(row):
    return f'{float(row["observed"]):.0f}' + ('' if row['inside'] == 'true' else ' (outside)')


def v06a_values(C):
    acc = C.acc
    body = []
    for run in C.metrics:
        body.append((V06A_LABELS[run], shown(C.row(run, 'initial_compliance')),
                     shown(C.row(run, 'dissipated_energy', 'local_fully_separated')),
                     *(whole(C.row(run, 'process_zone_elements', v)) for v in ('at_peak', 'propagation_min')),
                     sig(C.value(run, 'peak_force', ''), 4)))
    changes = [(label, shown(C.row(f'{a}|{b}', 'peak_force_change'))) for a, b, label, _ in V06A_PAIRS]
    changes += [(f'{V06A_LABELS[b]}: direct solver to iterative solver', shown(C.row(f'{a}|{b}', 'peak_force_change'), 2))
                for a, b in V06A_SOLVERS]
    d = C.par['proposed_dimensions_m']
    outside = [V06A_LABELS[run] for run in C.metrics if any(r['inside'] != 'true' for r in C.results if r['run'] == run)]
    beam = C.metrics['v06a_deck']
    return dict(results=table(('Run', f'Compliance error, % (limit {acc["compliance_error_pct_max"]:g})',
                               f'Energy error, % (limit {acc["work_error_pct_max"]:g})',
                               f'Process zone at the peak, elements (at least {acc["min_process_zone_elements"]})',
                               'Process zone during growth, elements (same limit)', 'Peak force, N'), body),
                changes=table(('Change of', f'Change of the peak force, % (limit {acc["resolved_peak_change_pct_max"]:g})'), changes),
                length=f'{d["span_or_length"] * 1e3:g}', width=f'{d["width"] * 1e3:g}', arm=f'{d["arm_thickness"] * 1e3:g}',
                crack=f'{d["initial_crack"] * 1e3:g}', opening=f'{v06a_opening() * 1e3:g}', G=f'{C.par["GIc_J_m2"]:g}', strength=f'{C.par["sigma_n_Pa"] / 1e6:g}',
                E=f'{C.par["E_Pa"] / 1e9:g}', outside='; '.join(outside), min_zone=acc['min_process_zone_elements'],
                beam_peak=sig(number(pick(beam, 'peak_force', '')['reference']), 4),
                corrected_peak=sig(number(pick(beam, 'peak_force', 'corrected_beam')['reference']), 4))


def v06a_front(C):
    return [r for r in C.results if r['run'] == 'v06a_deck'] + C.study('peak_force_change')


def v06a_claims(C):
    acc, name = C.acc, 'Mode I DCB'
    deck = lambda q, v=None: rows_of([C.row('v06a_deck', q, v)])  # noqa: E731
    pair = lambda i: rows_of([C.row('|'.join(V06A_PAIRS[i][:2]), 'peak_force_change')])  # noqa: E731
    energy = [r for r in C.results if r['quantity'] == 'dissipated_energy']
    lowest, highest = (rows_of([f(energy, key=lambda r: float(r['error']))]) for f in (min, max))
    zone = lambda run, v: [(run, float(C.row(run, 'process_zone_elements', v)['observed']),  # noqa: E731
                            C.row(run, 'process_zone_elements', v))]
    return [(name, 'initial compliance error', r'compliance error (?P<v>[\d.]+) % \(limit (?P<limit>[\d.]+ %)\)',
             deck('initial_compliance'), (acc['compliance_error_pct_max'], '%'), 'each'),
            (name, 'dissipation', r'fully separated points (?P<v>[\d.]+) % \(limit (?P<limit>[\d.]+ %)\)',
             deck('dissipated_energy'), (acc['work_error_pct_max'], '%'), 'each'),
            (name, 'process zone at the peak', r'process zone (?P<v>\d+) elements', zone('v06a_deck', 'at_peak'), None, 'each'),
            (name, 'process zone during propagation', r'at the peak, (?P<v>\d+) during propagation',
             zone('v06a_deck', 'propagation_min'), None, 'each'),
            (name, 'peak force, 0.5 to 0.25 mm', r'0\.5 to 0\.25 mm (?P<v>[\d.]+) %', pair(0), None, 'each'),
            (name, 'peak force, 0.25 to 0.125 mm', r'0\.25 to 0\.125 mm (?P<v>[\d.]+) %', pair(1), None, 'each'),
            (name, 'peak force, 400 to 800 increments', r'400 to 800 increments (?P<v>[\d.]+) %', pair(2), None, 'each'),
            (name, 'peak force, K 1e13 to 1e14', r'K 1e13 to 1e14 (?P<v>[\d.]+) %', pair(3), None, 'each'),
            (name, 'peak force, K 1e14 to 1e15', r'1e14 to 1e15 (?P<v>[\d.]+) %', pair(4), None, 'each'),
            (name, 'peak force change', r'Peak force change \(limit (?P<limit>[\d.]+ %)\)(?P<v>)', [],
             (acc['resolved_peak_change_pct_max'], '%'), 'each'),
            (name, 'smallest dissipation error', r'Dissipation (?P<v>[\d.]+) to', lowest, None, 'each'),
            (name, 'largest dissipation error', r'Dissipation [\d.]+ to (?P<v>[\d.]+) %', highest, None, 'each')]


# V07 -----------------------------------------------------------------------------------------------

def v07_runs(C):
    """[(element size in m, step factor, run)] from the commands of the runs, coarsest first."""
    out = []
    for run in C.metrics:
        m = re.fullmatch(r'v07_h(\d+)(?:c(\d))?', run)
        h, cfl = C.par['h_m'][[4, 2, 1].index(int(m.group(1)))], C.par['cfl'][1 if m.group(2) else 0]
        out.append((h, cfl, run))
    return sorted(out, key=lambda x: (-x[0], -x[1]))


V07_MAIN = (('free_face_arrival', ''), ('free_face_plateau', 'window_mean'))


def v07_reference(C):
    """The one-dimensional estimates from the deck in inputs/."""
    inp = v07.deck_inputs(read_yaml(PACKAGE_ROOT / 'inputs' / 'V07.yaml'))
    return v07.references(**{k: inp[k] for k in ('rho', 'C0', 'S1', 'E', 'nu', 'Y', 'ft', 'V')}, t_f=C.par['flyer_m'],
                          L=C.par['target_m'])


def v07_series(C):
    out, main = [], [(h, run) for h, cfl, run in v07_runs(C) if cfl == max(C.par['cfl'])]
    for h, run in main:
        rows = C.source.series(run, 'probe')
        t = [float(r['velocity_time_s']) * 1e6 for r in rows]
        out.append(('trace', f'{h * 1e6:g} µm', *thin(t, [float(r['v_free_face_m_s']) for r in rows], 500)))
    arrival = C.par['nominal_arrival_s'] * 1e6
    V = C.par['V_m_s']
    end = arrival + v07_reference(C)['plateau_duration'] * 1e6
    out.append(('trace', 'reference: shock arrival and plateau', [0, arrival, arrival, end], [0, 0, V, V]))
    sizes = [h * 1e6 for h, _ in main]
    for (q, variant), label in zip(V07_MAIN, ('shock arrival', 'plateau velocity')):
        rows = [C.row(run, q, variant) for _, run in main]
        out.append(('error', label, sizes, [float(r['error']) for r in rows]))
        limit = float(rows[0]['limit'])
        out.append(('error', *limit_line(f'limit {limit:g} %, {label}', sizes, limit)))
    return out


def v07_values(C):
    body = []
    for h, cfl, run in v07_runs(C):
        plane = C.row(run, 'spall_plane_z')
        body.append((f'{h * 1e6:g}', f'{cfl:g}', *(shown(C.row(run, q, v)) for q, v in V07_MAIN),
                     sig(float(plane['observed']) * 1e3, 4), shown(plane, 2),
                     sig(C.value(run, 'pullback_velocity', ''), 3)))
    drops = [float(r['error']) for r in C.results if r['quantity'] == 'damage_decrease']
    half, full = v07_step_change(C)
    acc, ref = C.acc, pick(next(iter(C.metrics.values())), 'pullback_velocity', '')
    return dict(results=table(('Element size, µm', 'Step factor', f'Shock arrival error, % (limit {acc["arrival_error_pct_max"]:g})',
                               f'Plateau velocity error, % (limit {acc["plateau_error_pct_max"]:g})', 'Spall plane, mm',
                               f'Spall plane error, element sizes (limit {acc["plane_error_in_h_max"]:g})',
                               'Pullback velocity, m/s (no limit)'), body),
                V=f'{C.par["V_m_s"]:g}', flyer=f'{C.par["flyer_m"] * 1e3:g}', target=f'{C.par["target_m"] * 1e3:g}',
                arrival=sig(C.par['nominal_arrival_s'] * 1e6, 4), plane=f'{C.par["plane_z_m"] * 1e3:g}',
                drop=sig(max(drops)), drop_limit=f'{acc["damage_decrease_max"]:g}',
                step=sig(abs(scalar_pct(half, full)), 1), pullback=sig(number(ref['reference']), 3))


def v07_step_change(C):
    a, b = (C.value(run, 'free_face_arrival') for run in ('v07_h4c3', 'v07_h4'))
    return a, b


def v07_claims(C):
    name, acc = 'Plate-impact spall', C.acc
    main = [run for _, cfl, run in v07_runs(C) if cfl == max(C.par['cfl'])]
    plane = [(run, float(C.row(run, 'spall_plane_z')['observed']) * 1e3, C.row(run, 'spall_plane_z')) for run in C.metrics]
    exact = [(f'{run} {q}', C.value(run, q, key='error'), None) for run in C.metrics
             for q in ('lumped_mass_total', 'initial_kinetic_energy')]
    return [(name, 'shock arrival error', r'arrival error (?P<v>[\d., ]+) % \(limit (?P<limit>[\d.]+ %)\)',
             rows_of(C.row(r, 'free_face_arrival') for r in main), (acc['arrival_error_pct_max'], '%'), 'each'),
            (name, 'plateau velocity error', r'plateau velocity error (?P<v>[\d., ]+) % \(limit (?P<limit>[\d.]+ %)\)',
             rows_of(C.row(r, 'free_face_plateau') for r in main), (acc['plateau_error_pct_max'], '%'), 'each'),
            (name, 'spall plane, mm', r'spall plane at (?P<v>[\d.]+) mm \(limit (?P<limit>[^)]+)\)', plane[:1],
             (acc['plane_error_in_h_max'], 'element sizes'), 'each'),
            (name, 'damage decrease', r'damage never decreases(?P<v>)', damage_rows(C), None, 'zero'),
            (name, 'mass and initial kinetic energy (no limit)', r'kinetic energy exact to (?P<v>\de-\d+)', exact, None, 'most'),
            (name, 'arrival change with half the step, % (no limit)', r'changes arrival by (?P<v>[\d.]+) %',
             [('v07_h4c3|v07_h4', scalar_pct(*v07_step_change(C)), None)], None, 'each')]


# V08 -----------------------------------------------------------------------------------------------

def v08_pairs(C):
    """[(seed, run with subcycling, run without)]."""
    return [(int(re.search(r'_s(\d+)$', run).group(1)), f'{run}_sub', run) for run in C.metrics if not run.endswith('_sub')]


V08_LARGEST = 'largest over the five probes'


def v08_velocity(C, a, b):
    """[(position, NRMSE in %)] of a pair before the first erosion, from the probe series (v08.compare_runs)."""
    dirs = [C.source.run_dir(x) for x in (a, b)]
    infos = [json.loads((d / v08.PROBE_INFO).read_text()) for d in dirs]
    bad = v08._pair_problems(*infos, *(read_yaml(d / 'resolved.yaml') for d in dirs))
    if bad:
        raise ValueError(f'{a} and {b} are not a matched pair: ' + '; '.join(bad))
    pa, pb = (v08.read_probes(d / 'series_probe.csv') for d in dirs)
    ends = [p['time_s'][-1] for p in (pa, pb)] + [float(p['time_s'][p['n_eroded'] > 0].min(initial=math.inf)) for p in (pa, pb)]
    errors = [v08.nrmse(ta, va, tb, vb, min(ends))
              for (ta, va, _), (tb, vb, _) in zip(v08.probe_records(pa), v08.probe_records(pb))]
    return [(f'outer probe {k}', e) for k, e in enumerate(errors)] + [(V08_LARGEST, max(errors))]


def v08_study(C):
    out, acc = [], C.acc
    for _, a, b in v08_pairs(C):
        for position, e in v08_velocity(C, a, b):
            out.append(study_row((a, b), 'probe_velocity_nrmse', e, 0.0, e, 'nrmse_pct', acc['probe_NRMSE_pct_max'],
                                 variant='before_first_erosion', position=position, units='%'))
        for quantity, source, limit, units in (
                ('onset_time_change', 'damage_onset_time', acc['onset_time_change_pct_max'], 's'),
                ('damage_energy_change', 'crack_energy', acc['each_damage_energy_change_pct_max'], 'J')):
            for damage in v08.FIELDS:
                x, y = (C.value(run, source, damage) for run in (a, b))
                out.append(study_row((a, b), quantity, x, y, scalar_pct(x, y), 'scalar_pct', limit, variant=damage, units=units))
    return out


V08_JUDGED = (('probe_velocity_nrmse', 'before_first_erosion', 'velocity'), ('onset_time_change', 'spall', 'onset time, spall'),
              ('onset_time_change', 'shear', 'onset time, shear'), ('damage_energy_change', 'spall', 'energy, spall'),
              ('damage_energy_change', 'shear', 'energy, shear'))


def v08_judged(C, quantity, variant):
    position = V08_LARGEST if quantity == 'probe_velocity_nrmse' else None
    return [C.row(f'{a}|{b}', quantity, variant, position) for _, a, b in v08_pairs(C)]


def v08_series(C):
    out, (seed, a, b) = [], v08_pairs(C)[0]
    for run, label in ((b, 'without subcycling'), (a, 'with subcycling')):
        t, v, _ = v08.probe_records(v08.read_probes(C.source.run_dir(run) / 'series_probe.csv'))[-1]
        out.append(('trace', label, *thin(list(t * 1e6), list(v), 450)))
    seeds = range(1, len(v08_pairs(C)) + 1)
    for q, variant, label in V08_JUDGED:
        rows = v08_judged(C, q, variant)
        out.append(('share', label, seeds, [100 * float(r['error']) / float(r['limit']) for r in rows]))
    out.append(('share', *limit_line('limit', seeds, 100.0)))
    return out


def v08_ratio(C, quantity):
    return [(f'{a}|{b}', 100 * C.value(a, quantity) / C.value(b, quantity), None) for _, a, b in v08_pairs(C)]


def v08_mean(C, damage):
    rows = v08_judged(C, 'damage_energy_change', damage)
    change = [100 * (float(r['observed']) - float(r['reference'])) / float(r['reference']) for r in rows]
    return [('mean of the pairs', sum(change) / len(change), None)]


def v08_values(C):
    steps, sweeps = v08_ratio(C, 'accepted_steps'), v08_ratio(C, 'damage_sweeps')
    body = [(seed, *(shown(v08_judged(C, q, v)[i], 2) for q, v, _ in V08_JUDGED), sig(steps[i][1], 2), sig(sweeps[i][1], 3))
            for i, (seed, _, _) in enumerate(v08_pairs(C))]
    limits = [float(v08_judged(C, q, v)[0]['limit']) for q, v, _ in V08_JUDGED]
    drops = [float(r['error']) for r in C.results if r['quantity'] == 'damage_decrease']
    out = [r for r in C.results if r['inside'] != 'true']
    par = C.par
    return dict(results=table(('Seed', *(f'{label[0].upper() + label[1:]}, % (limit {x:g})' for (_, _, label), x in zip(V08_JUDGED, limits)),
                               'Steps, % of the reference run', 'Damage sweeps, % of the reference run'), body),
                pairs=len(body), inner=f'{par["radii_m"][0] * 1e3:g}', outer=f'{par["radii_m"][1] * 1e3:g}',
                p1=f'{par["pressure_Pa"][0] / 1e9:g}', p2=f'{par["pressure_Pa"][1] / 1e9:g}', h=f'{par["production_h_m"] * 1e6:g}',
                mean_spall=f'{v08_mean(C, "spall")[0][1]:+.2f}', mean_shear=f'{v08_mean(C, "shear")[0][1]:+.2f}',
                drop=sig(max(drops)), drop_limit=f'{C.acc["damage_decrease_max"]:g}', first=v08_pairs(C)[0][0],
                count='No judged row is outside its limit.' if not out else f'{len(out)} judged rows are outside their limit.')


def v08_claims(C):
    name, acc = 'Damage subcycling', C.acc
    top = lambda q, v: rows_of([max(v08_judged(C, q, v), key=lambda r: float(r['error']))])  # noqa: E731
    steps, sweeps = v08_ratio(C, 'accepted_steps'), v08_ratio(C, 'damage_sweeps')
    ends = lambda x: [min(x, key=lambda r: r[1]), max(x, key=lambda r: r[1])]  # noqa: E731
    two = r'(?P<v>[\d.]+ to [\d.]+) %'
    return [(name, 'probe velocity NRMSE', r'NRMSE (?P<v>[\d.]+) % \(limit (?P<limit>[\d.]+ %)\)',
             top('probe_velocity_nrmse', 'before_first_erosion'), (acc['probe_NRMSE_pct_max'], '%'), 'each'),
            (name, 'spall onset change', r'onset change below (?P<v>[\d.]+) % \(spall\)', top('onset_time_change', 'spall'), None, 'most'),
            (name, 'shear onset change', r'and (?P<v>[\d.]+) % \(shear\) \(limit (?P<limit>[\d.]+ %)\); damage energy',
             top('onset_time_change', 'shear'), (acc['onset_time_change_pct_max'], '%'), 'each'),
            (name, 'spall energy change', r'damage energy change (?P<v>[\d.]+) % \(spall\)', top('damage_energy_change', 'spall'), None, 'each'),
            (name, 'shear energy change', r'damage energy change [\d.]+ % \(spall\) and (?P<v>[\d.]+) % \(shear\) \(limit (?P<limit>[\d.]+ %)\)',
             top('damage_energy_change', 'shear'), (acc['each_damage_energy_change_pct_max'], '%'), 'each'),
            (name, 'mean energy changes', r'Mean energy change (?P<v>[-+\d. ]+and [-+\d.]+) %', v08_mean(C, 'spall') + v08_mean(C, 'shear'),
             None, 'each'),
            (name, 'damage decrease', r'damage never decreases \(limit (?P<limit>[\de-]+)\)(?P<v>)', damage_rows(C),
             None, 'zero'),
            (name, 'steps', rf'Steps {two}', ends(steps), None, 'each'),
            (name, 'damage sweeps', rf'damage sweeps {two}', ends(sweeps), None, 'each')]


# Cases ---------------------------------------------------------------------------------------------

SHARE = 'error, % of the limit'
CASES = {
    'N01': Case('Thick plate under pressure', 'Bending and surface stress in solid elements', 'NAFEMS target, from a vendor copy',
                n01_study, n01_series,
                {'figure.png': [
                    ('error', dict(title='Error of the stress at point D', xlabel='refinement level', ylabel='error, %', logx=True,
                                   logy=True, xticks=level_ticks((1, 2, 4, 8, 16, 32)), legend='upper right', ylim=(0.4, 100))),
                    ('stress', dict(title='Stress at point D', xlabel='refinement level', ylabel='stress, MPa', logx=True,
                                    xticks=level_ticks((1, 2, 4, 8, 16, 32))))]},
                n01_values, n01_front, n01_claims, ('finest_pair_change',), 'poster_n01.png'),
    'N03': Case('Transient heat conduction', 'Time integration of heat conduction', 'Exact series solution of a NAFEMS problem',
                n03_study, n03_series,
                {'figure.png': [
                    ('history', dict(title='Temperature at the target point', xlabel='time, s', ylabel='temperature, °C')),
                    ('error', dict(title='Error at the target time', xlabel='refinement level', ylabel='error, K', logx=True, logy=True,
                                   xticks=level_ticks((1, 2, 4, 8))))]},
                n03_values, n03_front, n03_claims, ('finest_pair_abs_change',), 'poster_n03.png'),
    'N04_pilot': Case('Plastic loading and reversal of one element', 'Plasticity with hardening, unloading and reversal',
                      'Exact solution', lambda C: [], n04_series,
                      {'figure.png': [
                          ('path', dict(title='Stress against strain', xlabel='axial strain, %', ylabel='axial stress, MPa',
                                        points=('solver, turning points',), legend='upper left')),
                          ('error', dict(title='Error at the turning points', xlabel='turning point', ylabel='error divided by the limit',
                                         logy=True, xticks=level_ticks((1, 2, 3)), points=('stress', 'plastic strain'),
                                         legend='center right'))]},
                      n04_values, lambda C: C.results, n04_claims, (), 'poster_n04.png'),
    'V01': Case('Thick cylinder under inner pressure', 'Order of convergence in displacement and energy', 'Exact solution (Lamé)',
                v01_study, v01_series,
                {'figure.png': [
                    ('hoop', dict(title='Hoop stress at the bore', xlabel='refinement level', ylabel='error, %', logx=True, logy=True,
                                  xticks=level_ticks((1, 2, 4, 8)), legend='lower left')),
                    ('L2', dict(title='Displacement, L2 norm', xlabel='refinement level', ylabel='relative error', logx=True, logy=True,
                                xticks=level_ticks((1, 2, 4, 8)), legend=None)),
                    ('energy', dict(title='Energy norm', xlabel='refinement level', ylabel='relative error', logx=True, logy=True,
                                    xticks=level_ticks((1, 2, 4, 8)), legend=None))],
                 'figure_orders.png': [
                     ('L2 order', dict(title='Order in the displacement', xlabel='levels', ylabel='observed order',
                                       xticks={1: '1 to 2', 2: '2 to 4', 3: '4 to 8'}, ylim=(0, 3.4), legend='lower left')),
                     ('energy order', dict(title='Order in the energy norm', xlabel='levels', ylabel='observed order',
                                           xticks={1: '1 to 2', 2: '2 to 4', 3: '4 to 8'}, ylim=(0, 3.4), legend='upper left'))]},
                v01_values, v01_front, v01_claims, ('displacement_L2_order', 'energy_norm_order'), 'poster_v01.png'),
    'V03': Case('Elastic pulse in a bar', 'Explicit time stepping of a wave and its reflection', 'Exact solution',
                lambda C: [], v03_series,
                {'figure.png': [
                    ('trace', dict(title='Velocity of the free end', xlabel='time, µs', ylabel='velocity, m/s', width=1.15,
                                   xlim=(120, 260))),
                    ('share', dict(title='Judged errors', xlabel='refinement level', ylabel=SHARE, logx=True, logy=True,
                                   xticks=level_ticks((1, 2, 4, 8)), legend='lower left', ylim=(0.0005, 200)))]},
                v03_values, lambda C: C.results, v03_claims, (), 'poster_v03.png'),
    'V06a': Case('Peeling of two bonded beams', 'Cohesive crack growth in opening', 'Beam theory and energy balance',
                 v06a_study, v06a_series,
                 {'figure.png': [
                     ('load', dict(title='Force against opening, three element sizes', xlabel='opening, mm', ylabel='force, N', width=1.25)),
                     ('change', dict(title='Change of the peak force', xlabel='', ylabel='change, %', logy=True,
                                     xticks={i + 1: p[3] for i, p in enumerate(V06A_PAIRS)}, ticksize=8.5, ylim=(0.003, 40),
                                     points=('change of the peak force',), legend='upper right'))]},
                 v06a_values, v06a_front, v06a_claims, ('peak_force_change',), None),
    'V07': Case('Plate impact with spall', 'Shock arrival, plateau and place of the spall plane', 'One-dimensional shock estimates',
                lambda C: [], v07_series,
                {'figure.png': [
                    ('trace', dict(title='Velocity of the free face, three element sizes', xlabel='time, µs', ylabel='velocity, m/s', width=1.25,
                                   legend='lower right')),
                    ('error', dict(title='Judged errors', xlabel='element size, µm', ylabel='error, %', ylim=(0, 9),
                                   xticks=level_ticks((1, 2, 4)), legend='upper right'))]},
                v07_values, lambda C: C.results, v07_claims, (), 'poster_v07.png'),
    'V08': Case('Expanding ring with damage, with and without subcycling', 'Damage subcycling gives the result of the plain run',
                'Same run without subcycling', v08_study, v08_series,
                {'figure.png': [
                    ('trace', dict(title='Radial velocity of one outer point, one pair', xlabel='time, µs', ylabel='velocity, m/s', width=1.15)),
                    ('share', dict(title='Difference of the five pairs', xlabel='pair', ylabel='difference, % of the limit',
                                   xticks=level_ticks(range(1, 6)), points=tuple(x[2] for x in V08_JUDGED), ylim=(-5, 108),
                                   legend='center right'))]},
                v08_values, lambda C: C.results, v08_claims, (), 'poster_v08.png',
                lambda name: name.startswith('v08_h10_'))}
