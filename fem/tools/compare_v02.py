"""Set V02 runs side by side: the kappa and mesh trends of the torsion limits (neo-Hookean branch),
or the tangent, rotation-increment and mesh trends of the plastic branch. Give runs of one branch.

Neo-Hookean: for every run folder (written by tools/run_v02.py) the extractor gives the torque and
axial-force errors at theta = +1 rad against the incompressible limits, the radial change at
mid-length and the best finite-difference tangent error. Rows are sorted by element, kappa / mu,
steps per leg and level. Within a group of runs that differ only in the level, change_* columns
hold the change of each error from the next coarser level (percentage points); within a group that
differs only in kappa / mu, kappa_change_* the change from the next smaller kappa / mu. The case
asks to judge the limits only once both trends show the compressibility and locking parts to be
bounded.

Plastic: torque at theta = +1, 0 and -1 rad, its departure from the small-strain model at
theta = +1 rad, total Newton iterations and the best finite-difference error, sorted by element,
tangent, steps per leg and level. spl_change_* is the change of each torque from the run with the
next smaller number of steps per leg and otherwise the same variant (the objectivity check of the
case: the response should settle as the rotation increment is refined); change_* the change from
the next coarser level. Runs that differ only in the tangent should reach the same torques with
different Newton iteration counts. solver_id is the start of the sha256 of the run's
solver.mechanical block in resolved.yaml; a warning is printed when runs that share element,
level and steps per leg but differ in the tangent were run with different solver settings.

This tool makes no decision. --out writes the table as CSV.

Example: python tools/compare_v02.py runs/V02/cuda-A runs/V02/cuda-B runs/V02/cuda-C --out /tmp/v02_trend.csv
"""
import argparse
import csv
import json
from pathlib import Path

from vvlib import io, report, v02
from vvlib.common import case_path, load_case

ERRORS = ('torque_err_pct', 'axial_err_pct')
TORQUES = ('torque_p1_Nm', 'torque_0_Nm', 'torque_m1_Nm')


def _neighbour(r, key, others):
    lower = [o for o in others if o[key] is not None and r[key] is not None and o[key] < r[key]]
    return max(lower, key=lambda o: o[key]) if lower else None


def _diff(a, b, key):
    return None if b is None or a[key] is None or b[key] is None else a[key] - b[key]


def add_plastic_changes(rows):
    """Add spl_change_<torque> (against the next smaller steps per leg with the same element, level
    and tangent) and change_<torque> (against the next coarser level with the same element,
    tangent and steps per leg) to plastic rows of v02.trend_table, in place."""
    for r in rows:
        same_mesh = [o for o in rows if o is not r and (o['element'], o['level'], o['tangent'])
                     == (r['element'], r['level'], r['tangent'])]
        same_steps = [o for o in rows if o is not r and (o['element'], o['tangent'], o['steps_per_leg'])
                      == (r['element'], r['tangent'], r['steps_per_leg'])]
        fewer = _neighbour(r, 'steps_per_leg', same_mesh)
        coarser = _neighbour(r, 'level', same_steps)
        for q in TORQUES:
            r['spl_change_' + q] = _diff(r, fewer, q)
            r['change_' + q] = _diff(r, coarser, q)
    return rows


def add_changes(rows):
    """Add change_<error> (against the next coarser level with the same element, kappa / mu and
    steps per leg) and kappa_change_<error> (against the next smaller kappa / mu with the same
    element, level and steps per leg) to the rows of v02.trend_table, in place. Plastic rows get
    add_plastic_changes instead."""
    if rows and rows[0].get('branch') == 'plastic':
        return add_plastic_changes(rows)

    def neighbour(r, key, others):
        lower = [o for o in others if o[key] is not None and r[key] is not None and o[key] < r[key]]
        return max(lower, key=lambda o: o[key]) if lower else None

    for r in rows:
        same_mesh_group = [o for o in rows if o is not r and (o['element'], o['kappa_over_mu'], o['steps_per_leg'])
                           == (r['element'], r['kappa_over_mu'], r['steps_per_leg'])]
        same_kappa_group = [o for o in rows if o is not r and (o['element'], o['level'], o['steps_per_leg'])
                            == (r['element'], r['level'], r['steps_per_leg'])]
        coarser = neighbour(r, 'level', same_mesh_group)
        softer = neighbour(r, 'kappa_over_mu', same_kappa_group)
        for e in ERRORS:
            r['change_' + e] = (None if coarser is None or r[e] is None or coarser[e] is None
                                else r[e] - coarser[e])
            r['kappa_change_' + e] = (None if softer is None or r[e] is None or softer[e] is None
                                      else r[e] - softer[e])
    return rows


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('runs', type=Path, nargs='+')
    P.add_argument('--out', type=Path, default=None)
    P.add_argument('--allow-partial', action='store_true')
    a = P.parse_args(argv)
    spec = load_case(case_path('V02'))
    runs = []
    for run in a.runs:
        ext = v02.extract(run, spec, allow_partial=a.allow_partial)
        info = json.loads((run / 'run_info.json').read_text())
        mech = (io.read_yaml(run / 'resolved.yaml').get('solver') or {}).get('mechanical')
        if mech is not None:
            info['mechanical_solver_sha256'] = v02.solver_digest(mech)
        runs.append((run.name, ext, info))
        for w in ext['warnings']:
            print(f'warning ({run.name}): {w}')
    rows = add_changes(v02.trend_table(runs))
    for w in v02.solver_mismatches(rows):
        print(f'warning: {w}')
    cols = list(rows[0])
    for r in [dict(zip(cols, cols))] + rows:
        print('  '.join(f'{r[c]:.4g}' if isinstance(r[c], float) else str(r[c]) for c in cols))
    if a.out is not None:
        with open(a.out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow({k: report._cell(v) for k, v in r.items()})
        print('status NOT_RUN; file:', a.out)


if __name__ == '__main__':
    main()
