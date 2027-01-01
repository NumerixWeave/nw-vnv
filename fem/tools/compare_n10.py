"""Set N10 runs side by side for the mesh, load-step and material trends of the tip displacement.

For every run folder (written by tools/run_n10.py) the extractor gives the tip displacement at
Pz = 3000 and its errors against the Abaqus B32 beam result, and the error of the first step
against the Castigliano deflection. Rows are sorted by element, material, section divisions,
load steps and arc divisions. change_vector_err_pct holds the change of the vector error from the
next coarser arc mesh with everything else equal (percentage points); material_gap_mm the length
of the difference of the tip displacements of the svk and neo_hookean runs with the same mesh and
steps, a bound on the constitutive part of the solid-against-beam difference. The case asks to
compare with the beam only once these parts are bounded; this tool makes no decision. --out
writes the table as CSV.

Example: python tools/compare_n10.py runs/N10/cuda-A runs/N10/cuda-B --out /tmp/n10_trend.csv
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from vvlib import n10, report
from vvlib.common import case_path, load_case


def _vec(r):
    u = [r.get(f'u{k}_mm') for k in 'xyz']
    return None if any(v is None for v in u) else np.array(u, dtype=float)


def add_changes(rows):
    """Add change_vector_err_pct and material_gap_mm to the rows of n10.trend_table, in place."""
    for r in rows:
        same = [o for o in rows if o is not r and (o['element'], o['material'], o['n_sec'], o['n_steps'])
                == (r['element'], r['material'], r['n_sec'], r['n_steps'])]
        coarser = [o for o in same if o['n_arc'] is not None and r['n_arc'] is not None and o['n_arc'] < r['n_arc']]
        c = max(coarser, key=lambda o: o['n_arc']) if coarser else None
        r['change_vector_err_pct'] = (None if c is None or r['vector_err_pct'] is None or c['vector_err_pct'] is None
                                      else r['vector_err_pct'] - c['vector_err_pct'])
        other = [o for o in rows if o is not r and o['material'] != r['material']
                 and (o['element'], o['n_arc'], o['n_sec'], o['n_steps'])
                 == (r['element'], r['n_arc'], r['n_sec'], r['n_steps'])]
        u, v = _vec(r), _vec(other[0]) if other else None
        r['material_gap_mm'] = None if u is None or v is None else float(np.linalg.norm(u - v))
    return rows


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('runs', type=Path, nargs='+')
    P.add_argument('--out', type=Path, default=None)
    P.add_argument('--allow-partial', action='store_true')
    a = P.parse_args(argv)
    spec = load_case(case_path('N10'))
    runs = []
    for run in a.runs:
        ext = n10.extract(run, spec, allow_partial=a.allow_partial)
        info = json.loads((run / 'run_info.json').read_text())
        runs.append((run.name, ext, info))
        for w in ext['warnings']:
            print(f'warning ({run.name}): {w}')
    rows = add_changes(n10.trend_table(runs))
    cols = list(rows[0])
    for r in [dict(zip(cols, cols))] + rows:
        print('  '.join(f'{r[c]:.5g}' if isinstance(r[c], float) else str(r[c]) for c in cols))
    if a.out is not None:
        with open(a.out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow({k: report._cell(v) for k, v in r.items()})
        print('status NOT_RUN; file:', a.out)


if __name__ == '__main__':
    main()
