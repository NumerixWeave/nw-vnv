"""Compare the full-width peak force of two V06a runs (two element sizes, two increment counts or two
interface stiffnesses). The second run is the reference, normally the finer or more resolved one.
Prints the rows; --out writes them as CSV in the metrics layout (status NOT_RUN). No decision is set.

Example: python tools/compare_v06a.py runs/V06a/cpu-A runs/V06a/cpu-B --out runs/V06a/compare_A_B.csv
"""
import argparse
import csv
from pathlib import Path

from vvlib import report, v06a
from vvlib.common import case_path, load_case


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('run_a', type=Path)
    P.add_argument('run_b', type=Path, help='reference run')
    P.add_argument('--out', type=Path, default=None, help='CSV file to write (not inside either run folder)')
    P.add_argument('--allow-partial', action='store_true', help='accept runs that stopped before the total time')
    a = P.parse_args(argv)
    spec_file = case_path('V06a')
    rows = v06a.compare_peaks(a.run_a, a.run_b, load_case(spec_file), allow_partial=a.allow_partial)
    for r in rows:
        print(f"{r['quantity']}: observed {r['observed']} reference {r['reference']} error {r['error']} "
              f"threshold {r['threshold']} within {r['within_limit']}")
        print(f"  {r['variant']}; {r['note']}")
    if a.out is not None:
        for run in (a.run_a, a.run_b):
            if a.out.resolve().parent == run.resolve():
                P.error('write the comparison outside the run folders')
        cols = report.template_columns() + ['within_limit', 'note']
        with open(a.out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in rows:
                out = {k: '' for k in cols}
                out.update({k: report._cell(v) for k, v in r.items() if k in cols})
                out.update(case_id='V06a', run_id=f'{a.run_a.name}|{a.run_b.name}', status=report.STATUS)
                w.writerow(out)
        print('status NOT_RUN; file:', a.out)


if __name__ == '__main__':
    main()
