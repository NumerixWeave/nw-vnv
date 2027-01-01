"""Compare the full-width peak load of two V06b runs (two element sizes, two increment counts or two
interface stiffnesses). The second run is the reference, normally the finer or more resolved one.
With --viscosity the runs differ only in Cohesive.eta_visc (driver option --eta-visc) and the
rows are the dissipation over the fully separated points extrapolated to zero viscosity
(vvlib.v06b.compare_viscosity); the second run is then the one whose viscous share is reported.
Prints the rows; --out writes them as CSV in the metrics layout (status NOT_RUN). No decision is set.

Examples:
  python tools/compare_v06b.py runs/V06b/cpu-A runs/V06b/cpu-B --out runs/V06b/compare_A_B.csv
  python tools/compare_v06b.py runs/V06b/cpu-eta2 runs/V06b/cpu-eta1 --viscosity
"""
import argparse
import csv
from pathlib import Path

from vvlib import report, v06b
from vvlib.common import case_path, load_case


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('run_a', type=Path)
    P.add_argument('run_b', type=Path, help='reference run')
    P.add_argument('--out', type=Path, default=None, help='CSV file to write (not inside either run folder)')
    P.add_argument('--allow-partial', action='store_true', help='accept runs that stopped before the total time')
    P.add_argument('--viscosity', action='store_true', help='dissipation extrapolated to zero eta_visc')
    a = P.parse_args(argv)
    spec_file = case_path('V06b')
    how = v06b.compare_viscosity if a.viscosity else v06b.compare_peaks
    rows = how(a.run_a, a.run_b, load_case(spec_file), allow_partial=a.allow_partial)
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
                out.update(case_id='V06b', run_id=f'{a.run_a.name}|{a.run_b.name}', status=report.STATUS)
                w.writerow(out)
        print('status NOT_RUN; file:', a.out)


if __name__ == '__main__':
    main()
