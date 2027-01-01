"""Compare matched V08 runs: each pair is a test run and its reference (the second of the pair,
normally the time-refined or the unsubcycled run on the same mesh, seed and output schedule).

For every pair the probe velocity NRMSE (before the first erosion in either run, and over the
whole record), the damage onset time change and crack energy change of each field and the
damage decrease are judged against the proposed limits of cases/V08.yaml, and the cost is split
into the accepted-step ratio and the per-step wall ratio. With two or more pairs (the case asks
for at least five paired seeds) the smallest, mean and largest of each judged row over the pairs
are printed as well. --out writes every row as CSV in the metrics layout (status NOT_RUN). No
decision is set.

Example: python tools/compare_v08.py runs/V08/cuda-subcycled-A runs/V08/cuda-3d-B --out runs/V08/pair_AB.csv
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vvlib import report, v08  # noqa: E402
from vvlib.common import case_path, load_case  # noqa: E402

MIN_PAIRS = 5


def _fmt(v):
    return '-' if v is None else f'{v:.6g}' if isinstance(v, float) else str(v)


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('runs', type=Path, nargs='+', help='run folders in pairs: test reference [test reference ...]')
    P.add_argument('--out', type=Path, default=None, help='CSV file to write (not inside a run folder)')
    P.add_argument('--allow-partial', action='store_true', help='accept runs that stopped before the total time')
    a = P.parse_args(argv)
    if len(a.runs) % 2:
        P.error('give the run folders in pairs')
    spec = load_case(case_path('V08'))
    pairs = list(zip(a.runs[::2], a.runs[1::2]))
    all_rows, judged = [], defaultdict(list)
    for ra, rb in pairs:
        try:
            rows = v08.compare_runs(ra, rb, spec, allow_partial=a.allow_partial)
        except (FileNotFoundError, ValueError) as e:
            P.error(f'{ra.name} / {rb.name}: {e}')
        print(f'{ra.name} against {rb.name}')
        for r in rows:
            print(f'  {r["quantity"]:24s} {r["variant"] or "":22s} {r["position"] or "":30s} obs {_fmt(r["observed"]):>12s} '
                  f'ref {_fmt(r["reference"]):>12s} err {_fmt(r["error"]):>10s} lim {_fmt(r["threshold"]):>8s} '
                  f'within {_fmt(r["within_limit"])}')
            if r['note'].startswith('blocked'):
                print(f'    {r["note"]}')
            if r['threshold'] is not None and r['error'] is not None:
                judged[(r['quantity'], r['variant'], r['position'])].append(r['error'])
            all_rows.append((f'{ra.name}|{rb.name}', r))
    if len(pairs) > 1:
        print(f'over {len(pairs)} pairs: quantity, variant, position, smallest, mean, largest error')
        for (q, var, pos), errs in judged.items():
            print(f'  {q:24s} {var:22s} {pos:30s} {min(errs):.6g} {sum(errs) / len(errs):.6g} {max(errs):.6g} '
                  f'({len(errs)} pairs)')
    if len(pairs) < MIN_PAIRS:
        print(f'note: {len(pairs)} pair(s); the case asks for at least {MIN_PAIRS} paired seeds for distributional '
              f'comparisons')
    if a.out is not None:
        for run in a.runs:
            if a.out.resolve().parent == run.resolve():
                P.error('write the comparison outside the run folders')
        cols = report.template_columns() + ['within_limit', 'note']
        with open(a.out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for run_id, r in all_rows:
                out = {k: '' for k in cols}
                out.update({k: report._cell(v) for k, v in r.items() if k in cols})
                out.update(case_id='V08', run_id=run_id, status=report.STATUS)
                w.writerow(out)
        print('status NOT_RUN; file:', a.out)


if __name__ == '__main__':
    main()
