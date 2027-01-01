"""Extract the observables of one pilot run, compare them with the references and write
metrics.csv, series_<name>.csv and manifest.json into the run folder. Status stays NOT_RUN; a
reviewer decides.

The mesh is the file named in the run's resolved.yaml. When that file is not present on this
machine, give it with --mesh PATH; without it the run is refused. A run folder whose
manifest.json carries a status other than NOT_RUN is refused before any file is written.

V05 only: --contour PATH names a measured contour file (format in tools/vvlib/v05.py) in place of the
case parameter reference_profile; without either the comparison rows are blocked (data hold).

Example: python tools/evaluate.py N03 runs/N03/cpu-20261214T144831756862Z
"""
import argparse
from pathlib import Path

from vvlib import (n01, n02, n03, n04_pilot, n05, n06, n08, n10, report, v01, v02, v03, v04, v05, v06a, v06b, v06c,
    v07, v08)
from vvlib.common import case_path, load_case, mesh_path
from vvlib.io import read_yaml

CASES = {'N03': n03, 'V01': v01, 'N01': n01, 'N02': n02, 'N04_pilot': n04_pilot, 'N05': n05, 'N06': n06, 'N08': n08,
         'N10': n10, 'V03': v03, 'V04': v04, 'V05': v05, 'V07': v07, 'V06a': v06a, 'V06b': v06b, 'V06c': v06c,
         'V02': v02, 'V08': v08}
# Cases whose extractor reads an authority curve given with --reference-curve.
REFERENCE_CURVE_CASES = ('N08',)


def _fmt(v):
    if v is None:
        return '-'
    if isinstance(v, bool):
        return 'yes' if v else 'no'
    if isinstance(v, float):
        return f'{v:.6g}'
    if isinstance(v, list):
        return '[' + ', '.join(f'{x:.4g}' for x in v) + ']'
    return str(v)


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('case', choices=sorted(CASES))
    P.add_argument('run_dir', type=Path)
    P.add_argument('--mesh', type=Path, default=None,
                   help='mesh file to read when the file named in resolved.yaml is not present')
    P.add_argument('--all-rows', action='store_true', help='also print per-step history rows')
    P.add_argument('--reference-curve', type=Path, default=None,
                   help='authority curve CSV (N08 only: punch_displacement_m, reaction_normalized)')
    P.add_argument('--contour', type=Path, default=None, help='V05: measured contour file (z_mm, r_mm)')
    a = P.parse_args(argv)
    if a.contour is not None and a.case != 'V05':
        P.error('--contour applies to V05 only')
    module = CASES[a.case]
    spec_file = case_path(a.case)
    try:
        report.check_not_reviewed(a.run_dir)
        mesh, _ = mesh_path(a.run_dir, read_yaml(a.run_dir / 'resolved.yaml'), a.mesh)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        P.error(str(e))
    extra = {}
    if a.contour is not None:
        extra['contour'] = a.contour
    if a.reference_curve is not None:
        if a.case not in REFERENCE_CURVE_CASES:
            P.error(f'--reference-curve applies to {", ".join(REFERENCE_CURVE_CASES)} only')
        extra['reference_curve'] = a.reference_curve
    out = module.extract(a.run_dir, load_case(spec_file), mesh_file=a.mesh, **extra)
    rows = out['metrics']
    report.write_metrics(a.run_dir, out['case_id'], a.run_dir.name, rows)
    series = report.write_series(a.run_dir, out['series'])
    report.write_manifest(a.run_dir, out['case_id'], a.case, out, spec_file, mesh)
    shown = [r for r in rows if a.all_rows or r.get('variant') != 'history']
    head = ('quantity', 'variant', 'time_s', 'observed', 'reference', 'error', 'threshold', 'within')
    table = [head] + [(r['quantity'], r.get('variant') or '', _fmt(r.get('time_s')), _fmt(r['observed']),
                       _fmt(r['reference']), _fmt(r['error']), _fmt(r['threshold']), _fmt(r['within_limit']))
                      for r in shown]
    widths = [max(len(str(t[i])) for t in table) for i in range(len(head))]
    for t in table:
        print('  '.join(str(c).ljust(w) for c, w in zip(t, widths)))
    hidden = len(rows) - len(shown)
    if hidden:
        print(f'{hidden} history rows written to metrics.csv only (use --all-rows to print)')
    for r in shown:
        if r['note'].startswith('blocked'):
            print(f'{r["quantity"]} ({r.get("variant") or "-"}): {r["note"]}')
    for w in out['warnings']:
        print('warning:', w)
    print('status NOT_RUN; files:', a.run_dir / 'metrics.csv', *series, a.run_dir / 'manifest.json')


if __name__ == '__main__':
    main()
