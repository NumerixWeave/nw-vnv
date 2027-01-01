"""Compare the force-extension curves of two V04 runs at matched extension (load-step or mesh
study) and write metrics.csv, series_compare.csv and comparison.json into a comparison folder.
RUN_B is the reference (normally the finer run). Status stays NOT_RUN; a reviewer decides.

The largest force difference is given in percent of the peak force of RUN_B and compared with
solver_curve_difference_pct_max of cases/V04.yaml. Both runs must have completed; decks that
differ beyond mesh.file, solver.time and output are reported as a warning. The difference of the
largest void fraction is blocked when the final stress field of either run fails the in-element
pressure oscillation screen of vvlib/v04.py or is not available. comparison.json holds the sha256
of the run files read, including the final-step stress and peeq files when the screen is applied.

Example:
  python tools/compare_v04.py runs/V04/cpu-20261215T090000000000Z runs/V04/cpu-20261215T120000000000Z
"""
import argparse
import json
from pathlib import Path

from vvlib import report, v04
from vvlib.common import case_path, load_case


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('run_a', type=Path)
    P.add_argument('run_b', type=Path, help='reference run')
    P.add_argument('--out', type=Path, default=None,
                   help='comparison folder (default: compare-<a>-vs-<b> next to RUN_B)')
    a = P.parse_args(argv)
    out_dir = a.out or a.run_b.parent / f'compare-{a.run_a.name}-vs-{a.run_b.name}'
    spec_file = case_path('V04')
    try:
        report.check_not_reviewed(out_dir)
        out = v04.compare(a.run_a, a.run_b, load_case(spec_file))
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        P.error(str(e))
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = out['metrics']
    report.write_metrics(out_dir, out['case_id'], out_dir.name, rows)
    series = report.write_series(out_dir, out['series'])
    files = {}
    for run in (a.run_a, a.run_b):
        for name in ('resolved.yaml', 'probes.csv', 'run_status.json', 'variant.json'):
            p = run / name
            if p.exists():
                files[str(p)] = report.sha256_file(p)
    for p in out['files'].get('screen', []):
        files[str(p)] = report.sha256_file(p)
    (out_dir / 'comparison.json').write_text(json.dumps(dict(
        case_id=out['case_id'], status=report.STATUS, run_a=str(a.run_a.resolve()), run_b=str(a.run_b.resolve()),
        reference='run_b', case_sha256=report.sha256_file(spec_file), inputs_sha256=files,
        warnings=out['warnings']), indent=2) + '\n')
    for r in rows:
        obs = '-' if r['observed'] is None else f'{r["observed"]:.6g}'
        lim = '-' if r['threshold'] is None else f'{r["threshold"]:.6g}'
        within = '-' if r['within_limit'] is None else ('yes' if r['within_limit'] else 'no')
        print(f'{r["quantity"]}  observed {obs}  threshold {lim}  within {within}  {r["note"]}')
    for w in out['warnings']:
        print('warning:', w)
    print('status NOT_RUN; files:', out_dir / 'metrics.csv', *series, out_dir / 'comparison.json')


if __name__ == '__main__':
    main()
