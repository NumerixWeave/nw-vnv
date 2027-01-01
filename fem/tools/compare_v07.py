"""Evaluate V07 runs and compare two of them (two element sizes or two stable-step factors).

Each run folder is evaluated with the V07 extractor. With --write, metrics.csv, series_<name>.csv
and manifest.json are written into each run folder in the layout tools/evaluate.py uses; status
stays NOT_RUN. With two runs, the free-face arrival, the plateau (window mean) and the pullback
are printed for both with their difference, coarser run first (larger h or larger cfl_factor),
and --out writes them in the layout of templates/convergence.csv (no observed order: that needs
three runs).

Example: python tools/compare_v07.py runs/V07/cpu-A runs/V07/cpu-B --write --out runs/V07/compare_h.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vvlib import report, v07  # noqa: E402
from vvlib.common import PACKAGE_ROOT, case_path, load_case, mesh_path  # noqa: E402
from vvlib.io import read_yaml  # noqa: E402

QUANTITIES = (('free_face_arrival', ''), ('free_face_plateau', 'window_mean'), ('pullback_velocity', ''))


def pick(out, quantity, variant):
    """The row of an extraction for (quantity, variant), or None."""
    return next((r for r in out['metrics'] if r['quantity'] == quantity and r['variant'] == variant), None)


def run_info(run_dir):
    """probe.json of a run folder (empty when absent) with the median step size of the probe trace."""
    run_dir = Path(run_dir)
    p = run_dir / v07.PROBE_INFO
    info = json.loads(p.read_text()) if p.exists() else {}
    q = run_dir / v07.PROBE_FILE
    if q.exists():
        dt = v07.read_probes(q)['dt_s']
        dt = dt[np.isfinite(dt)]
        info['dt_median_s'] = float(np.median(dt)) if len(dt) else None
    return info


def family(a, b):
    """'h' or 'cfl' when exactly that variant differs between the two probe.json records, else 'other'."""
    dh = a.get('h_m') != b.get('h_m')
    dc = a.get('cfl_factor') != b.get('cfl_factor')
    return 'h' if dh and not dc else 'cfl' if dc and not dh else 'other'


def compare(out_a, out_b):
    """Rows (quantity, observed a, observed b, b - a, 100 (b - a) / |a|) for QUANTITIES; None where
    a value is missing."""
    rows = []
    for q, var in QUANTITIES:
        ra, rb = pick(out_a, q, var), pick(out_b, q, var)
        a = None if ra is None else ra['observed']
        b = None if rb is None else rb['observed']
        diff = None if a is None or b is None else b - a
        rel = None if diff is None or a == 0 else 100.0 * diff / abs(a)
        rows.append((q if not var else f'{q}:{var}', a, b, diff, rel))
    return rows


def coarse_first(runs, outs, infos, fam):
    """The two runs ordered coarser first: larger h_m for family 'h', larger cfl_factor for 'cfl';
    unchanged for 'other'."""
    key = {'h': 'h_m', 'cfl': 'cfl_factor'}.get(fam)
    x0, x1 = (None, None) if key is None else (infos[0].get(key), infos[1].get(key))
    if x0 is not None and x1 is not None and x1 > x0:
        return runs[::-1], outs[::-1], infos[::-1]
    return runs, outs, infos


def write_convergence(path, runs, outs, infos, fam):
    """convergence.csv rows for two runs, coarser first. finest_change is 100 |b - a| / |b| on the
    finer run b, filled only for the 'h' and 'cfl' families."""
    with open(PACKAGE_ROOT / 'templates' / 'convergence.csv', newline='') as f:
        cols = next(csv.reader(f))
    runs, outs, infos = coarse_first(runs, outs, infos, fam)
    table = compare(*outs)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for k, (run, out, info) in enumerate(zip(runs, outs, infos)):
            for (q, var), (_, a, b, diff, rel) in zip(QUANTITIES, table):
                r = pick(out, q, var)
                fine = '' if k == 0 or fam not in ('h', 'cfl') or diff is None or b == 0 else \
                    repr(100.0 * abs(diff) / abs(b))
                w.writerow(dict(case_id='V07', run_id=Path(run).name, family=fam, h_m=info.get('h_m', ''),
                                dt_s=info.get('dt_median_s', ''), dofs=3 * info['n_nodes'] if 'n_nodes' in info else '',
                                quantity=q, error='' if r is None or r['error'] is None else repr(float(r['error'])),
                                p_observed='', finest_change=fine, solver_tolerance='', asymptotic='',
                                notes=f'cfl_factor {info.get("cfl_factor")}; error in % of the reference; '
                                      f'finest_change: |b - a| / |b| in % on the finer run b'))
    return path


def _fmt(v):
    return '-' if v is None else f'{v:.6g}' if isinstance(v, float) else str(v)


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('runs', type=Path, nargs='+', help='one or two V07 run folders')
    P.add_argument('--mesh', type=Path, default=None, help='mesh file when the one in resolved.yaml is absent')
    P.add_argument('--write', action='store_true', help='write metrics.csv, series and manifest.json per run')
    P.add_argument('--out', type=Path, default=None, help='convergence.csv path (two runs)')
    a = P.parse_args(argv)
    if len(a.runs) > 2:
        P.error('give one or two run folders')
    spec_file = case_path('V07')
    outs, infos = [], []
    for run in a.runs:
        try:
            report.check_not_reviewed(run)
            mesh, _ = mesh_path(run, read_yaml(run / 'resolved.yaml'), a.mesh)
        except (FileNotFoundError, ValueError, RuntimeError) as e:
            P.error(f'{run}: {e}')
        out = v07.extract(run, load_case(spec_file), mesh_file=a.mesh)
        outs.append(out)
        infos.append(run_info(run))
        print(f'{run.name}: h {infos[-1].get("h_m")} m, cfl_factor {infos[-1].get("cfl_factor")}')
        for r in out['metrics']:
            print(f'  {r["quantity"]:32s} {r["variant"] or "":14s} obs {_fmt(r["observed"]):>12s} '
                  f'ref {_fmt(r["reference"]):>12s} err {_fmt(r["error"]):>10s} lim {_fmt(r["threshold"]):>8s} '
                  f'within {_fmt(r["within_limit"])}')
        for w in out['warnings']:
            print('  warning:', w)
        if a.write:
            report.write_metrics(run, 'V07', run.name, out['metrics'])
            report.write_series(run, out['series'])
            report.write_manifest(run, 'V07', 'V07', out, spec_file, mesh)
    if len(outs) == 2:
        fam = family(*infos)
        runs, outs, infos = coarse_first(a.runs, outs, infos, fam)
        print(f'comparison ({fam}): quantity, {runs[0].name}, {runs[1].name}, difference, difference %')
        for q, x, y, d, rel in compare(*outs):
            print(f'  {q:32s} {_fmt(x):>12s} {_fmt(y):>12s} {_fmt(d):>12s} {_fmt(rel):>10s}')
        if a.out is not None:
            print('written', write_convergence(a.out, runs, outs, infos, fam))
    elif a.out is not None:
        P.error('--out needs two runs')


if __name__ == '__main__':
    main()
