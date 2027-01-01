"""Observed convergence orders of a V01 refinement series against the order gates of the case.

Give the run folders of one element type at successive levels, in any order. Each run is evaluated
with the V01 extractor (nothing is written into the run folders); the runs are sorted from the
coarsest, and the orders of the displacement L2 error and of the energy-norm error between
consecutive runs are compared with the gates of cases/V01.yaml: the linear gates for hex8 and tet4,
the quadratic gates for hex20 and tet10. The element size h is the square root of the mesh volume
per element over the depth. --out writes the series in the layout of templates/convergence.csv.
Status stays NOT_RUN; a reviewer decides.

Example: python tools/orders_v01.py runs/L1_tet10/runs/V01/cuda-A runs/L2_tet10/runs/V01/cuda-B \\
    runs/L4_tet10/runs/V01/cuda-C runs/L8_tet10/runs/V01/cuda-D --out runs/V01_tet10_orders.csv
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vvlib import v01  # noqa: E402
from vvlib.common import case_path, element_type, load_case, mesh_path  # noqa: E402
from vvlib.io import brick_type, read_inp, read_yaml  # noqa: E402

QUANTITIES = ('displacement_L2_relative', 'energy_norm_relative')


def series(runs, spec):
    """One dict per run (run, element, h_m, dofs, errors by quantity), sorted from the coarsest.
    ValueError when the runs mix element types."""
    out = []
    for run in runs:
        deck = read_yaml(Path(run) / 'resolved.yaml')
        path, _ = mesh_path(run, deck)
        mesh = read_inp(path, brick_type(path))
        ext = v01.extract(run, spec)
        errors = {r['quantity']: r['observed'] for r in ext['metrics'] if r['quantity'] in QUANTITIES}
        out.append(dict(run=Path(run), element=element_type(deck), dofs=3 * len(mesh.coords),
                        h_m=v01.element_size(mesh, spec['parameters']['depth_m']), errors=errors))
    if len({r['element'] for r in out}) != 1:
        raise ValueError('the runs mix element types: ' + ', '.join(sorted({r['element'] for r in out})))
    return sorted(out, key=lambda r: -r['h_m'])


def judge(rows, acc):
    """Orders and verdicts: {quantity: (orders, gate, all orders at or above the gate)}."""
    gates = dict(zip(QUANTITIES, v01.order_gates(rows[0]['element'], acc)))
    out = {}
    for q in QUANTITIES:
        p = v01.observed_orders([r['h_m'] for r in rows], [r['errors'][q] for r in rows])
        out[q] = (p, gates[q], bool(p) and all(v >= gates[q] for v in p))
    return out


def write_convergence(path, rows, verdict):
    with open(Path(__file__).resolve().parents[1] / 'templates' / 'convergence.csv', newline='') as f:
        cols = next(csv.reader(f))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for q in QUANTITIES:
            orders, gate, _ = verdict[q]
            for k, r in enumerate(rows):
                w.writerow(dict(case_id='V01', run_id=r['run'].name, family='h', h_m=repr(r['h_m']), dt_s='',
                                dofs=r['dofs'], quantity=q, error=repr(r['errors'][q]),
                                p_observed=repr(orders[k - 1]) if k else '', finest_change='', solver_tolerance='',
                                asymptotic='', notes=f'element {r["element"]}; order gate {gate}'
                                + ('; order against the next coarser run' if k else '')))
    return path


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('runs', type=Path, nargs='+', help='V01 run folders of one element type, two or more')
    P.add_argument('--out', type=Path, default=None, help='convergence.csv path')
    a = P.parse_args(argv)
    if len(a.runs) < 2:
        P.error('give two or more run folders')
    spec = load_case(case_path('V01'))
    try:
        rows = series(a.runs, spec)
    except (FileNotFoundError, ValueError) as e:
        P.error(str(e))
    verdict = judge(rows, spec['proposed_acceptance'])
    print(f'element {rows[0]["element"]}')
    for r in rows:
        print(f'  {r["run"].name}: h {r["h_m"]:.6g} m, dofs {r["dofs"]}, ' +
              ', '.join(f'{q} {r["errors"][q]:.6g}' for q in QUANTITIES))
    for q in QUANTITIES:
        orders, gate, ok = verdict[q]
        print(f'{q} orders ' + ', '.join(f'{v:.3f}' for v in orders) + f' (gate {gate}): '
              + ('all at or above the gate' if ok else 'below the gate'))
    if a.out is not None:
        print('written', write_convergence(a.out, rows, verdict))
    print('status NOT_RUN')


if __name__ == '__main__':
    main()
