"""Newton and Krylov behaviour of V02 runs, from the solver's own record solver_iterations.csv
(written by tools/run_v02.py through debug.solver_iteration_csv). Tells whether the Newton
iterations are limited by inexact inner solves. Nothing is judged and no file in the run folders
is written.

solver_iterations.csv holds one row per Newton iteration of every attempt, rejected ones and
cut-back substeps included. An attempt starts where newton_iter returns to 1 or the step changes;
it is accepted when the nk_exit_flag of its last row is converged or converged_at_floor. Per
Newton iteration k of an attempt:
  rho_k  inner relative residual, linear_norm / linear_initial_norm (in the norm the solver
         records)
  q_k    Newton contraction, nk_norm_k / nk_norm_(k-1), with nk_norm_0 the nk_initial_norm of
         the attempt's first row
  capped linear_exit_flag 1, or linear_iters at the deck's nk_krylov_maxiter
  missed the solve is capped or, with a constant forcing term eta, ends above MISS_FACTOR eta
An inexact Newton step whose inner solve ends at rho reduces the residual by about rho (more
with a short line-search step), so when most solves miss the forcing term and q_k follows rho_k,
the Newton count comes from the inner solves, not from the tangent.

Per run, over the accepted attempts unless stated:
  attempts, accepted, rejected      counts over all attempts
  newton_mean, newton_max           Newton iterations (rows with an inner solve) per accepted attempt
  krylov_per_attempt_mean           Krylov iterations per accepted attempt
  krylov_total                      Krylov iterations over all attempts
  solves, capped_share, missed_share
  rho_median_missed                 median rho of the solves that missed
  q_median, q_median_missed, q_median_met   over the iterations with an inner solve
  q_geo_median                      median over attempts of (final / initial Newton residual)^(1/n),
                                    n the attempt's Newton iterations
  track_decades_median              median |log10 q - log10 rho| over the iterations that missed
  slow_met_share                    share of the iterations whose solve met the forcing term and
                                    whose contraction q is above SLOW
  verdict                           inner-limited: missed_share >= LIMITED_SHARE and
                                    track_decades_median <= TRACK_DECADES;
                                    not inner-limited: missed_share < CLEAR_SHARE; mixed otherwise
  note                              when slow_met_share >= LIMITED_SHARE: Newton is slow although
                                    the solves met the forcing term (line search, tangent or
                                    nonlinearity)

Examples:
  python tools/solver_v02.py runs/V02/cuda-20261224T...Z
  python tools/solver_v02.py runs/V02/cuda-A runs/V02/cuda-B --out /tmp/v02_solver.json
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vvlib import io  # noqa: E402

CONVERGED = ('converged', 'converged_at_floor')
CAP_FLAG = '1'
NOT_RUN = 'not_run'
MISS_FACTOR = 10.0     # a solve ending above this many times eta has missed the forcing term
LIMITED_SHARE = 0.5
CLEAR_SHARE = 0.1
TRACK_DECADES = 0.5    # Newton contraction within half a decade of the inner residual
SLOW = 0.5             # contraction above this with an accurate solve counts as slow


def read_rows(path):
    """solver_iterations.csv as a list of row dicts (strings); [] when absent."""
    p = Path(path)
    if not p.exists():
        return []
    with open(p, newline='') as f:
        return list(csv.DictReader(f))


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float('nan')


def _flag(r, key):
    return (r.get(key) or '').strip()


def attempts(rows):
    """Group Newton rows into attempts: a new one starts at newton_iter 1, a new step or a
    newton_iter not above the previous one. List of dict(step, rows, status, accepted)."""
    def it_of(r):
        v = _num(r.get('newton_iter'))
        return int(v) if np.isfinite(v) else 0

    out = []
    for r in rows:
        it, step = it_of(r), r.get('step')
        if not out or it <= 1 or step != out[-1]['step'] or it <= it_of(out[-1]['rows'][-1]):
            out.append(dict(step=step, rows=[]))
        out[-1]['rows'].append(r)
    for a in out:
        a['status'] = _flag(a['rows'][-1], 'nk_exit_flag')
        a['accepted'] = a['status'] in CONVERGED
    return out


def iterations(attempt_rows, eta=None, cap=None):
    """Per Newton iteration of one attempt: dict(it, ran, rho, capped, missed, q, linear_iters).
    eta is the constant forcing term (None when it varies); cap the Krylov iteration cap."""
    out = []
    prev = _num(attempt_rows[0].get('nk_initial_norm')) if attempt_rows else float('nan')
    for k, r in enumerate(attempt_rows, start=1):
        now = _num(r.get('nk_norm'))
        q = now / prev if prev > 0 and np.isfinite(prev) and np.isfinite(now) else float('nan')
        prev = now
        li = _num(r.get('linear_iters'))
        lin0, lin = _num(r.get('linear_initial_norm')), _num(r.get('linear_norm'))
        ran = _flag(r, 'linear_exit_flag') != NOT_RUN and lin0 > 0
        rho = lin / lin0 if ran else float('nan')
        capped = ran and (_flag(r, 'linear_exit_flag') == CAP_FLAG
                          or (cap is not None and np.isfinite(li) and li >= cap))
        missed = ran and (capped or (eta is not None and np.isfinite(rho) and rho > MISS_FACTOR * eta))
        out.append(dict(it=k, ran=ran, rho=rho, capped=capped, missed=missed, q=q,
                        linear_iters=li if np.isfinite(li) else 0.0))
    return out


def _median(values):
    v = [x for x in values if np.isfinite(x)]
    return float(np.median(v)) if v else None


def _mean(values):
    v = [x for x in values if np.isfinite(x)]
    return float(np.mean(v)) if v else None


def summarize(rows, eta=None, cap=None):
    """Counts, contractions and the verdict of one run's Newton rows (module docstring)."""
    att = attempts(rows)
    acc = [a for a in att if a['accepted']]
    per = [iterations(a['rows'], eta, cap) for a in acc]
    its = [it for p in per for it in p]
    ran = [it for it in its if it['ran']]
    missed = [it for it in ran if it['missed']]
    met = [it for it in ran if not it['missed']]
    total = sum(it['linear_iters'] for a in att for it in iterations(a['rows'], eta, cap))
    # Newton iterations of an attempt: its rows with an inner solve.
    counts = [sum(it['ran'] for it in p) for p in per]
    q_geo = []
    for a, n in zip(acc, counts):
        first, last = _num(a['rows'][0].get('nk_initial_norm')), _num(a['rows'][-1].get('nk_norm'))
        if n and first > 0 and last > 0:
            q_geo.append((last / first) ** (1.0 / n))
    track = [abs(math.log10(it['q']) - math.log10(it['rho'])) for it in missed
             if it['q'] > 0 and it['rho'] > 0 and np.isfinite(it['q']) and np.isfinite(it['rho'])]
    out = dict(attempts=len(att), accepted=len(acc), rejected=len(att) - len(acc),
               newton_mean=_mean([float(n) for n in counts]),
               newton_max=max(counts, default=None),
               krylov_per_attempt_mean=_mean([sum(it['linear_iters'] for it in p) for p in per]),
               krylov_total=float(total), solves=len(ran),
               capped_share=(sum(it['capped'] for it in ran) / len(ran)) if ran else None,
               missed_share=(len(missed) / len(ran)) if ran else None,
               rho_median_missed=_median([it['rho'] for it in missed]),
               q_median=_median([it['q'] for it in ran]),
               q_median_missed=_median([it['q'] for it in missed]),
               q_median_met=_median([it['q'] for it in met]),
               q_geo_median=_median(q_geo),
               track_decades_median=_median(track),
               slow_met_share=(sum(it['q'] > SLOW for it in met) / len(met)) if met else None,
               eta=eta, krylov_cap=cap)
    out['verdict'], out['note'] = verdict(out)
    return out


def verdict(s):
    """(verdict, note) of a summary (module docstring)."""
    note = ''
    if s.get('slow_met_share') is not None and s['slow_met_share'] >= LIMITED_SHARE:
        note = 'Newton slow although the solves met the forcing term (line search, tangent or nonlinearity)'
    share = s.get('missed_share')
    if share is None:
        return 'no inner solves recorded', note
    if share < CLEAR_SHARE:
        return 'not inner-limited', note
    track = s.get('track_decades_median')
    if share >= LIMITED_SHARE and track is not None and track <= TRACK_DECADES:
        return 'inner-limited', note
    return 'mixed', note


def forcing(mechanical):
    """(eta, cap) of a solver.mechanical block: eta for a constant forcing term, else None."""
    m = mechanical or {}
    eta = None
    if m.get('nk_eta_choice') == 'constant' and m.get('nk_eta_constant') is not None:
        eta = float(m['nk_eta_constant'])
    cap = int(m['nk_krylov_maxiter']) if m.get('nk_krylov_maxiter') is not None else None
    return eta, cap


def run_summary(run_dir):
    """summarize() of one run folder, with the solver settings it was run with."""
    run_dir = Path(run_dir)
    deck = io.read_yaml(run_dir / 'resolved.yaml')
    mech = (deck.get('solver') or {}).get('mechanical') or {}
    eta, cap = forcing(mech)
    rows = read_rows(run_dir / 'solver_iterations.csv')
    out = dict(run=run_dir.name, tangent=(deck.get('physics', {}).get('mechanics') or {}).get('tl_tangent'),
               linear_solver=mech.get('linear_solver'), preconditioner=mech.get('preconditioner'),
               restart=mech.get('nk_krylov_restart'), iteration_rows=len(rows))
    if not rows:
        out.update(verdict='solver_iterations.csv missing or empty', note='')
        return out
    out.update(summarize(rows, eta, cap))
    return out


COLUMNS = ('run', 'tangent', 'linear_solver', 'preconditioner', 'restart', 'krylov_cap', 'eta', 'accepted',
           'rejected', 'newton_mean', 'newton_max', 'krylov_per_attempt_mean', 'krylov_total', 'capped_share',
           'missed_share', 'rho_median_missed', 'q_median_missed', 'q_median_met', 'q_geo_median',
           'track_decades_median', 'slow_met_share', 'verdict', 'note')


def _cell(v):
    if isinstance(v, float):
        return f'{v:.4g}'
    return '' if v is None else str(v)


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('runs', type=Path, nargs='+')
    P.add_argument('--out', type=Path, default=None, help='write all values as JSON')
    a = P.parse_args(argv)
    out = [run_summary(r) for r in a.runs]
    width = max(len(c) for c in COLUMNS)
    for c in COLUMNS:
        print(c.ljust(width), '  '.join(_cell(s.get(c)).ljust(14) for s in out))
    if a.out is not None:
        a.out.write_text(json.dumps(out, indent=2) + '\n')
        print('file:', a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
