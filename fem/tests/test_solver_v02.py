"""V02 solver diagnostics (tools/solver_v02.py) on synthetic solver_iterations.csv records. No solver."""
import csv
import json

import pytest
import yaml

import run_v02
import solver_v02
from synth import deck

COLUMNS = ('step', 'stagger_iter', 'newton_iter', 'newton_iters_total', 'linear_iters', 'nk_initial_norm', 'nk_norm',
           'linear_initial_norm', 'linear_norm', 'nk_exit_flag', 'linear_exit_flag')


def attempt(step, qs, rhos, li, lf='0', flag='converged', r0=1.0):
    """Rows (strings) of one Newton attempt with contractions qs and inner relative residuals rhos."""
    rows, r = [], r0
    for k, (q, rho) in enumerate(zip(qs, rhos), start=1):
        rows.append(dict(step=step, stagger_iter=1, newton_iter=k, newton_iters_total=k, linear_iters=li,
                         nk_initial_norm=r0, nk_norm=r * q, linear_initial_norm=r, linear_norm=rho * r,
                         nk_exit_flag=flag, linear_exit_flag=lf))
        r *= q
    return [{c: repr(v) if isinstance(v, float) else str(v) for c, v in row.items()} for row in rows]


def stalled(steps=3, n=26):
    """Every inner solve stops at the 2000 cap at rho 0.4; Newton contracts by 0.4 per iteration."""
    return [r for s in range(steps) for r in attempt(s, [0.4] * n, [0.4] * n, 2000, lf='1')]


def test_stalled_inner_solves_are_inner_limited():
    s = solver_v02.summarize(stalled(), eta=1e-4, cap=2000)
    assert s['verdict'] == 'inner-limited' and s['note'] == ''
    assert (s['attempts'], s['accepted'], s['rejected']) == (3, 3, 0)
    assert s['newton_mean'] == 26 and s['newton_max'] == 26
    assert s['capped_share'] == 1.0 and s['missed_share'] == 1.0
    assert s['krylov_per_attempt_mean'] == 52000 and s['krylov_total'] == 156000
    assert s['rho_median_missed'] == pytest.approx(0.4) and s['q_geo_median'] == pytest.approx(0.4)
    assert s['track_decades_median'] == pytest.approx(0.0, abs=1e-12)
    # 26 iterations at 0.4 per iteration is what a 1e-10 relative tolerance takes.
    assert 0.4 ** 26 < 1e-10 < 0.4 ** 25


def test_accurate_inner_solves_are_not_inner_limited():
    rows = [r for s in range(3) for r in attempt(s, [1e-2, 1e-3, 1e-6], [5e-5] * 3, 300)]
    s = solver_v02.summarize(rows, eta=1e-4, cap=2000)
    assert s['verdict'] == 'not inner-limited' and s['note'] == ''
    assert s['missed_share'] == 0.0 and s['capped_share'] == 0.0 and s['slow_met_share'] == 0.0
    assert s['newton_mean'] == 3 and s['q_median_missed'] is None


def test_slow_newton_with_accurate_solves_gets_a_note():
    rows = attempt(0, [0.8] * 10, [1e-6] * 10, 50)
    s = solver_v02.summarize(rows, eta=1e-4, cap=2000)
    assert s['verdict'] == 'not inner-limited' and 'line search' in s['note']
    assert s['slow_met_share'] == 1.0


def test_forcing_term_miss_without_cap_and_varying_eta():
    rows = attempt(0, [0.05] * 8, [0.05] * 8, 500)
    # Above 10 eta with a constant eta 1e-4: missed although under the cap.
    assert solver_v02.summarize(rows, eta=1e-4, cap=2000)['verdict'] == 'inner-limited'
    # Varying eta (eisenstat_walker): only capped solves count as missed.
    s = solver_v02.summarize(rows, eta=None, cap=2000)
    assert s['verdict'] == 'not inner-limited' and s['missed_share'] == 0.0


def test_mixed_verdict():
    rows = (attempt(0, [0.4] * 3, [0.4] * 3, 2000, lf='1')
            + attempt(1, [1e-2, 1e-4, 1e-8, 1e-8, 1e-8, 1e-8, 1e-8], [1e-5] * 7, 100))
    s = solver_v02.summarize(rows, eta=1e-4, cap=2000)
    assert s['missed_share'] == pytest.approx(0.3) and s['verdict'] == 'mixed'


def test_rejected_attempt_and_rows_without_a_solve():
    rejected = attempt(1, [0.9, 0.9], [0.5, 0.5], 2000, lf='1', flag='max_iters')
    accepted = attempt(1, [1.0, 1e-3, 1e-7], [1e-5] * 3, 100)
    accepted[0].update(linear_exit_flag='not_run', linear_iters='0', linear_initial_norm='0.0', linear_norm='0.0')
    att = solver_v02.attempts(rejected + accepted)
    assert [a['accepted'] for a in att] == [False, True] and att[0]['status'] == 'max_iters'
    s = solver_v02.summarize(rejected + accepted, eta=1e-4, cap=2000)
    assert (s['attempts'], s['accepted'], s['rejected']) == (2, 1, 1)
    assert s['newton_mean'] == 2 and s['solves'] == 2 and s['krylov_total'] == 4200
    assert s['q_geo_median'] == pytest.approx(1e-5)  # (1e-10) ** (1 / 2)


def test_iteration_cap_from_the_deck_counts_as_capped():
    # The exit flag is not 1, but the iterations reached the deck's cap.
    rows = attempt(0, [0.3] * 4, [0.3] * 4, 2000, lf='0')
    assert all(it['capped'] for it in solver_v02.iterations(rows, eta=None, cap=2000))
    assert not any(it['capped'] for it in solver_v02.iterations(rows, eta=None, cap=None))


def test_forcing_from_the_deck():
    mech = deck('V02_plastic')['solver']['mechanical']
    assert solver_v02.forcing(mech) == (1e-4, 2000)
    assert solver_v02.forcing(dict(mech, nk_eta_choice='eisenstat_walker')) == (None, 2000)


def write_run(tmp, name, rows, tangent='consistent'):
    run = tmp / name
    run.mkdir()
    d = run_v02.configure(deck('V02_plastic'), '/tmp/m.inp', 'hex8', None, 20, 3, tangent=tangent)
    (run / 'resolved.yaml').write_text(yaml.safe_dump(d, sort_keys=False))
    if rows is not None:
        with open(run / 'solver_iterations.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(rows)
    return run


def test_main_reports_runs(tmp_path, capsys):
    a = write_run(tmp_path, 'cuda-stalled', stalled(steps=2))
    b = write_run(tmp_path, 'cuda-empty', None, tangent='symmetric')
    out = tmp_path / 'solver.json'
    assert solver_v02.main([str(a), str(b), '--out', str(out)]) == 0
    doc = json.loads(out.read_text())
    assert doc[0]['run'] == 'cuda-stalled' and doc[0]['verdict'] == 'inner-limited'
    assert (doc[0]['tangent'], doc[0]['linear_solver'], doc[0]['preconditioner'], doc[0]['restart'], doc[0]['eta'],
            doc[0]['krylov_cap']) == ('consistent', 'fgmres', 'hp_multigrid', 100, 1e-4, 2000)
    assert doc[1]['tangent'] == 'symmetric' and doc[1]['verdict'].startswith('solver_iterations.csv missing')
    text = capsys.readouterr().out
    assert 'inner-limited' in text and 'verdict' in text
