import csv
import json

import pytest

from synth import FEM, TEST_CONV, case, make_run, n01_bending_steps, n03_steps, n04_steps, v01_step, v03_steps
from vvlib import n04_pilot, report
from vvlib.common import case_path


def test_metrics_and_manifest_never_pass(tmp_path):
    run = make_run(tmp_path, 'N04_pilot', n04_steps(TEST_CONV))
    out = n04_pilot.extract(run, case('N04_pilot'), TEST_CONV)
    path = report.write_metrics(run, out['case_id'], run.name, out['metrics'])
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    with open(FEM / 'templates' / 'metrics.csv', newline='') as f:
        template = next(csv.reader(f))
    assert list(rows[0])[:len(template)] == template and list(rows[0])[-2:] == ['within_limit', 'note']
    assert rows and all(r['status'] == 'NOT_RUN' for r in rows)
    assert {r['within_limit'] for r in rows} <= {'true', 'false', ''}
    assert any(r['within_limit'] == 'true' for r in rows)
    sources = {r['quantity']: r['source'] for r in rows}
    assert sources['axial_stress'] == 'tools/reference.py j2'
    assert sources['dirichlet_residual_displacement'] == 'resolved.yaml dirichlet'
    assert sources['axial_strain'] == 'cases/N04.yaml axial_strain'

    mesh = FEM / 'meshes' / 'N04.inp'
    mpath = report.write_manifest(run, out['case_id'], 'N04_pilot', out, case_path('N04_pilot'), mesh)
    m = json.loads(mpath.read_text())
    template_keys = set(json.loads((FEM / 'templates' / 'manifest.json').read_text()))
    assert set(m) == template_keys
    assert m['status'] == 'NOT_RUN' and m['case_id'] == 'N04_pilot' and m['backend_requested'] == 'cpu'
    assert m['deviation_ids'] == ['DEV-005', 'DEV-007', 'DEV-015', 'DEV-017', 'DEV-112'] and len(m['raw_output_sha256']) == 64

    m['status'] = 'PASS'
    mpath.write_text(json.dumps(m))
    with pytest.raises(RuntimeError):
        report.write_manifest(run, out['case_id'], 'N04_pilot', out, case_path('N04_pilot'), mesh)


def test_not_run_manifest_merged(tmp_path):
    run = make_run(tmp_path, 'N04_pilot', n04_steps())
    out = n04_pilot.extract(run, case('N04_pilot'))
    template = json.loads((FEM / 'templates' / 'manifest.json').read_text())
    runner = dict(template, status='NOT_RUN', solver_commit='54d91cb39971', engine_commit='4bf420b3e995',
                  hardware='test host', solve_s=12.5, date_utc='2026-12-14T14:50:00Z',
                  warnings=['solver: 3 Newton iterations at step 20'])
    (run / 'manifest.json').write_text(json.dumps(runner))
    mesh = FEM / 'meshes' / 'N04.inp'
    m = json.loads(report.write_manifest(run, out['case_id'], 'N04_pilot', out, case_path('N04_pilot'),
                                         mesh).read_text())
    assert m['solver_commit'] == '54d91cb39971' and m['engine_commit'] == '4bf420b3e995'
    assert m['hardware'] == 'test host' and m['solve_s'] == 12.5 and m['date_utc'] == '2026-12-14T14:50:00Z'
    assert m['warnings'][0] == 'solver: 3 Newton iterations at step 20'
    assert set(out['warnings']) <= set(m['warnings'])
    assert m['mesh_sha256'] == report.sha256_file(mesh) and m['status'] == 'NOT_RUN'


def test_evaluate_cli(tmp_path, capsys):
    import evaluate
    run = make_run(tmp_path, 'N04_pilot', n04_steps())
    evaluate.main(['N04_pilot', str(run)])
    out = capsys.readouterr().out
    assert 'peeq' in out and 'status NOT_RUN' in out and 'axial_stress' in out
    assert (run / 'metrics.csv').exists()
    assert json.loads((run / 'manifest.json').read_text())['status'] == 'NOT_RUN'
    with open(run / 'metrics.csv', newline='') as f:
        stress = [r for r in csv.DictReader(f) if r['quantity'] == 'axial_stress']
    assert stress and all(r['within_limit'] == 'true' for r in stress)


@pytest.mark.parametrize('case_id', ['N01', 'N03', 'V01', 'V03'])
def test_evaluate_cli_other_cases(tmp_path, capsys, case_id):
    import evaluate
    steps = {'N01': lambda: n01_bending_steps(), 'N03': lambda: n03_steps([126, 127], 500),
             'V01': lambda: v01_step(None), 'V03': lambda: v03_steps()}[case_id]()
    run = make_run(tmp_path, case_id, steps)
    evaluate.main([case_id, str(run), '--all-rows'])
    out = capsys.readouterr().out
    assert 'status NOT_RUN' in out and (run / 'metrics.csv').exists() and (run / 'manifest.json').exists()
    m = json.loads((run / 'manifest.json').read_text())
    assert 'DEV-007' in m['deviation_ids'] and m['case_id'] == case_id
    if case_id == 'N03':
        assert (run / 'series_history.csv').exists() and 'history' in out
    if case_id == 'V03':
        with open(run / 'series_velocity.csv', newline='') as f:
            trace = list(csv.DictReader(f))
        assert len(trace) == 1400 and {'free_face_vz_m_s', 'gauge_vz_m_s'} <= set(trace[0])


def test_evaluate_refuses_missing_mesh(tmp_path, capsys):
    import evaluate
    run = make_run(tmp_path, 'N04_pilot', n04_steps(), mesh_file='/nonexistent/meshes/N04.inp')
    with pytest.raises(SystemExit):
        evaluate.main(['N04_pilot', str(run)])
    assert '--mesh' in capsys.readouterr().err
    assert not (run / 'metrics.csv').exists()
    evaluate.main(['N04_pilot', str(run), '--mesh', str(FEM / 'meshes' / 'N04.inp')])
    m = json.loads((run / 'manifest.json').read_text())
    assert any('given explicitly' in w for w in m['warnings'])
    assert m['mesh_sha256'] == report.sha256_file(FEM / 'meshes' / 'N04.inp')


def test_evaluate_leaves_reviewed_run_untouched(tmp_path, capsys):
    import evaluate
    run = make_run(tmp_path, 'N03', n03_steps([126, 127], 500))
    evaluate.main(['N03', str(run)])
    m = json.loads((run / 'manifest.json').read_text())
    m['status'] = 'PASS'
    (run / 'manifest.json').write_text(json.dumps(m))
    files = {p: p.read_bytes() for p in (run / 'metrics.csv', run / 'series_history.csv', run / 'manifest.json')}
    with pytest.raises(SystemExit):
        evaluate.main(['N03', str(run)])
    assert 'status PASS' in capsys.readouterr().err
    assert all(p.read_bytes() == b for p, b in files.items())


def test_deviation_ids_for_n03():
    assert report.deviation_ids('N03') == ['DEV-001', 'DEV-002', 'DEV-007', 'DEV-015', 'DEV-017', 'DEV-112']


@pytest.mark.parametrize('deck_name, ids', [
    ('N01', ['DEV-004', 'DEV-007']), ('N04_pilot', ['DEV-005', 'DEV-007']), ('V01', ['DEV-003', 'DEV-007']),
    ('V03', ['DEV-006', 'DEV-007']), ('V04', ['DEV-007', 'DEV-009', 'DEV-013']),
    ('V06a', ['DEV-007', 'DEV-010', 'DEV-011']), ('V07', ['DEV-007', 'DEV-012'])])
def test_deviation_ids_per_case(deck_name, ids):
    """The listed ids apply and no id of another case does; later entries may add ids."""
    found = report.deviation_ids(deck_name)
    assert [x for x in found if x <= 'DEV-013'] == ids


def test_deviation_ids_v06a_viscosity():
    found = report.deviation_ids('V06a')
    assert 'DEV-016' in found and all(report.deviation_ids(c).count('DEV-016') == 0 for c in ('N01', 'V04', 'V07'))


def test_deviation_ids_match_whole_names(tmp_path, monkeypatch):
    cells = ['inputs/V04.yaml', 'inputs/V04.yaml (not changed)', 'inputs/V04.yaml.bak', 'inputs/V04x.yaml',
             'cases/V04 acceptance (not changed)', 'cases/V04.yaml', 'cases/V04x', 'cases/V04-b.yaml',
             'notes; tools/vvlib/v04.py', 'tools/vvlib/v04x.py', 'tools/vvlib/xv04.py', 'old/cases/V04',
             'cases/N04.yaml']
    lines = [f'| DEV-{i:03d} | 2026-01-01 | {c} | change | reason | None. |' for i, c in enumerate(cells, 1)]
    (tmp_path / 'DEVIATIONS.md').write_text('\n'.join(lines) + '\n')
    monkeypatch.setattr(report, 'PACKAGE_ROOT', tmp_path)
    assert report.deviation_ids('V04') == ['DEV-001', 'DEV-002', 'DEV-005', 'DEV-006', 'DEV-009']
    assert report.deviation_ids('V04x') == ['DEV-004', 'DEV-007', 'DEV-010']
    assert report.deviation_ids('N04_pilot') == ['DEV-013']
