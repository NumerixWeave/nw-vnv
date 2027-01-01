"""tools/campaign.py with stub drivers: no solver is run."""
import argparse
import importlib
import importlib.util
import json
import os
import runpy
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

import campaign
import evaluate

TOOLS, KIT = campaign.TOOLS, campaign.KIT
IDENT = dict(packages={'nw-tifem': '0.9.0', 'nw-engine': '0.2.0'}, outside={}, engine_commit='abc',
             capabilities_version=90, engine_error=None)

STUB = '''
import argparse, json, sys, time
from pathlib import Path
P = argparse.ArgumentParser()
P.add_argument('--case', default='V07')
P.add_argument('--rc', type=int, default=0)
P.add_argument('--sleep', type=float, default=0)
P.add_argument('--no-folder', action='store_true')
P.add_argument('--mesh')
P.add_argument('--backend')
P.add_argument('--root', type=Path)
a = P.parse_args()
print('driver output', flush=True)
assert (a.root / 'cases' / 'V07.yaml').exists() and (a.root / 'inputs' / 'V07.yaml').exists()
if not a.no_folder:
    run = a.root / 'runs' / a.case / (a.backend + '-20260101T000000000000Z')
    run.mkdir(parents=True)
    (run / 'argv.json').write_text(json.dumps(sys.argv))
with open(a.root.parent / 'order.txt', 'a') as f:
    f.write(a.root.name + '\\n')
time.sleep(a.sleep)
sys.exit(a.rc)
'''
EVALUATE = '''
import sys
print('evaluated', *sys.argv[1:])
sys.exit(4 if sys.argv[1] == 'V08' else 0)
'''


def stub_run(name, options='', estimate=10, group='signed', **more):
    return campaign.Run(name, group, more.pop('case', 'V07'), estimate, ('stub.py', *options.split()), **more)


@pytest.fixture
def stubs(tmp_path, monkeypatch):
    """Stub tools and an output folder; returns a function that sets the runs and calls `run`."""
    tools = tmp_path / 'tools'
    tools.mkdir()
    (tools / 'stub.py').write_text(STUB)
    (tools / 'evaluate.py').write_text(EVALUATE)
    monkeypatch.setattr(campaign, 'TOOLS', tools)
    monkeypatch.setattr(campaign, 'identity', lambda: json.loads(json.dumps(IDENT)))
    monkeypatch.setattr(campaign, 'gpu_name', lambda: 'Stub GPU')
    old = signal.getsignal(signal.SIGTERM)

    def go(runs, *options):
        monkeypatch.setattr(campaign, 'RUNS', runs)
        return campaign.main(['run', '--out', str(tmp_path / 'out'), '--group', 'signed', *options])

    go.out = tmp_path / 'out'
    go.order = lambda: (go.out / 'order.txt').read_text().split()
    yield go
    signal.signal(signal.SIGTERM, old)


def result(go, name):
    return json.loads((go.out / name / 'result.json').read_text())


# The list -------------------------------------------------------------------------------------

def test_names_and_commands_are_unique():
    names = [r.name for r in campaign.RUNS]
    assert len({n.casefold() for n in names}) == len(names)
    assert all(n == Path(n).name and ' ' not in n for n in names)
    assert len({(r.build, r.command) for r in campaign.RUNS}) == len(names)
    assert all(r.estimate > 0 and (r.timeout is None or r.timeout >= r.estimate) for r in campaign.RUNS)


def test_every_case_that_can_be_evaluated_has_a_run():
    assert {r.case for r in campaign.RUNS} == set(evaluate.CASES)
    for r in campaign.RUNS:
        case = r.command[1] if r.command[0] == 'pilot.py' else Path(r.command[0]).stem[len('run_'):]
        assert r.case.lower() == case.lower()


def test_direct_solver_runs_have_a_deck_solver_partner():
    by_command = {r.command for r in campaign.RUNS}
    for name in ('v06a_deck_direct', 'v06a_dx1.25e-4_direct', 'v06b_dx2.5e-4_direct', 'v06c_m0.75_dx5e-4_direct'):
        run = next(r for r in campaign.RUNS if r.name == name)
        assert run.command[-2:] == ('--linear-solver', 'direct') and run.command[:-2] in by_command


class Parsed(Exception):
    pass


def parse_only(monkeypatch, script, argv):
    """Give `argv` to the real parser of tools/<script>; what follows the parsing is not run."""
    real = argparse.ArgumentParser.parse_args

    def parse(self, args=None, namespace=None):
        real(self, args, namespace)
        raise Parsed

    with monkeypatch.context() as m, pytest.raises(Parsed):
        m.setattr(argparse.ArgumentParser, 'parse_args', parse)
        if script.startswith(('pilot', 'build_starters')):      # these parse at import
            m.setattr(sys, 'argv', [script, *argv])
            runpy.run_path(str(TOOLS / script), run_name='__main__')
        else:
            importlib.import_module(Path(script).stem).main(argv)


@pytest.mark.parametrize('group', campaign.GROUPS)
def test_drivers_accept_the_options(group, monkeypatch, tmp_path):
    for run in campaign.select([group], []):
        for command in campaign.commands(run, tmp_path / run.name, 'cuda', tmp_path):
            if command is not None:
                parse_only(monkeypatch, Path(command[1]).name, command[2:])


def test_a_wrong_option_is_noticed_by_the_parser_check(monkeypatch, capsys):
    with pytest.raises(SystemExit):
        parse_only(monkeypatch, 'run_v07.py', ['--h', '1e-6', '--no-such-option'])
    with pytest.raises(SystemExit):
        parse_only(monkeypatch, 'pilot.py', ['V07'])


def test_mesh_dir_fills_the_round_bar_commands(tmp_path):
    run = next(r for r in campaign.RUNS if r.name == 'v04_c32_hex20_gtn_n120')
    command = campaign.commands(run, tmp_path, 'cpu', Path('/meshes'))[1]
    assert command[command.index('--mesh') + 1] == '/meshes/round_bar_c32_hex20.inp'


def test_list_prints_the_commands(capsys):
    assert campaign.main(['list', '--group', 'signed']) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == sum(r.group == 'signed' for r in campaign.RUNS)
    line = next(x for x in lines if x.startswith('v01_tet10_L4 '))
    assert 'python tools/build_tet.py 4 --type tet10 --case V01 --out' in line and 'pilot.py V01' in line


# Shares ---------------------------------------------------------------------------------------

@pytest.mark.parametrize('n', [1, 3, 7, 300])
def test_shares_cover_every_run_once(n):
    parts = [[r.name for r in campaign.share(campaign.RUNS, k, n)] for k in range(1, n + 1)]
    assert sorted(sum(parts, [])) == sorted(r.name for r in campaign.RUNS)
    assert parts == [[r.name for r in campaign.share(list(reversed(campaign.RUNS)), k, n)][::-1]
                     for k in range(1, n + 1)]


def test_shares_are_balanced():
    runs = [stub_run(n, estimate=t) for n, t in (('a', 7), ('b', 5), ('c', 4), ('d', 3), ('e', 1))]
    assert [[r.name for r in campaign.share(runs, k, 2)] for k in (1, 2)] == [['a', 'd'], ['b', 'c', 'e']]


# Running --------------------------------------------------------------------------------------

def test_result_holds_the_run_and_the_build(stubs):
    assert stubs([stub_run('a', timeout=60)], '--backend', 'cpu') == 0
    r, root = result(stubs, 'a'), stubs.out / 'a'
    assert (r['name'], r['case'], r['exit_code']) == ('a', 'V07', 0)
    assert r['exit_codes'] == dict(build=0, driver=0, evaluate=0)
    assert shlex.split(r['command'])[2:] == ['--backend', 'cpu', '--root', str(root)]
    assert r['run_folder'] == 'runs/V07/cpu-20260101T000000000000Z' and (root / r['run_folder']).is_dir()
    assert r['wall_s'] > 0 and r['start_time'].endswith('+00:00') and r['host'] and r['gpu'] == 'Stub GPU'
    assert (r['packages'], r['engine_commit'], r['capabilities_version']) == (IDENT['packages'], 'abc', 90)
    assert (root / 'run.log').read_text() == 'driver output\n'
    assert (root / 'evaluation.txt').read_text() == f'evaluated V07 {root / r["run_folder"]}\n'
    assert not list(root.glob('*.part'))
    for name in ('inputs', 'cases', 'meshes'):
        assert (root / name).resolve() == KIT / name


def test_links_fall_back_to_copies(stubs, monkeypatch):
    def refuse(self, *args, **kwargs):
        raise OSError('no links here')
    monkeypatch.setattr(Path, 'symlink_to', refuse)
    assert stubs([stub_run('a')]) == 0
    assert not (stubs.out / 'a' / 'cases').is_symlink() and (stubs.out / 'a' / 'cases' / 'V07.yaml').is_file()


def test_a_failing_run_does_not_stop_the_others_and_is_repeated_on_request(stubs, capsys):
    runs = [stub_run('a', '--rc 3'), stub_run('b'), stub_run('c', '--no-folder'), stub_run('d', case='V08',
                                                                                          options='--case V08')]
    assert stubs(runs) == 1
    assert [result(stubs, n)['exit_code'] for n in 'abcd'] == [3, 0, 1, 0]
    # The evaluation is recorded and does not count as a failed run.
    assert result(stubs, 'a')['exit_codes']['evaluate'] == 0 and result(stubs, 'd')['exit_codes']['evaluate'] == 4
    assert result(stubs, 'c')['error'] == 'the driver wrote no run folder'
    assert stubs(runs) == 1 and stubs.order() == ['a', 'b', 'c', 'd']      # all skipped, the failure still counts
    fixed = [stub_run('a'), *runs[1:2]]
    assert stubs(fixed, '--retry-failed') == 0
    assert stubs.order() == ['a', 'b', 'c', 'd', 'a'] and result(stubs, 'a')['exit_code'] == 0
    assert len(list(stubs.out.glob('a.failed-*/result.json'))) == 1
    capsys.readouterr()
    assert campaign.main(['status', '--out', str(stubs.out)]) == 0
    assert '2 done, 0 failed, 0 unfinished, 0 missing' in capsys.readouterr().out


def test_an_unfinished_folder_is_moved_aside_and_run_again(stubs, capsys):
    old = stubs.out / 'a'
    old.mkdir(parents=True)
    (old / 'run.log').write_text('cut off')
    runs = [stub_run('a'), stub_run('b')]
    assert campaign.state(old) == 'unfinished' and campaign.state(stubs.out / 'b') == 'missing'
    assert stubs(runs, '--only', 'a') == 0
    kept, = stubs.out.glob('a.unfinished-*')
    assert (kept / 'run.log').read_text() == 'cut off' and result(stubs, 'a')['exit_code'] == 0
    campaign.main(['status', '--out', str(stubs.out)])
    assert '1 done, 0 failed, 0 unfinished, 1 missing' in capsys.readouterr().out


def test_time_limit_defers_what_does_not_fit(stubs, capsys):
    runs = [stub_run('long', estimate=100), stub_run('short', estimate=10)]
    assert stubs(runs, '--time-limit', '50') == 0
    assert stubs.order() == ['short'] and not (stubs.out / 'long').exists()
    assert 'long: deferred' in capsys.readouterr().out
    assert stubs(runs, '--time-limit', '50', '--scale', '0.1') == 0
    assert stubs.order() == ['short', 'long']


def test_timeout_ends_the_run(stubs):
    t0 = time.monotonic()
    assert stubs([stub_run('a', '--sleep 60', timeout=1.5), stub_run('b')]) == 1
    assert time.monotonic() - t0 < 30
    r = result(stubs, 'a')
    assert r['exit_code'] == 124 and r['timeout_s'] == 1.5
    assert 'stopped after 1.5 s' in (stubs.out / 'a' / 'run.log').read_text()
    assert result(stubs, 'b')['exit_code'] == 0


def test_task_and_only_choose_the_runs(stubs):
    runs = [stub_run(n, estimate=t) for n, t in (('a', 3), ('b', 2), ('c', 1))] + [stub_run('x', group='v04')]
    assert stubs(runs, '--task', '2/2') == 0 and stubs.order() == ['b', 'c']
    assert stubs(runs, '--task', '1/2') == 0 and stubs.order() == ['b', 'c', 'a']
    with pytest.raises(SystemExit):
        stubs(runs, '--only', 'x')      # not in the group


@pytest.mark.parametrize('options', [['--task', '0/2'], ['--task', '3/2'], ['--task', '2'], ['--scale', '0'],
                                     ['--expect', 'nw-tifem']])
def test_bad_options_are_refused(stubs, options):
    with pytest.raises(SystemExit):
        stubs([stub_run('a')], *options)
    assert not stubs.out.exists()


def test_round_bar_runs_need_the_mesh_folder(stubs, tmp_path):
    runs = [stub_run('a', '--mesh MESH_DIR/bar.inp')]
    with pytest.raises(SystemExit):
        stubs(runs)
    assert stubs(runs, '--mesh-dir', str(tmp_path)) == 0
    assert f'--mesh {tmp_path.resolve()}/bar.inp' in result(stubs, 'a')['command']


def test_a_terminated_campaign_takes_the_driver_with_it(stubs, tmp_path):
    code = ('import sys\n'
            f'sys.path.insert(0, {str(TOOLS)!r})\n'
            'import campaign\nfrom pathlib import Path\n'
            f'campaign.TOOLS = Path({str(tmp_path / "tools")!r})\n'
            f'campaign.identity = lambda: {IDENT!r}\n'
            'campaign.RUNS = [campaign.Run("a", "signed", "V07", 1, ("stub.py", "--sleep", "60"))]\n'
            f'campaign.main(["run", "--group", "signed", "--out", {str(stubs.out)!r}])\n')
    p = subprocess.Popen([sys.executable, '-c', code], stdout=subprocess.DEVNULL)
    marker = stubs.out / 'order.txt'
    end = time.monotonic() + 30
    while not marker.exists() and time.monotonic() < end:
        time.sleep(0.05)
    assert marker.exists()
    p.send_signal(signal.SIGTERM)
    assert p.wait(30) == 143
    left = subprocess.run(['ps', '-A', '-o', 'command'], capture_output=True, text=True, check=True).stdout
    assert str(stubs.out / 'a') not in left
    assert campaign.state(stubs.out / 'a') == 'unfinished'


# The build ------------------------------------------------------------------------------------

def test_expected_versions(stubs, monkeypatch, capsys):
    runs = [stub_run('a')]
    assert stubs(runs, '--expect', 'nw-tifem=0.9.0', '--expect', 'nw_engine==0.2.0') == 0
    for change, options, text in (({}, ['--expect', 'nw-tifem=0.8.0'], 'nw-tifem is 0.9.0, expected 0.8.0'),
                                  ({}, ['--expect', 'nw-tipf=1.0'], 'nw-tipf is not installed, expected 1.0'),
                                  (dict(outside={'tifem': '/src/tifem/__init__.py'}), ['--expect', 'nw-tifem=0.9.0'],
                                   'tifem does not come from site-packages: /src/tifem/__init__.py'),
                                  (dict(engine_commit=None, engine_error='ImportError'),
                                   ['--expect', 'nw-tifem=0.9.0'], 'the engine does not load: ImportError')):
        monkeypatch.setattr(campaign, 'identity', lambda change=change: {**IDENT, **change})
        with pytest.raises(SystemExit) as stop:
            stubs([stub_run('b')], *options)
        assert stop.value.code == 2 and text in capsys.readouterr().err
    assert not (stubs.out / 'b').exists()


@pytest.mark.skipif(importlib.util.find_spec('taichi') is None, reason='engine not installed')
def test_identity_reads_the_installed_engine():
    from importlib import metadata
    ident = campaign.identity()
    assert ident['engine_error'] is None and len(ident['engine_commit']) >= 7
    assert isinstance(ident['capabilities_version'], int)
    assert ident['packages']['nw-engine'] == metadata.version('nw-engine')


def test_identity_reports_a_source_tree(tmp_path, monkeypatch):
    (tmp_path / 'tifem').mkdir()
    (tmp_path / 'tifem' / '__init__.py').write_text('')
    monkeypatch.setenv('PYTHONPATH', os.pathsep.join([str(tmp_path), os.environ.get('PYTHONPATH', '')]))
    where = campaign.identity()['outside']['tifem']
    assert Path(where).resolve() == (tmp_path / 'tifem' / '__init__.py').resolve()


def test_status_warns_about_different_builds(stubs, monkeypatch, capsys):
    runs = [stub_run('a'), stub_run('b')]
    stubs(runs, '--only', 'a')
    monkeypatch.setattr(campaign, 'identity', lambda: {**IDENT, 'engine_commit': 'other'})
    stubs(runs)
    capsys.readouterr()
    campaign.main(['status', '--out', str(stubs.out), '--group', 'signed'])
    assert '2 different builds' in capsys.readouterr().out


# Pilots ---------------------------------------------------------------------------------------

@pytest.mark.parametrize('name, case, mesh', [('n03_hex8_L2', 'N03', 'N03'), ('n04_pilot_hex8_L1', 'N04_pilot', 'N04'),
                                              ('v01_hex20_L1', 'V01', 'V01'), ('n01_tet4_L1', 'N01', 'N01')])
def test_pilot_folders_hold_their_own_mesh_and_deck(tmp_path, name, case, mesh):
    run = next(r for r in campaign.RUNS if r.name == name)
    root = tmp_path / name
    root.mkdir()
    before = {p: p.stat().st_mtime_ns for d in ('inputs', 'meshes') for p in (KIT / d).iterdir()}
    assert campaign.prepare(run, root, campaign.commands(run, root, 'cpu')[0]) == 0
    assert not (root / 'inputs').is_symlink() and not (root / 'meshes').is_symlink()
    assert [p.name for p in (root / 'inputs').iterdir()] == [f'{case}.yaml']
    assert [p.name for p in (root / 'meshes').iterdir()] == [f'{mesh}.inp']
    deck = yaml.safe_load((root / 'inputs' / f'{case}.yaml').read_text())
    kit = yaml.safe_load((KIT / 'inputs' / f'{case}.yaml').read_text())
    assert deck['output'] == kit['output'] and deck['output']['format'] == 'npz'
    assert (root / deck['mesh']['file']).is_file()
    assert before == {p: p.stat().st_mtime_ns for d in ('inputs', 'meshes') for p in (KIT / d).iterdir()}


def test_quadrature_tangent_reaches_the_level_32_deck():
    run = next(r for r in campaign.RUNS if r.name == 'n01_tet4_L32')
    assert run.build == ('build_tet.py', '32', '--type', 'tet4', '--case', 'N01', '--tangent', 'quadrature')


def test_a_failed_build_is_a_failed_run(stubs):
    (campaign.TOOLS / 'build_tet.py').write_text('import sys\nprint("no mesh")\nsys.exit(5)\n')
    assert stubs([stub_run('a', build=('build_tet.py', '1'))]) == 1
    r = result(stubs, 'a')
    assert r['exit_code'] == 5 and r['exit_codes'] == dict(build=5) and r['run_folder'] is None
    assert (stubs.out / 'a' / 'build.log').read_text() == 'no mesh\n'
