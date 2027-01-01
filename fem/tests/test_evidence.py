"""The committed evidence of the signed cases, and the tool that writes it."""
import csv
import getpass
import hashlib
import json
import lzma
import re
import socket
from pathlib import Path

import pytest

import build_evidence as be
from vvlib import evidence as ev
from vvlib import v01
from vvlib.evidence_cases import CASES, Context, v01_sizes

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'evidence'
PAGES = [ROOT.parent / 'README.md', ROOT / 'README.md', *sorted(EVIDENCE.glob('*/README.md'))]
FILES = [p for p in sorted(EVIDENCE.rglob('*')) if p.is_file()]
PICTURES = ('.png', '.jpg')
HOST = re.compile(r'(?<![\w.-])(?:n|gpu|login)\d{2,}(?![\w-])')


def text_of(path):
    return lzma.decompress(path.read_bytes()).decode() if path.suffix == '.xz' else path.read_text()


def own_names():
    """Names of this machine and its user, which would show up in evidence built here."""
    names = {getpass.getuser(), socket.gethostname(), socket.gethostname().split('.')[0], Path.home().name}
    return {n for n in names if len(n) > 4 and n.lower() not in ('admin', 'runner', 'ubuntu', 'localhost')}


@pytest.fixture(scope='module')
def contexts():
    return {case: be.read(case, EVIDENCE / case) for case in CASES}


# The committed files -------------------------------------------------------------------------------

def test_nothing_private_in_the_evidence_and_front_pages():
    for path in [*PAGES[:2], *FILES]:
        if path.suffix not in PICTURES:
            text = text_of(path)
            assert ev.leaks(text, own_names()) == [], path
            assert HOST.findall(text) == [], path


def test_pictures_carry_no_text_and_keep_their_size():
    from PIL import Image
    for path in FILES:
        if path.suffix in PICTURES:
            with Image.open(path) as image:
                assert not {'exif', 'comment', 'Software', 'Author', 'Title'} & set(image.info), path
                if path.stem == 'picture':
                    assert max(image.size) <= ev.MAX_PICTURE[0] and path.stat().st_size <= ev.MAX_PICTURE[1]


def test_every_signed_case_has_its_folder():
    signed = {c['Case'] for c in ev.claim_rows(ROOT / 'CLAIMS.md')}
    assert signed == set(CASES) == {p.name for p in EVIDENCE.iterdir() if p.is_dir()}
    for case in signed:
        folder = EVIDENCE / case
        assert {'README.md', 'results.csv', 'figure_data.csv', *CASES[case].figures} <= {p.name for p in folder.iterdir()}
        assert sorted(p.name for p in (folder / 'runs').iterdir()) == sorted(be.run_names(case))
        for run in (folder / 'runs').iterdir():
            names = {p.name.removesuffix('.xz') for p in run.iterdir()}
            assert names == {'metrics.csv', 'manifest.json', 'resolved.yaml', 'run.json'}


@pytest.mark.parametrize('case', CASES)
def test_results_equal_the_metrics(case, contexts):
    C = contexts[case]
    single = [r for r in C.results if '|' not in r['run']]
    assert single == ev.judged(C.metrics)
    pairs = [r for r in C.results if '|' in r['run']]
    if case == 'V08':       # the velocity records are not part of the evidence
        pairs = [r for r in pairs if r['quantity'] != 'probe_velocity_nrmse']
        source_free = [r for r in _v08_study_without_velocity(C)]
        assert pairs == source_free
    else:
        assert pairs == CASES[case].study(C)


def _v08_study_without_velocity(C):
    from vvlib import evidence_cases as cases
    original, cases.v08_velocity = cases.v08_velocity, lambda *_: []
    try:
        return cases.v08_study(C)
    finally:
        cases.v08_velocity = original


@pytest.mark.parametrize('case', CASES)
def test_the_page_follows_from_the_evidence(case, contexts):
    assert (EVIDENCE / case / 'README.md').read_text() == be.page(contexts[case], EVIDENCE / case)


def test_the_front_page_shows_the_table_of_the_tool():
    assert be.front_table() in PAGES[0].read_text()


def test_links_resolve():
    for page in PAGES:
        for target in re.findall(r'\]\(([^)\s]+)\)', page.read_text()):
            if not target.startswith(('https://', '#')):
                assert (page.parent / target.split('#')[0]).exists(), f'{page}: {target}'


def test_sizes():
    assert sum(p.stat().st_size for p in FILES) < ev.MAX_TOTAL
    for p in FILES:
        assert p.stat().st_size <= ev.MAX_FILE, p
        if p.name == 'figure_data.csv':
            assert len(ev.read_csv(p)) <= ev.MAX_ROWS


def test_the_claims_state_the_figures_of_the_evidence(contexts):
    claims = ev.claim_rows(ROOT / 'CLAIMS.md')
    for case, C in contexts.items():
        differences, _ = ev.compare_claims(case, CASES[case].claims(C), C.results, claims)
        assert differences == []


# The tool ------------------------------------------------------------------------------------------

def test_a_changed_claim_is_a_difference(contexts):
    claims = ev.claim_rows(ROOT / 'CLAIMS.md')
    C = contexts['N03']
    assert ev.compare_claims('N03', CASES['N03'].claims(C), C.results, claims)[0] == []
    for old, new in (('0.77', '0.78'), ('limit 0.5 K', 'limit 0.6 K'), ('0.13 K', '0.14 K')):
        changed = [dict(c, **{'Judged figures': c['Judged figures'].replace(old, new)}) for c in claims]
        assert len(ev.compare_claims('N03', CASES['N03'].claims(C), C.results, changed)[0]) == 1


def test_a_bound_is_compared_as_a_bound():
    claims = [{'Case': 'X', 'Claim': 'a', 'Judged figures': 'within 1e-10 % and at most 0.25 %'}]
    item = lambda pattern, v: [('a', 'x', pattern, [('run', v, None)], None, 'most')]  # noqa: E731
    count = lambda pattern, v: len(ev.compare_claims('X', item(pattern, v), [], claims)[0])  # noqa: E731
    assert [count(r'within (?P<v>1e-\d+)', v) for v in (9e-11, 1.2e-9)] == [0, 1]
    assert [count(r'at most (?P<v>[\d.]+)', v) for v in (0.2502, 0.26)] == [0, 1]


@pytest.mark.parametrize('element, level', [('tet4', 1), ('tet4', 2), ('hex20', 1), ('tet10', 2)])
def test_v01_element_sizes_are_those_of_the_meshes(element, level, contexts):
    import build_hex20
    import build_tet
    model = build_hex20.build('V01', level) if element == 'hex20' else build_tet.build('V01', level, element)
    C = contexts['V01']
    assert v01_sizes(C, element, [level])[0] == pytest.approx(v01.element_size(model.mesh, C.par['depth_m']), rel=1e-6)


def _campaign(tmp_path, yaml_extra='', manifest_hash=None):
    root = '/cluster/group-x/person-y/campaign/out/r1'
    run = tmp_path / 'r1' / 'runs' / 'N03' / 'cuda-1'
    run.mkdir(parents=True)
    text = f'mesh:\n  file: {root}/meshes/N03.inp\noutput:\n  directory: {root}/runs/N03/cuda-1/results\nx: 0.1\n{yaml_extra}'
    (run / 'resolved.yaml').write_text(text)
    (run / 'manifest.json').write_text(json.dumps(
        dict(resolved_input_sha256=manifest_hash or hashlib.sha256(text.encode()).hexdigest())))
    (run / 'metrics.csv').write_text('quantity,observed\nT,1.0\n')
    python, tools = '/cluster/group-x/person-y/env/bin/python', '/cluster/group-x/person-y/kit/tools'
    (tmp_path / 'r1' / 'result.json').write_text(json.dumps(dict(
        name='r1', case='N03', command=f'{python} {tools}/pilot.py N03 --backend cuda --root {root}',
        build_command=f'{python} {tools}/build_starters.py 4 --case N03 --out {root}', exit_code=0,
        exit_codes=dict(build=0, driver=0, evaluate=0), wall_s=1.5, start_time='2026-12-30T00:00:00+00:00',
        run_folder='runs/N03/cuda-1', host='machine77', gpu='GPU', packages={'nw-tifem': '0.9.0'}, engine_commit='abc')))
    return ev.Source(tmp_path, ['r1'])


def test_write_run_removes_paths_and_host(tmp_path):
    source = _campaign(tmp_path / 'in')
    ev.write_run(source, 'r1', tmp_path / 'evidence')
    out = tmp_path / 'evidence' / 'runs' / 'r1'
    assert (out / 'resolved.yaml').read_text() == ('mesh:\n  file: meshes/N03.inp\noutput:\n'
                                                   '  directory: runs/N03/cuda-1/results\nx: 0.1\n')
    run = json.loads((out / 'run.json').read_text())
    assert run['command'] == 'python tools/pilot.py N03 --backend cuda --root out/r1'
    assert run['build_command'] == 'python tools/build_starters.py 4 --case N03 --out out/r1'
    assert 'host' not in run


@pytest.mark.parametrize('extra', ['note: /cluster/other/file.txt\n', 'note: person-y\n', 'note: machine77\n', 'note: a.b@c.org\n'])
def test_write_run_refuses_what_is_left(tmp_path, extra):
    with pytest.raises(ValueError, match='still holds'):
        ev.write_run(_campaign(tmp_path / 'in', extra), 'r1', tmp_path / 'evidence')


def test_write_run_refuses_an_input_that_does_not_fit_its_hash(tmp_path):
    with pytest.raises(ValueError, match='hash'):
        ev.write_run(_campaign(tmp_path / 'in', manifest_hash='0' * 64), 'r1', tmp_path / 'evidence')


def test_long_inputs_are_packed_without_loss(tmp_path):
    extra = ''.join(f'n{i}: {i * 0.1!r}\n' for i in range(40000))
    ev.write_run(_campaign(tmp_path / 'in', extra), 'r1', tmp_path / 'evidence')
    packed = tmp_path / 'evidence' / 'runs' / 'r1' / 'resolved.yaml.xz'
    assert text_of(packed).endswith(extra) and packed.stat().st_size < ev.MAX_FILE


def test_leaks_spares_links_and_relative_paths():
    text = 'https://a.org/b/c/d.htm tools/vvlib/v01.py out/r1/runs J/m² (a/b) W/(m K) kg/m³'
    assert ev.leaks(text) == []
    assert ev.leaks('see /opt/x/y') == ['/opt/x/y']


def test_thin_keeps_samples_and_ends():
    x = [0.0, 0.1, 0.2, 5.0, 5.1, 10.0]
    kept, y = ev.thin(x, [10 * v for v in x], 3)
    assert kept[0] == 0.0 and kept[-1] == 10.0 and set(kept) <= set(x) and y == [10 * v for v in kept]


@pytest.mark.parametrize('value, digits, text', [(5.4600566, 3, '5.46'), (50.45, 3, '50.5'), (0.0076416, 3, '0.00764'), (0, 3, '0'),
                                                 (1.19946e-9, 2, '1.2e-9'), (9.996, 3, '10.0'), (94.2085, 4, '94.21')])
def test_sig(value, digits, text):
    assert ev.sig(value, digits) == text


def test_study_rows_judge_errors_and_orders():
    row = ev.study_row(('a', 'b'), 'q', 1.9, None, None, 'order_min', 1.8, minimum=True)
    assert row['run'] == 'a|b' and row['inside'] == 'true' and row['error'] == ''
    assert ev.study_row(('a', 'b'), 'q', 1.0, 2.0, 50.0, 'scalar_pct', 3)['inside'] == 'false'


def test_context_reads_only_complete_evidence(tmp_path):
    with pytest.raises(FileNotFoundError, match='runs missing'):
        be.read('N03', tmp_path)
    assert isinstance(be.read('N03', EVIDENCE / 'N03'), Context)
    assert list(csv.DictReader(open(EVIDENCE / 'N03' / 'results.csv')))[0]['run'] == 'n03_hex8_L1'
