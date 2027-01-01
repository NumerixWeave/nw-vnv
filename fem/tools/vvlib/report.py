"""Write metrics.csv and manifest.json into a run folder in the layout of templates/.

The code never sets a decision: every row and the manifest carry status NOT_RUN until a reviewer
changes them. metrics.csv has the template columns followed by within_limit and note.
"""
import csv
import datetime
import hashlib
import json
import re
from pathlib import Path

from .common import PACKAGE_ROOT, case_path
from .io import read_yaml, results_dir

STATUS = 'NOT_RUN'


def template_columns():
    with open(PACKAGE_ROOT / 'templates' / 'metrics.csv', newline='') as f:
        return next(csv.reader(f))


def _cell(v):
    if v is None:
        return ''
    if isinstance(v, bool):
        return 'true' if v else 'false'
    if isinstance(v, (list, tuple, dict)):
        return json.dumps(v)
    return repr(float(v)) if isinstance(v, float) else str(v)


def write_metrics(run_dir, case_id, run_id, rows):
    """Write <run_dir>/metrics.csv and return its path. Each row carries its own `source`."""
    cols = template_columns() + ['within_limit', 'note']
    path = Path(run_dir) / 'metrics.csv'
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            out = {k: '' for k in cols}
            out.update({k: _cell(v) for k, v in r.items() if k in cols})
            out.update(case_id=case_id, run_id=run_id, status=STATUS)
            w.writerow(out)
    return path


def write_series(run_dir, series):
    """Write each named series (a list of dicts with the same keys) to <run_dir>/series_<name>.csv
    and return the paths. Empty series are skipped."""
    paths = []
    for name, rows in series.items():
        if not rows:
            continue
        path = Path(run_dir) / f'series_{name}.csv'
        with open(path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            for r in rows:
                w.writerow({k: _cell(v) for k, v in r.items()})
        paths.append(path)
    return paths


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sha256_tree(path):
    """Hash of the relative paths and contents of all files under path, in sorted order."""
    h = hashlib.sha256()
    root = Path(path)
    for p in sorted(q for q in root.rglob('*') if q.is_file()):
        h.update(str(p.relative_to(root)).encode() + b'\0')
        h.update(sha256_file(p).encode())
    return h.hexdigest()


def deviation_ids(deck_name):
    """Ids in DEVIATIONS.md that apply to a run of inputs/<deck_name>.yaml: rows whose file column
    is that deck (a remark may follow after a space) or names its extractor
    tools/vvlib/<deck_name in lower case>.py or its case cases/<case>, and baseline-wide rows (file
    column starting with BASELINE.md, or effect column starting with 'All cases')."""
    path = PACKAGE_ROOT / 'DEVIATIONS.md'
    if not path.exists():
        return []
    deck = f'inputs/{deck_name}.yaml'
    extractor = re.escape(f'tools/vvlib/{deck_name.lower()}.py')
    case = re.escape(f'cases/{case_path(deck_name).stem}')
    # Whole names only: cases/V04 does not match cases/V04x or cases/V04-b.
    named = re.compile(rf'(?<![\w./-])(?:{extractor}|{case}(?:\.yaml)?)(?![\w.-])')
    ids = []
    for line in path.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        if len(cells) < 3 or not re.fullmatch(r'DEV-\d+', cells[0]):
            continue
        effect = cells[5] if len(cells) > 5 else ''
        if (cells[2] == deck or cells[2].startswith((deck + ' ', 'BASELINE.md')) or named.search(cells[2])
                or effect.lower().startswith('all cases')):
            ids.append(cells[0])
    return ids


def _union(a, b):
    out = list(a or [])
    return out + [x for x in b if x not in out]


def check_not_reviewed(run_dir):
    """Raise RuntimeError when <run_dir>/manifest.json exists with a status other than NOT_RUN,
    that is, after a reviewer has set a decision. Call before writing any file into the run folder."""
    path = Path(run_dir) / 'manifest.json'
    if path.exists():
        status = json.loads(path.read_text()).get('status')
        if status != STATUS:
            raise RuntimeError(f'{path} has status {status}; not overwritten')


def write_manifest(run_dir, case_id, deck_name, extraction, case_file, mesh_file):
    """Write <run_dir>/manifest.json in the layout of templates/manifest.json. An existing manifest
    with status NOT_RUN is merged: fields it holds that the extraction does not compute (solver and
    engine commits, hardware, timings and so on) are kept, a date already set is kept, and warnings
    and deviation ids are added to its lists. Deviation ids are those of deviation_ids(deck_name)
    plus any the extraction lists under 'deviation_ids' for this run (a variant that only some runs
    use). A manifest whose status a reviewer has changed is not overwritten (RuntimeError)."""
    run_dir = Path(run_dir)
    path = run_dir / 'manifest.json'
    m = json.loads((PACKAGE_ROOT / 'templates' / 'manifest.json').read_text())
    check_not_reviewed(run_dir)
    if path.exists():
        m.update(json.loads(path.read_text()))
    deck = read_yaml(run_dir / 'resolved.yaml')
    backend = run_dir.name.split('-', 1)[0]
    m.update(
        case_id=case_id, run_id=run_dir.name, status=STATUS,
        claim=read_yaml(case_file).get('claim'),
        case_sha256=sha256_file(case_file),
        resolved_input_sha256=sha256_file(run_dir / 'resolved.yaml'),
        mesh_sha256=sha256_file(mesh_file),
        reference_sha256=sha256_file(PACKAGE_ROOT / 'tools' / 'reference.py'),
        date_utc=m.get('date_utc') or datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        backend_requested=m.get('backend_requested') or (backend if backend in ('cpu', 'cuda') else None),
        precision=deck.get('optimization', {}).get('ti_type', m.get('precision')),
        element_type=deck['mesh'].get('element_type'),
        quadrature=deck['mesh'].get('integration'),
        warnings=_union(m.get('warnings'), extraction.get('warnings', [])),
        deviation_ids=_union(_union(m.get('deviation_ids'), deviation_ids(deck_name)),
                             extraction.get('deviation_ids', [])),
        raw_output_sha256=sha256_tree(results_dir(run_dir)))
    path.write_text(json.dumps(m, indent=2) + '\n')
    return path
