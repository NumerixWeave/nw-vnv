"""SHA256SUMS names every file of the package."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ('cases', 'evidence', 'inputs', 'meshes', 'tests', 'tools')


def test_every_package_file_is_listed():
    listed = {line.split(None, 1)[1].strip() for line in (ROOT / 'SHA256SUMS').read_text().splitlines() if line.strip()}
    present = {p.relative_to(ROOT).as_posix() for f in FOLDERS for p in (ROOT / f).rglob('*')
               if p.is_file() and not any(q.startswith('.') or q == '__pycache__' for q in p.relative_to(ROOT).parts)}
    assert present - listed == set()
    assert {n for n in listed if not (ROOT / n).is_file()} == set()
