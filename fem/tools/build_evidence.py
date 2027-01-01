"""Write the evidence folders evidence/<case>/ of the signed cases from a campaign output folder.

  --from DIR      folder of the run folders (tools/campaign.py run --out DIR)
  --case CASE     this case only (repeatable); all signed cases without it
  --pictures DIR  also copy the rendered pictures poster_<case>.png of DIR, reduced in size
  --check         compare the judged figures of the evidence with those stated in CLAIMS.md and list
                  the differences (exit code 1 when there are any); without --from nothing is written
  --front         print the table of the signed cases for the front page

Per case: README.md (the text is in tools/vvlib/evidence_text/, the numbers are filled in), results.csv
(every judged quantity of every run), the figures with their data in figure_data.csv, and runs/<name>/
with metrics.csv, manifest.json, resolved.yaml and run.json of each run. Paths and host names are
removed; the numbers are those of the runs. The tool does not decide anything and does not change
CLAIMS.md. The figures need matplotlib, the pictures Pillow.

Examples:
  python tools/build_evidence.py --from out
  python tools/build_evidence.py --check
"""
import argparse
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign  # noqa: E402
from vvlib import evidence as ev  # noqa: E402
from vvlib.evidence_cases import CASES, Context  # noqa: E402

# The install package is not among the packages that campaign.py records.
INSTALL = 'numerixweave-engine==0.2.0'


def run_names(case):
    select = CASES[case].select or (lambda name: True)
    return [r.name for r in campaign.RUNS if r.case == case and select(r.name)]


def read(case, folder):
    """Context of a case from its evidence folder."""
    names = [n for n in run_names(case) if (folder / 'runs' / n).is_dir()]
    if names != run_names(case):
        raise FileNotFoundError(f'{case}: runs missing in the evidence: {", ".join(set(run_names(case)) - set(names))}')
    return Context(case, ev.spec_of(case), ev.load_metrics(folder, names), results=ev.read_csv(folder / 'results.csv'))


def install_line(runs):
    versions = {tuple(r['packages'][p] for p in ('nw-engine', 'nw-tifem')) for r in runs}
    if len(versions) != 1:
        raise ValueError('the runs come from different package versions')
    engine, tifem = versions.pop()
    return f'pip install {INSTALL} nw-engine=={engine} nw-tifem=={tifem} scipy pyyaml'


def page(C, folder):
    """README.md of a case from the files of its evidence folder."""
    runs = [json.loads((folder / 'runs' / n / 'run.json').read_text()) for n in C.metrics]
    recipe = CASES[C.case]
    return ev.fill(C.case, {'title': recipe.title, **common_values(C, runs, folder), **recipe.values(C)})


def common_values(C, runs, folder):
    """Values of the page that every case has."""
    case, first = C.case, runs[0]
    days = sorted({r['start_time'][:10] for r in runs})
    minutes = sum(r['wall_s'] for r in runs) / 60
    packed = sorted((folder / 'runs').glob('*/resolved.yaml.xz'))
    blocked = ev.not_computed(C.metrics, CASES[case].replaced)
    campaign_line = ev.wrap_command(['python', 'tools/campaign.py', 'run', '--out', 'out', '--only', *C.metrics])
    return dict(
        head=f'This case is signed: the person named in [CLAIMS.md](../../CLAIMS.md) has accepted the figures listed there against their '
             f'limits. The limits were proposed by this project. The runs were made on {ev_span(days)} with `nw-tifem` '
             f'{first["packages"]["nw-tifem"]} and `nw-engine` {first["packages"]["nw-engine"]}, each on one {first["gpu"]}, in double '
             f'precision.',
        repeat=f'From the folder `fem/` of this repository, with Python 3.12:\n\n```bash\n{install_line(runs)}\n{campaign_line}\n```\n\n'
               f'The first command installs the solver, the second makes {"the run" if len(runs) == 1 else f"all {len(runs)} runs"} and evaluates '
               f'{"it" if len(runs) == 1 else "each"}. The solver took {ev.sig(minutes, 2)} minutes in total on the GPU named above. '
               f'The option `--backend cpu` runs without a GPU; the figures on this page were not made that way.',
        rebuild=f'This page, the tables and the figures are written by `python tools/build_evidence.py --from out --case {case}`.',
        files='* `results.csv`: every judged quantity of every run with its reference, error and limit. A row that needs two runs names both.\n'
              '* `figure_data.csv`: the points drawn in the figures. Long records are thinned by leaving out samples; no value is changed.\n'
              '* `runs/<run>/metrics.csv`: all quantities taken from the run, also those without a limit. The word `NOT_RUN` in its status '
              'column means that the evaluation tool makes no decision; the decisions are in CLAIMS.md.\n'
              '* `runs/<run>/run.json`: commands, exit codes, time, date, GPU and package versions.\n'
              '* `runs/<run>/resolved.yaml`: the complete solver input of the run. Only its paths were changed: they are now relative to the '
              'folder of the run, `out/<run>/`.'
              + (f' {len(packed)} long files are packed as `resolved.yaml.xz` (unpack with `xz -d`).' if packed else '') + '\n'
              '* `runs/<run>/manifest.json`: SHA-256 hashes of the original files, among them `resolved.yaml` before its paths were changed. '
              'The hash of `resolved.yaml` here is therefore a different one.',
        not_computed='\n'.join(f'  * `{q}`{f" ({v})" if v else ""}: {why}.' for (q, v), why in blocked.items()))


def ev_span(days):
    return days[0] if len(days) == 1 else f'{days[0]} to {days[-1]}'


def build(case, source_folder, pictures):
    folder, recipe, names = ev.EVIDENCE / case, CASES[case], run_names(case)
    source = ev.Source(source_folder, names)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'runs').exists():
        shutil.rmtree(folder / 'runs')      # written by this tool; a run that left the campaign must not stay
    with ThreadPoolExecutor() as pool:      # packing the long inputs takes most of the time
        list(pool.map(lambda name: ev.write_run(source, name, folder), names))
    C = Context(case, ev.spec_of(case), ev.load_metrics(folder, names), source)
    C.results = ev.judged(C.metrics)
    C.results += recipe.study(C)
    ev.write_csv(folder / 'results.csv', ev.RESULT_COLUMNS, C.results)
    ev.write_csv(folder / 'figure_data.csv', ev.DATA_COLUMNS, ev.data_rows(recipe.series(C)))
    data = ev.read_data(folder / 'figure_data.csv')
    for name, panels in recipe.figures.items():
        ev.draw(folder / name, panels, data)
    if pictures is not None and recipe.poster:
        ev.write_picture(pictures / recipe.poster, folder / 'picture.jpg')
    text = page(C, folder)
    words = set().union(*(ev.private_words(source.results[n]) for n in names))
    for name, content in (('README.md', text), ('results.csv', (folder / 'results.csv').read_text())):
        bad = ev.leaks(content, words)
        if bad:
            raise ValueError(f'{case}: {name} holds {bad[0]!r}')
    (folder / 'README.md').write_text(text)
    big = [p.name for p in folder.rglob('*') if p.is_file() and p.stat().st_size > ev.MAX_FILE]
    if big:
        raise ValueError(f'{case}: larger than {ev.MAX_FILE} bytes: {", ".join(big)}')
    size = sum(p.stat().st_size for p in folder.rglob('*') if p.is_file())
    print(f'{case}: {len(names)} runs, {len(C.results)} judged rows, {size / 1e3:.0f} kB')


def worst(rows):
    """The judged row that uses most of its limit, with the share it uses."""
    def share(r):
        limit = float(r['limit'])
        if r['error_metric'] == 'order_min':
            return limit / float(r['observed'])
        return float(r['error']) / limit if limit else 0.0
    return max(rows, key=share)


UNITS = {'scalar_pct': ' %', 'nrmse_pct': ' %', 'drift_pct': ' %', 'peak_normalized_pct': ' %', 'abs_K': ' K'}
NAMES = {'finest_pair_change': 'change between the two finest levels', 'sigma_yy': 'stress error',
         'finest_pair_abs_change': 'change between the two finest levels', 'temperature_C': 'temperature error',
         'axial_stress': 'stress error', 'peeq': 'plastic strain error', 'unloading_slope': 'unloading slope error',
         'energy_norm_order': 'order in the energy norm', 'displacement_L2_order': 'order in the displacement',
         'bore_hoop_stress': 'hoop stress error', 'post_drive_energy_drift': 'energy drift',
         'free_face_first_peak_time': 'peak time error', 'free_face_first_peak_velocity': 'peak velocity error',
         'gauge_reflected_peak_velocity': 'reflected pulse error', 'initial_compliance': 'compliance error',
         'dissipated_energy': 'energy error', 'peak_force_change': 'change of the peak force',
         'free_face_arrival': 'shock arrival error', 'free_face_plateau': 'plateau velocity error',
         'spall_plane_z': 'spall plane error', 'probe_velocity_nrmse': 'velocity difference',
         'onset_time_change': 'change of the damage onset time', 'damage_energy_change': 'change of the damage energy'}


def front_table(root='fem/evidence'):
    """Table of the signed cases for the front page, from the evidence folders."""
    rows = []
    for case, recipe in CASES.items():
        C = read(case, ev.EVIDENCE / case)
        r = worst(recipe.front(C))
        if r['error_metric'] == 'order_min':
            figure = f'{NAMES[r["quantity"]]} {ev.sig(float(r["observed"]))} (at least {float(r["limit"]):g})'
        else:
            unit = UNITS.get(r['error_metric'], '')
            figure = f'{NAMES[r["quantity"]]} {ev.sig(float(r["error"]))}{unit} (limit {float(r["limit"]):g}{unit})'
        if case == 'V06a':          # a whole number of elements at its minimum leaves no margin
            zone = C.row('v06a_deck', 'process_zone_elements', 'at_peak')
            figure += f'; process zone {float(zone["observed"]):.0f} elements (at least {float(zone["reference"]):.0f})'
        rows.append((f'[{case}]({root}/{case}/README.md)', recipe.title, recipe.tests, recipe.kind, figure))
    return ev.table(('Case', 'Problem', 'What it tests', 'Reference', 'Worst judged figure and its limit'), rows)


def check(cases, claims_file=None):
    """Print the differences to CLAIMS.md; returns their number."""
    claims = ev.claim_rows(claims_file or ev.PACKAGE_ROOT / 'CLAIMS.md')
    count = 0
    for case in cases:
        C = read(case, ev.EVIDENCE / case)
        items = CASES[case].claims(C)
        differences, unstated = ev.compare_claims(case, items, C.results, claims)
        count += len(differences)
        print(f'{case}: {len(items)} statements compared, {len(differences)} differences')
        for line in differences:
            print('  difference:', line)
        for line in unstated:
            print('  not stated in CLAIMS.md:', line)
    return count


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('--from', dest='source', type=Path, default=None, metavar='DIR', help='campaign output folder')
    P.add_argument('--case', action='append', choices=list(CASES), default=[], help='this case only (repeatable)')
    P.add_argument('--pictures', type=Path, default=None, metavar='DIR', help='folder of the rendered pictures')
    P.add_argument('--check', action='store_true', help='compare with CLAIMS.md')
    P.add_argument('--front', action='store_true', help='print the table for the front page')
    a = P.parse_args(argv)
    if a.source is None and not (a.check or a.front):
        P.error('give --from, --check or --front')
    if a.source is None and a.pictures is not None:
        P.error('--pictures needs --from')
    cases = a.case or list(CASES)
    try:
        if a.source is not None:
            for case in cases:
                build(case, a.source, a.pictures)
        if a.front:
            print(front_table())
        return 1 if a.check and check(cases) else 0
    except (FileNotFoundError, ValueError) as e:
        P.error(str(e))


if __name__ == '__main__':
    sys.exit(main())
