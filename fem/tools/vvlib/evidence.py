"""Evidence folders of the signed cases: the parts that do not depend on the case.

A campaign output folder (tools/campaign.py run --out DIR) is reduced to small public files. Numbers
are copied as they are; only paths and host names are removed. The judged rows of a case are the rows
of its metrics.csv files that have a limit and a value, followed by the study rows of
evidence_cases.py (changes between two runs, convergence orders). The code never sets a decision.
"""
import csv
import hashlib
import json
import lzma
import math
import re
import shlex
from pathlib import Path

from .common import PACKAGE_ROOT, load_case, case_path

EVIDENCE = PACKAGE_ROOT / 'evidence'
TEXTS = Path(__file__).resolve().parent / 'evidence_text'
MAX_FILE = 500_000              # bytes; a longer resolved.yaml is stored as resolved.yaml.xz
MAX_TOTAL = 10_000_000
MAX_ROWS = 2000                 # rows of a figure_data.csv
MAX_PICTURE = (1000, 200_000)   # pixels, bytes
RESULT_COLUMNS = ('run', 'quantity', 'variant', 'position', 'reference', 'observed', 'units', 'error', 'error_metric',
                  'limit', 'inside')
DATA_COLUMNS = ('panel', 'series', 'x', 'y')

# A path from the root of a file system, not part of a URL or of a relative path.
ABSOLUTE = re.compile(r'(?<![\w.:/)\]}*~-])/(?:[\w.+-]+/)+[\w.+-]*|\b[A-Za-z]:\\\w')
EMAIL = re.compile(r'[\w.+-]+@[\w-]+\.[\w.-]+')
# Folder names that say nothing about a machine or a person.
PLAIN = {'home', 'data', 'work', 'scratch', 'users', 'runs', 'python', 'tools', 'projects'}


# Reading -----------------------------------------------------------------------------------------

def read_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, columns, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def number(cell):
    """Float of a CSV cell, None when it is empty."""
    return None if cell in ('', None) else float(cell)


def pick(rows, quantity, variant=None, position=None):
    """The only row of `quantity` (and variant, and start of the position); ValueError otherwise."""
    found = [r for r in rows if r['quantity'] == quantity and (variant is None or r['variant'] == variant)
             and (position is None or r['position'].startswith(position))]
    if len(found) != 1:
        raise ValueError(f'{len(found)} rows of {quantity} {variant or ""} {position or ""}, expected one')
    return found[0]


class Source:
    """The runs of one case in a campaign output folder."""

    def __init__(self, folder, names):
        self.folder, self.names = Path(folder), list(names)
        self.results = {}
        for name in self.names:
            path = self.folder / name / 'result.json'
            if not path.is_file():
                raise FileNotFoundError(f'run {name} has no result.json in the campaign folder')
            result = json.loads(path.read_text())
            if result['exit_code'] or any(result['exit_codes'].values()):
                raise ValueError(f'run {name} did not end well: exit codes {result["exit_codes"]}')
            self.results[name] = result

    def run_dir(self, name):
        return self.folder / name / self.results[name]['run_folder']

    def series(self, name, series):
        return read_csv(self.run_dir(name) / f'series_{series}.csv')


# Removal of paths and host names -------------------------------------------------------------------

def option(command, name):
    words = shlex.split(command)
    return words[words.index(name) + 1]


def public_command(command, root, name):
    """`python tools/x.py ... --root out/<name>` for a recorded command line."""
    words = shlex.split(command)
    if not Path(words[0]).name.startswith('python') or '/tools/' not in words[1]:
        raise ValueError(f'run {name}: unexpected command')
    out = ['python', 'tools/' + words[1].rsplit('/tools/', 1)[1]]
    out += [f'out/{name}' + w[len(root):] if w == root or w.startswith(root + '/') else w for w in words[2:]]
    return shlex.join(out)


def private_words(result):
    """Host name of a run and the folder names above its output folder that could name a machine,
    a project or a person."""
    root = Path(option(result['command'], '--root'))
    parts = {p for w in shlex.split(result['command'])[:2] + [str(root.parent)] for p in Path(w).parts}
    words = {p for p in parts if len(p) > 3 and p.lower() not in PLAIN and not p.endswith('.py')}
    return words | ({result['host']} if result.get('host') else set())


def leaks(text, words=()):
    """What must not be published in `text`: absolute paths, e-mail addresses and the given words."""
    found = [m.group(0) for m in ABSOLUTE.finditer(text)] + [m.group(0) for m in EMAIL.finditer(text)]
    if words:
        found += re.findall(rf'(?<![\w-])(?:{"|".join(map(re.escape, sorted(words)))})(?![\w-])', text)
    return found


def run_json(result):
    """result.json reduced to what a reader needs to judge and repeat the run."""
    root, name = option(result['command'], '--root'), result['name']
    build = result['build_command']
    return dict(name=name, case=result['case'], command=public_command(result['command'], root, name),
                build_command=None if build is None else public_command(build, root, name),
                exit_codes=result['exit_codes'], wall_s=result['wall_s'], start_time=result['start_time'],
                gpu=result['gpu'], packages=dict(sorted(result['packages'].items())),
                engine_commit=result['engine_commit'])


def write_run(source, name, out):
    """Write runs/<name>/ of the evidence folder `out`. The hash in manifest.json must fit the original
    resolved.yaml, so that the published copy differs from the recorded input by its paths only."""
    result, run_dir, target = source.results[name], source.run_dir(name), Path(out) / 'runs' / name
    target.mkdir(parents=True)
    raw = (run_dir / 'resolved.yaml').read_bytes()
    manifest = (run_dir / 'manifest.json').read_text()
    if hashlib.sha256(raw).hexdigest() != json.loads(manifest)['resolved_input_sha256']:
        raise ValueError(f'run {name}: resolved.yaml does not fit the hash in manifest.json')
    root = option(result['command'], '--root')
    files = {'metrics.csv': (run_dir / 'metrics.csv').read_bytes().decode(), 'manifest.json': manifest,
             'resolved.yaml': raw.decode().replace(root + '/', ''),
             'run.json': json.dumps(run_json(result), indent=2) + '\n'}
    for file, text in files.items():
        bad = leaks(text, private_words(result))
        if bad:
            raise ValueError(f'run {name}: {file} still holds {bad[0]!r}')
        data = text.encode()
        if file == 'resolved.yaml' and len(data) > MAX_FILE:
            file, data = file + '.xz', lzma.compress(data)
        (target / file).write_bytes(data)


# Judged rows ---------------------------------------------------------------------------------------

def load_metrics(folder, names):
    """{run name: rows of metrics.csv} from the runs/ folder of an evidence folder."""
    return {n: read_csv(Path(folder) / 'runs' / n / 'metrics.csv') for n in names}


def judged(metrics):
    """Rows of results.csv from the metrics of the runs: every row with a limit and a value."""
    return [dict(run=name, quantity=r['quantity'], variant=r['variant'], position=r['position'],
                 reference=r['reference'], observed=r['observed'], units=r['units'], error=r['error'],
                 error_metric=r['error_metric'], limit=r['threshold'], inside=r['within_limit'])
            for name, rows in metrics.items() for r in rows if r['threshold'] and r['observed']]


def study_row(runs, quantity, observed, reference, error, error_metric, limit, variant='', position='', units='',
              minimum=False):
    """A judged row that needs two runs. `minimum`: the observed value must reach the limit."""
    cell = lambda v: '' if v is None else repr(float(v))  # noqa: E731
    inside = observed >= limit if minimum else error <= limit
    return dict(run='|'.join(runs), quantity=quantity, variant=variant, position=position, reference=cell(reference),
                observed=cell(observed), units=units, error=cell(error), error_metric=error_metric, limit=repr(float(limit)),
                inside='true' if inside else 'false')


def not_computed(metrics, replaced):
    """{(quantity, variant): reason} of the rows the extraction could not compute, without the
    quantities in `replaced`, which the study rows give."""
    out = {}
    for rows in metrics.values():
        for r in rows:
            if r['note'].startswith('blocked: ') and r['quantity'] not in replaced:
                out.setdefault((r['quantity'], r['variant']), r['note'][9:].split('; element')[0])
    return out


# Text ----------------------------------------------------------------------------------------------

def sig(x, digits=3):
    """x with `digits` significant digits, small and large values as 1.2e-9."""
    if x == 0:
        return '0'
    if 1e-3 <= abs(x) < 1e6:
        text = f'{x:.{max(0, digits - 1 - math.floor(math.log10(abs(float(f"{x:.{digits - 1}e}")))))}f}'
        return text
    mantissa, exponent = f'{x:.{digits - 1}e}'.split('e')
    return f'{mantissa}e{int(exponent)}'


def shown(row, digits=3, key='error', scale=1.0):
    """A value of a judged row for a table, marked when the row is outside its limit."""
    return sig(float(row[key]) * scale, digits) + ('' if row['inside'] == 'true' else ' (outside)')


def table(head, rows):
    lines = ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in [head, ['---'] * len(head), *rows]]
    return '\n'.join(lines)


def inside_from(rows_by_level):
    """The coarsest level from which this and every finer level is inside the limit, None without one.
    `rows_by_level` is {level: judged row}."""
    level = None
    for k in sorted(rows_by_level, reverse=True):
        if rows_by_level[k]['inside'] != 'true':
            break
        level = k
    return level


def wrap_command(words, width=100):
    """A command over several lines, with a backslash at the line ends."""
    lines, line = [], ''
    for w in words:
        if line and len(line) + 1 + len(w) > width:
            lines.append(line + ' \\')
            line = '    ' + w
        else:
            line = f'{line} {w}' if line else w
    return '\n'.join([*lines, line])


def fill(case, values):
    """The page of a case: evidence_text/<case>.md with its {names} replaced."""
    return (TEXTS / f'{case}.md').read_text().format_map(values)


# Figure --------------------------------------------------------------------------------------------

def thin(x, y, n):
    """At most n samples of a series, evenly spread over x, first and last kept. No value is changed."""
    if len(x) <= n:
        return list(x), list(y)
    keep, k = [], 0
    for i in range(n):
        target = x[0] + (x[-1] - x[0]) * i / (n - 1)
        while k < len(x) - 1 and x[k] < target:
            k += 1
        if not keep or k > keep[-1]:
            keep.append(k)
    return [x[k] for k in keep], [y[k] for k in keep]


def data_rows(series):
    """Rows of figure_data.csv from [(panel, series, x values, y values)]."""
    rows = [dict(panel=p, series=s, x=repr(float(a)), y=repr(float(b))) for p, s, x, y in series for a, b in zip(x, y)]
    if len(rows) > MAX_ROWS:
        raise ValueError(f'{len(rows)} rows of figure data, at most {MAX_ROWS}')
    return rows


def read_data(path):
    """{panel: {series: (x, y)}} of a figure_data.csv."""
    out = {}
    for r in read_csv(path):
        x, y = out.setdefault(r['panel'], {}).setdefault(r['series'], ([], []))
        x.append(float(r['x']))
        y.append(float(r['y']))
    return out


COLOURS = ('#0072B2', '#D55E00', '#009E73', '#CC79A7', '#56B4E9', '#E69F00')
MARKERS = ('o', 's', '^', 'D', 'v', 'P')
LIMIT, REFERENCE = '#B00020', '#222222'


def draw(path, panels, data):
    """Draw the panels side by side. `panels` is [(name of the panel in the data, options)] with the
    options title, xlabel, ylabel, logx, logy, xticks ({position: label}), ylim, xlim, lines (series
    drawn without markers), legend (matplotlib location) and widths."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import ticker
    with plt.rc_context({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.titlesize': 10.5, 'legend.fontsize': 8.5, 'font.family': 'DejaVu Sans'}):
        fig, axes = plt.subplots(1, len(panels), figsize=(8.4, 3.9), squeeze=False,
                                 gridspec_kw=dict(width_ratios=[o.get('width', 1) for _, o in panels]))
        for ax, (name, o) in zip(axes[0], panels):
            k = 0
            for series, (x, y) in data[name].items():
                if series.startswith('limit') or series.startswith('gate'):
                    ax.plot(x, y, color=LIMIT, ls='--', lw=1.4, label=series, zorder=1)
                elif series.startswith('reference'):
                    ax.plot(x, y, color=REFERENCE, ls=(0, (4, 2)) if 'corrected' not in series else ':', lw=1.4,
                            label=series[len('reference: '):], zorder=3)
                else:
                    line = series in o.get('lines', ()) or len(x) > 40
                    ax.plot(x, y, color=COLOURS[k % len(COLOURS)], lw=1.5, marker=None if line else MARKERS[k % len(MARKERS)],
                            ls='none' if series in o.get('points', ()) else '-', ms=5.5, label=series, zorder=2)
                    k += 1
            ax.set(title=o['title'], xlabel=o['xlabel'], ylabel=o['ylabel'])
            if o.get('logx'):
                ax.set_xscale('log')
            if o.get('logy'):
                ax.set_yscale('log')
                low, high = (math.log10(v) for v in ax.get_ylim())
                if high - low < 2.5:        # few powers of ten: label 1, 2 and 5 as plain numbers
                    ax.yaxis.set_major_locator(ticker.LogLocator(subs=(1, 2, 5)))
                    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f'{v:g}'))
                    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
            if 'xticks' in o:
                ax.set_xticks(list(o['xticks']), list(o['xticks'].values()))
                ax.tick_params(axis='x', which='minor', bottom=False)
                ax.tick_params(axis='x', labelsize=o.get('ticksize', 10))
                ax.xaxis.set_minor_formatter(ticker.NullFormatter())
            if 'ylim' in o:
                ax.set_ylim(o['ylim'])
            if 'xlim' in o:
                ax.set_xlim(o['xlim'])
            ax.grid(True, color='#dddddd', lw=0.6)
            ax.set_axisbelow(True)
            if o.get('legend', 'best'):
                ax.legend(loc=o.get('legend', 'best'), frameon=True, framealpha=0.9, edgecolor='none')
        fig.tight_layout()
        fig.savefig(path, dpi=170, metadata={'Software': None})
        plt.close(fig)


def write_picture(poster, out):
    """Copy a rendered picture as picture.jpg within the size limits, without its metadata."""
    from PIL import Image
    side, size = MAX_PICTURE
    with Image.open(poster) as image:
        image = image.convert('RGB')
        image.thumbnail((side, side), Image.LANCZOS)
        for quality in range(90, 40, -5):
            image.save(out, 'JPEG', quality=quality, optimize=True)
            if out.stat().st_size <= size:
                return
    raise ValueError(f'{Path(poster).name} does not fit in {size} bytes')


# Comparison with CLAIMS.md ---------------------------------------------------------------------------

def claim_rows(path):
    """The signed claims as dicts with the column names of the table in CLAIMS.md."""
    lines = [x for x in Path(path).read_text().splitlines() if x.startswith('|')]
    cells = [[c.strip() for c in x.strip('|').split('|')] for x in lines]
    return [dict(zip(cells[0], c)) for c in cells[2:]]


def _printed(text):
    """[(value, half of the last printed digit)] of '1.82, 0.77' or '1e-10'."""
    out = []
    for word in re.findall(r'[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?', text):
        mantissa, _, exponent = word.partition('e')
        digits = len(mantissa.partition('.')[2])
        out.append((float(word), 0.5 * 10.0 ** (int(exponent or 0) - digits)))
    return out


def compare_claims(case, items, results, claims):
    """(differences, judged quantities no claim states) of one case, as lines of text. An item is
    (start of the claim, label, pattern, values, limit, mode): the group `v` of the pattern holds the
    figures, the group `limit` the limit with its unit; values are (run, number, judged row or None);
    mode 'each' compares number by number to the printed digits, 'most' takes the figure as a bound,
    'zero' wants every value to be 0."""
    differences, stated = [], set()
    for claim, label, pattern, values, limit, mode in items:
        stated |= {(r['quantity'], r['variant']) for _, _, r in values if r is not None}
        rows = [c for c in claims if c['Case'] == case and c['Claim'].startswith(claim)]
        found = re.search(pattern, rows[0]['Judged figures']) if len(rows) == 1 else None
        if found is None:
            differences.append(f'{case}: {label}: not found in CLAIMS.md')
            continue
        printed = _printed(found.group('v'))
        if mode == 'most':
            bound, half = printed[0]
            # A bound with one digit after the power of ten (1e-10) is taken as it stands.
            half = 0.0 if 'e' in found.group('v') else half
            over = [(run, v) for run, v, _ in values if abs(v) > bound + half * (1 + 1e-9)]
            if over:
                run, v = max(over, key=lambda x: abs(x[1]))
                differences.append(f'{case}: {label}: CLAIMS.md at most {found.group("v")}, evidence {v:.4g} ({run})')
        elif mode == 'zero':
            differences += [f'{case}: {label}: evidence {v:.4g} ({run})' for run, v, _ in values if v != 0]
        elif len(printed) != len(values):
            differences.append(f'{case}: {label}: CLAIMS.md has {len(printed)} figures, evidence {len(values)}')
        else:
            for (want, half), (run, v, _) in zip(printed, values):
                if abs(v - want) > half * (1 + 1e-9):
                    differences.append(f'{case}: {label}: CLAIMS.md {want:g}, evidence {v:.5g} ({run})')
        if limit is not None:
            have = found.group('limit')
            if have.split() != f'{limit[0]:g} {limit[1]}'.split():
                differences.append(f'{case}: {label}: limit in CLAIMS.md {have}, in the case file {limit[0]:g} {limit[1]}')
    open_rows = {}
    for r in results:
        key = (r['quantity'], r['variant'])
        if key not in stated:
            open_rows.setdefault(key, []).append(r)
    unstated = []
    for (quantity, variant), rows in open_rows.items():
        out = sum(r['inside'] != 'true' for r in rows)
        unstated.append(f'{case}: {quantity} {variant}'.rstrip() + f': {len(rows)} judged rows, {out} outside the limit')
    return differences, unstated


def spec_of(case):
    return load_case(case_path(case))
