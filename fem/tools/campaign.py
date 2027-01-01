"""Run every V&V case once on one build, on a SLURM cluster with one GPU per job.

  list    the runs: name, group, case, estimated seconds on a GB10, command
  run     the runs of the given groups (or the named ones), one after another
  status  which runs under --out are done, failed, unfinished (cut off or still going) or missing

Each run has its own folder DIR/<name>/, which the driver gets as --root: links to the kit's inputs/,
cases/ and meshes/ (copies where links do not work), runs/<case>/<stamp>/ from the driver, build.log,
run.log, evaluation.txt and result.json. A pilot first builds its mesh and deck there, so its inputs/ and
meshes/ are plain folders. result.json is written last; without it the run did not end.

A repeated `run` skips the runs that have a result (--retry-failed repeats the failed ones). A folder
without result.json is moved aside to <name>.unfinished-<time>, a failed one to <name>.failed-<time>,
and the run starts again. A folder cannot tell a cut-off run from one that is still going: do not give the
same run to two jobs at a time. --task K/N shares the runs over N jobs without overlap; the shares depend
only on the groups, names and N, so a resubmitted job gets the same runs.

A run fails when its build or its driver ends with an exit code other than 0 (124: timeout). A failed
evaluation is reported and recorded but does not make the run a failed one. Exit code of `run`: 0, 1 when
a run of the share failed now or earlier, 2 when it refused to start.

The direct solver runs need the cuDSS library on CUDA (TI_CUDSS_LIBRARY). The v04 runs read
round_bar_c32.inp, round_bar_c32_hex20.inp, ... from --mesh-dir (tools/mesh_v04.py writes them).
Standard library and PyYAML only.

Examples:
  python tools/campaign.py list --group v06a
  python tools/campaign.py run --out out --group signed --group n05 --task 1/4 --time-limit 42900
  python tools/campaign.py run --out out --only v07_h4 --backend cpu
  python tools/campaign.py status --out out
"""
import argparse
import datetime
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

TOOLS = Path(__file__).resolve().parent
KIT = TOOLS.parent
MESH_DIR = 'MESH_DIR'   # stands for --mesh-dir in the commands below
KILL_WAIT_S = 10


@dataclass(frozen=True)
class Run:
    """One run. `command` and `build` are a tool and its options, without --backend, --root and --out."""
    name: str
    group: str
    case: str
    estimate: float     # seconds on a GB10
    command: tuple
    build: tuple = None
    timeout: float = None


def _runs():
    runs = []

    def add(name, group, case, estimate, command, **more):
        runs.append(Run(name, group, case, estimate, tuple(command.split()), **more))

    def pilot(case, mesh, level, estimate, options=''):
        tool = {'hex8': 'build_starters.py', 'hex20': 'build_hex20.py'}.get(mesh, f'build_tet.py --type {mesh}')
        tool, *kind = tool.split()
        add(f'{case.lower()}_{mesh}_L{level}', 'signed', case, estimate, f'pilot.py {case}',
            build=(tool, str(level), *kind, '--case', case, *options.split()))

    # Cases with signed claims.
    for case, times in (('N03', (51, 51, 51, 52)), ('V01', (8, 8, 8, 8)), ('N01', (8, 8, 9, 15)),
                        ('V03', (12, 24, 70, 246))):
        for level, t in zip((1, 2, 4, 8), times):
            pilot(case, 'hex8', level, t)
    pilot('N04_pilot', 'hex8', 1, 15)
    for case, mesh, times in (('V01', 'hex20', (32, 32, 33, 39)), ('N01', 'hex20', (33, 33, 39, 115)),
                              ('N01', 'tet4', (5, 5, 6, 13)), ('N01', 'tet10', (10, 11, 18, 118)),
                              ('V01', 'tet4', (5, 6, 7, 24)), ('V01', 'tet10', (11, 11, 23, 176))):
        for level, t in zip((1, 2, 4, 8), times):
            pilot(case, mesh, level, t)
    pilot('N01', 'hex8', 16, 157)
    pilot('N01', 'tet4', 16, 202)
    pilot('N01', 'tet4', 32, 1367, '--tangent quadrature')      # 1067 s, and 300 s to write the mesh
    for name, h, cfl, t in (('h4', '4e-6', 0.6, 98), ('h4c3', '4e-6', 0.3, 136), ('h2', '2e-6', 0.6, 229),
                            ('h1', '1e-6', 0.6, 751)):
        add(f'v07_{name}', 'signed', 'V07', t, f'run_v07.py --h {h} --cfl {cfl}')
    add('v06a_deck', 'signed', 'V06a', 474, 'run_v06a.py --dx 5e-4 --n-steps 400')

    def direct(cg):
        """Estimate for the direct solver from the time with CG."""
        return max(600, cg / 10)

    for name, options, t in (('K1e13', '--dx 5e-4 --n-steps 400 --K 1e13', 487),
                             ('K1e15', '--dx 5e-4 --n-steps 400 --K 1e15', 534),
                             ('n800', '--dx 5e-4 --n-steps 800', 861),
                             ('dx2.5e-4', '--dx 2.5e-4 --n-steps 400', 837),
                             ('dx1.25e-4', '--dx 1.25e-4 --n-steps 400', 3169),
                             ('deck_direct', '--dx 5e-4 --n-steps 400 --linear-solver direct', direct(474)),
                             ('dx1.25e-4_direct', '--dx 1.25e-4 --n-steps 400 --linear-solver direct', direct(3169))):
        add(f'v06a_{name}', 'v06a', 'V06a', t, f'run_v06a.py {options}')

    for name, options, cg in (('dx5e-4', '--dx 5e-4 --n-steps 400', 1662),
                              ('dx2.5e-4', '--dx 2.5e-4 --n-steps 400', 1502),
                              ('dx2.5e-4_n800', '--dx 2.5e-4 --n-steps 800', 2881),
                              ('dx2.5e-4_K1e13', '--dx 2.5e-4 --n-steps 400 --K 1e13', 1336),
                              ('dx2.5e-4_K1e15', '--dx 2.5e-4 --n-steps 400 --K 1e15', 942),
                              ('dx1.25e-4', '--dx 1.25e-4 --n-steps 400', 5799)):
        add(f'v06b_{name}_direct', 'v06b', 'V06b', direct(cg), f'run_v06b.py {options} --linear-solver direct')
    add('v06b_dx2.5e-4_deck', 'v06b', 'V06b', 1502, 'run_v06b.py --dx 2.5e-4 --n-steps 400')

    def v06c(name, m, dx, t, steps=400, options=''):
        add(f'v06c_m{m}_dx{dx}{name}', 'v06c', 'V06c', t,
            f'run_v06c.py --mode-fraction {m} --dx {dx} --n-steps {steps} --load-path refined {options}')

    solver = '--linear-solver direct'
    for dx, times in (('5e-4', (direct(6640), direct(9669), direct(5360), 678)),
                      ('2.5e-4', (direct(12723), direct(20783), direct(12460), direct(28424))),
                      ('1.25e-4', (3160, 3287, 4206))):
        for m, t in zip(('0.25', '0.5', '0.75', '1.0'), times):
            v06c('_direct', m, dx, t, options=solver)
    for eta, cg in (('2.5e-4', 3286), ('6.25e-5', 2519)):
        v06c(f'_eta{eta}_direct', '0.75', '5e-4', direct(cg), options=f'--eta-visc {eta} {solver}')
    v06c('_n800_direct', '0.5', '2.5e-4', direct(20803), steps=800, options=solver)
    for K, cg in (('1e13', 17558), ('1e15', 24244)):
        v06c(f'_K{K}_direct', '0.5', '2.5e-4', direct(cg), options=f'--K {K} {solver}')
    v06c('_deck', '0.75', '5e-4', 5360)

    for mesh, material, n, t in (('c64', 'gtn', 30, 186), ('c64', 'j2', 30, 161), ('c64', 'gtn', 60, 323),
                                 ('c64', 'j2', 60, 277), ('c64', 'gtn', 120, 579), ('c64', 'j2', 120, 495),
                                 ('c32', 'gtn', 120, 92), ('c128', 'gtn', 120, 7021), ('c32_hex20', 'gtn', 120, 1470),
                                 ('c48_hex20', 'gtn', 120, 3099), ('c64_hex20', 'gtn', 120, 8784)):
        element = '--element hex20 ' if mesh.endswith('hex20') else ''
        add(f'v04_{mesh}_{material}_n{n}', 'v04', 'V04', t,
            f'run_v04.py {element}--mesh {MESH_DIR}/round_bar_{mesh}.inp --increments {n} --material {material} '
            '--route implicit --frequency 1 --krylov-maxiter 5000 --rtol 1e-9 --atol 1e-11')

    for name, options, t in (('clamped_hex8', '--variant clamped --n 2 --element hex8', 52),
                             ('clamped_hex20', '--variant clamped --n 2 --element hex20', 241),
                             ('freelin_hex20', '--variant free_linear --n 2 --element hex20', 7),
                             ('freeuni_hex8', '--variant free_uniform --level 1 --element hex8', 53),
                             ('freeuni_hex20', '--variant free_uniform --level 1 --element hex20', 241)):
        add(f'n02_{name}', 'n02', 'N02', t, f'run_n02.py {options}')
    for element, times in (('hex8', (4, 55, 60, 104)), ('hex20', (7, 245, 273))):
        for level, t in zip((1, 2, 4, 8), times):
            add(f'n02_le11_{element}_L{level}', 'n02', 'N02', t,
                f'run_n02.py --variant le11 --level {level} --element {element}')
    for name, options, t in (('L4_tl', '--level 4 --formulation total_lagrangian', 84),
                             ('L4_direct', '--level 4 --linear-solver direct', 268),
                             ('L8_direct', '--level 8 --linear-solver direct', 572),
                             ('L8_mg', '--level 8 --preconditioner hp_multigrid --krylov-maxiter 50000', 387)):
        add(f'n02_le11_hex20_{name}', 'n02', 'N02', t, f'run_n02.py --variant le11 --element hex20 {options}')

    for p, t in ((1, 9), (2, 9), (4, 11), (8, 19)):             # p4 is also the span 48 of the span study
        add(f'n05_h8_p{p}', 'n05', 'N05', t, f'run_n05.py --span 48 --width 4 --ply {p}')
    for p, t in ((1, 35), (2, 43), (4, 130)):
        add(f'n05_h20_p{p}', 'n05', 'N05', t, f'run_n05.py --span 48 --width 4 --ply {p} --element hex20')
    for s, t in ((24, 9), (96, 13), (192, 19)):
        add(f'n05_h8_s{s}', 'n05', 'N05', t, f'run_n05.py --span {s} --width 4 --ply 4')
    add('n05_scaled', 'n05', 'N05', 9, 'run_n05.py --span 48 --width 4 --ply 2 --scaled-plies')

    grids = ([(f'R{n}', f'--radial {n} --angular 32') for n in (2, 4, 8, 16)]
             + [(f'A{m}', f'--radial 8 --angular {m}') for m in (8, 16, 64)]
             + [(f'L{n}', f'--radial-liner {n} --radial-wrap 8 --angular 32') for n in (2, 4, 16)]
             + [(f'W{n}', f'--radial-liner 8 --radial-wrap {n} --angular 32') for n in (2, 4, 16)])
    for element, heat, times in (('hex8', '', (15, 16, 18, 23, 15, 15, 17, 14, 14, 21, 8, 8, 11)),
                                 ('hex8', '_heat', (7, 7, 10, 14, 8, 9, 11, 7, 8, 13, 9, 9, 11)),
                                 ('hex20', '', (40, 7, 8, 45, 8, 8, 9, 7, 7, 43, 7, 7, 8)),
                                 ('hex20', '_heat', (4, 5, 8, 89, 7, 6, 10, 6, 6, 78, 5, 6, 10))):
        for (grid, options), t in zip(grids, times):
            add(f'n06_{element}{heat}_{grid}', 'n06', 'N06', t,
                f'run_n06.py {options} --element {element}{" --heated" if heat else ""}', timeout=1200)

    for n, t in ((20, 54), (40, 14), (80, 25)):                 # inc80 is also the ratio 1 of the ratio study
        add(f'n08_inc{n}', 'n08', 'N08', t, f'run_n08.py --ratio 1 --increments {n}')
    for r, t in ((2, 87), (4, 214), (8, 1036)):
        add(f'n08_r{r}', 'n08', 'N08', t, f'run_n08.py --ratio {r} --increments 80')
    for g, t in ((2, 48), (4, 57), (8, 79)):
        add(f'n08_g{g}', 'n08', 'N08', t, f'run_n08.py --ratio 2 --grading {g} --increments 80')
    add('n08_elastic', 'n08', 'N08', 33, 'run_n08.py --ratio 2 --material elastic --increments 4')
    add('n08_perfect', 'n08', 'N08', 968,
        'run_n08.py --ratio 4 --material perfect --displacement 1e-5 --increments 80')
    add('n08_smooth', 'n08', 'N08', 85, 'run_n08.py --ratio 2 --interface smooth --increments 80')

    for s, t in ((2, 15), (4, 14)):
        add(f'n10_lin_a32_s{s}', 'n10', 'N10', t, f'run_n10.py --arc 32 --sec {s} --linear-check')
    for arc, times in ((16, (15, 15, 16)), (32, (15, 3, 5)), (64, (15, 15, 17))):
        for s, t in zip((1, 2, 4), times):
            add(f'n10_h20_a{arc}_s{s}', 'n10', 'N10', t, f'run_n10.py --arc {arc} --sec {s} --steps 20')
    for n, t in ((40, 8), (80, 12)):
        add(f'n10_h20_a64_s4_n{n}', 'n10', 'N10', t, f'run_n10.py --arc 64 --sec 4 --steps {n}')
    for arc, times in ((16, (10, 11)), (32, (10, 10)), (64, (10, 10))):
        for s, t in zip((2, 4), times):
            add(f'n10_h8_a{arc}_s{s}', 'n10', 'N10', t,
                f'run_n10.py --arc {arc} --sec {s} --element hex8 --steps 20')

    for n, t in ((8, 39), (16, 142), (32, 1430)):
        add(f'v05_r{n}', 'v05', 'V05', t, f'run_v05.py --radial {n} --ramp 5e-7')
    for ramp, t in (('1e-6', 121), ('2.5e-7', 125)):
        add(f'v05_r16_ramp{ramp}', 'v05', 'V05', t, f'run_v05.py --radial 16 --ramp {ramp}')

    for name, ratio, t in (('k3s80', 1000, 4933), ('k4s80', 10000, 18011)):
        add(f'v02_{name}', 'v02', 'V02', t,
            f'run_v02.py --level 2 --element hex20 --steps-per-leg 80 --kappa-ratio {ratio}')
    for name, options, t in (('l1_s20_symmetric', '--level 1 --steps-per-leg 20 --tangent symmetric', 189),
                             ('l1_s20_exact', '--level 1 --steps-per-leg 20 --tangent exact', 151),
                             ('l1_s20', '--level 1 --steps-per-leg 20', 160),
                             ('l1_s40', '--level 1 --steps-per-leg 40', 239),
                             ('l1_s80', '--level 1 --steps-per-leg 80', 474),
                             ('l2_s40', '--level 2 --steps-per-leg 40', 2152),
                             ('l1_s40_hex20', '--level 1 --element hex20 --steps-per-leg 40', 1052),
                             ('l2_s40_hex20', '--level 2 --element hex20 --steps-per-leg 40', 3269)):
        add(f'v02n_{name}', 'v02', 'V02', t, f'run_v02.py --branch plastic {options}')

    for h, plain, sub in ((25, 530, 95), (10, 5500, 1400)):
        for seed in range(20230105, 20230110):
            base = f'run_v08.py --deck quick --h {h}e-6 --seed {seed} --yield-field-cell 25e-6'
            add(f'v08_h{h}_s{seed}', 'v08', 'V08', plain, base)
            add(f'v08_h{h}_s{seed}_sub', 'v08', 'V08', sub, f'{base} --subcycle --single-substep-until 5e-7')
    add('v08_h5_sub', 'v08', 'V08', 7000, 'run_v08.py --deck quick --h 5e-6 --yield-field-cell 25e-6 --subcycle')
    return runs


RUNS = _runs()
GROUPS = tuple(dict.fromkeys(r.group for r in RUNS))


def commands(run, root, backend, mesh_dir=None):
    """(build command or None, driver command) as argument lists for the run folder `root`."""
    def line(words):
        words = [w.replace(MESH_DIR, str(mesh_dir)) if mesh_dir is not None else w for w in words]
        return [sys.executable, str(TOOLS / words[0]), *words[1:]]
    build = None if run.build is None else line(run.build) + ['--out', str(root)]
    return build, line(run.command) + ['--backend', backend, '--root', str(root)]


def select(groups, names):
    """The runs of `groups` (all groups when empty) that are in `names` (all when empty), in list order."""
    runs = [r for r in RUNS if not groups or r.group in groups]
    unknown = sorted(set(names) - {r.name for r in runs})
    if unknown:
        raise ValueError(f'no run {", ".join(unknown)}' + (f' in {", ".join(groups)}' if groups else ''))
    return [r for r in runs if not names or r.name in names]


def share(runs, k, n):
    """Share k of n (1-based): the longest estimate goes first, each to the share with the least time."""
    load, mine = [0.0] * n, set()
    for r in sorted(runs, key=lambda r: (-r.estimate, r.name)):
        i = load.index(min(load))
        load[i] += r.estimate
        if i == k - 1:
            mine.add(r.name)
    return [r for r in runs if r.name in mine]


# Run in a process of its own: the build is identified in the environment of the drivers, and this
# file keeps to the standard library.
IDENTITY = '''
import importlib.util, json, site, sysconfig
from importlib import metadata
from pathlib import Path
roots = {sysconfig.get_path('purelib'), sysconfig.get_path('platlib'), *site.getsitepackages()}
roots = {Path(r).resolve() for r in roots}
out = dict(packages={}, outside={}, engine_commit=None, capabilities_version=None, engine_error=None)
for d in metadata.distributions():
    name = (d.metadata['Name'] or '').lower().replace('_', '-')
    if name.startswith('nw-'):
        out['packages'].setdefault(name, d.version)
for name in ('tifem', 'ticonstit', 'tisolvers', 'taichi'):
    spec = importlib.util.find_spec(name)
    if spec is None or spec.origin is None:
        out['outside'][name] = 'not found'
    elif not roots & set(Path(spec.origin).resolve().parents):
        out['outside'][name] = spec.origin
try:
    import taichi as ti
    out['engine_commit'] = ti._lib.core.get_commit_hash()
    out['capabilities_version'] = ti.nw.CAPABILITIES_VERSION
except Exception as e:
    out['engine_error'] = f'{type(e).__name__}: {e}'
print('\\nIDENTITY ' + json.dumps(out))
'''


def identity():
    """Versions of the installed nw-* packages, solver packages that do not come from site-packages, engine
    commit and capabilities version."""
    p = subprocess.run([sys.executable, '-c', IDENTITY], capture_output=True, text=True, cwd=TOOLS, check=False)
    for line in p.stdout.splitlines():
        if line.startswith('IDENTITY '):
            return json.loads(line.split(' ', 1)[1])
    return dict(packages={}, outside={}, engine_commit=None, capabilities_version=None,
                engine_error=f'exit code {p.returncode}: {p.stderr.strip()[-500:]}')


def expect_problems(expect, ident):
    """Differences between the installed build and the expected versions {package: version}."""
    out = [f'{name} is {ident["packages"].get(name, "not installed")}, expected {version}'
           for name, version in expect.items() if ident['packages'].get(name) != version]
    out += [f'{name} does not come from site-packages: {where}' for name, where in ident['outside'].items()]
    if ident['engine_commit'] is None:
        out.append(f'the engine does not load: {ident["engine_error"]}')
    return out


def gpu_name():
    try:
        p = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], capture_output=True, text=True,
                           check=False, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return '; '.join(p.stdout.split('\n')).strip('; ') or None if p.returncode == 0 else None


def read_result(folder):
    """result.json of a run folder, None without one."""
    path = folder / 'result.json'
    return json.loads(path.read_text()) if path.exists() else None


def state(folder):
    if not folder.exists():
        return 'missing'
    result = read_result(folder)
    return 'unfinished' if result is None else 'failed' if result['exit_code'] else 'done'


def move_aside(folder, why):
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    target = folder.with_name(f'{folder.name}.{why}-{stamp}')
    folder.rename(target)
    return target


def link(name, root):
    """Link folder `name` of the kit into `root`, or copy it."""
    try:
        (root / name).symlink_to(KIT / name, target_is_directory=True)
    except OSError:
        shutil.copytree(KIT / name, root / name)


def call(command, log, cwd, timeout=None):
    """Run a command with its output in file `log`; returns the exit code (124: timeout, 128 + n: signal n)."""
    with open(log, 'ab') as out:
        p = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=cwd,
                             start_new_session=True)
        try:
            code = p.wait(timeout)
            return 128 - code if code < 0 else code
        except subprocess.TimeoutExpired:
            out.write(f'\ncampaign: stopped after {timeout:g} s\n'.encode())
            return 124
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(KILL_WAIT_S)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()


def prepare(run, root, build):
    """Links to the kit, and for a pilot its mesh and deck. Returns the exit code of the build tool."""
    link('cases', root)
    if build is None:
        link('inputs', root)
        link('meshes', root)
        return 0
    code = call(build, root / 'build.log', root)
    deck = root / 'inputs' / f'{run.case}.yaml'
    if code == 0 and run.build[0] == 'build_starters.py':
        # The tool writes the decks as first proposed, without the output settings of inputs/ (DEV-001 to
        # DEV-006), which the evaluation needs.
        d = yaml.safe_load(deck.read_text())
        d['output'] = yaml.safe_load((KIT / 'inputs' / deck.name).read_text())['output']
        deck.write_text(yaml.safe_dump(d, sort_keys=False))
    return code


def write_json(path, data):
    """Write the file in one step: it is either absent or complete."""
    part = path.with_name(path.name + '.part')
    with open(part, 'w') as f:
        f.write(json.dumps(data, indent=2) + '\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, path)


def execute(run, root, backend, mesh_dir, build_info):
    """Prepare, run and evaluate `run` in the new folder `root`; writes and returns its result."""
    start = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
    build, driver = commands(run, root, backend, mesh_dir)
    codes, wall, folder, error = {}, {}, None, None

    def timed(step, work, *args):
        t0 = time.monotonic()
        try:
            codes[step] = work(*args)
        finally:
            wall[step] = round(time.monotonic() - t0, 3)
        return codes[step]

    root.mkdir(parents=True)
    try:
        if timed('build', prepare, run, root, build) == 0:
            timed('driver', call, driver, root / 'run.log', root, run.timeout)
            found = sorted((root / 'runs' / run.case).glob('*/'))
            if found:
                folder = found[-1].relative_to(root).as_posix()
                timed('evaluate', call, [sys.executable, str(TOOLS / 'evaluate.py'), run.case, str(found[-1])],
                      root / 'evaluation.txt', root)
            elif codes['driver'] == 0:
                error = 'the driver wrote no run folder'
    except Exception as e:      # the next run must start whatever happened to this one
        error = f'{type(e).__name__}: {e}'
    code = codes.get('build') or codes.get('driver') or (1 if error or 'driver' not in codes else 0)
    result = dict(name=run.name, group=run.group, case=run.case, command=shlex.join(driver),
                  build_command=None if build is None else shlex.join(build), exit_code=code, exit_codes=codes,
                  error=error, wall_s=wall.get('driver'), wall_steps_s=wall, estimate_s=run.estimate,
                  timeout_s=run.timeout, start_time=start, backend=backend, run_folder=folder, **build_info)
    write_json(root / 'result.json', result)
    return result


def cmd_list(P, a):
    for r in select(a.group, a.only):
        root = f'DIR/{r.name}'
        lines = [['python', f'tools/{r.build[0]}', *r.build[1:], '--out', root]] if r.build else []
        lines.append(['python', f'tools/{r.command[0]}', *r.command[1:], '--backend', a.backend, '--root', root])
        print(f'{r.name}  {r.group}  {r.case}  {r.estimate:.0f}  ' + ' && '.join(shlex.join(x) for x in lines))
    return 0


def cmd_run(P, a):
    if not a.group and not a.only:
        P.error('give --group or --only')
    if a.scale <= 0:
        P.error('--scale must be positive')
    k, n = a.task
    begin = time.monotonic()
    chosen = share(select(a.group, a.only), k, n)
    if a.mesh_dir is None and any(MESH_DIR in w for r in chosen for w in r.command):
        P.error('the v04 runs need --mesh-dir')
    mesh_dir = None if a.mesh_dir is None else a.mesh_dir.resolve()
    ident = identity()
    problems = expect_problems(dict(a.expect), ident) if a.expect else []
    if problems:
        P.error('not the expected build: ' + '; '.join(problems))
    build_info = dict(host=socket.gethostname(), gpu=gpu_name(), packages=ident['packages'],
                      engine_commit=ident['engine_commit'], capabilities_version=ident['capabilities_version'],
                      engine_error=ident['engine_error'], outside_site_packages=ident['outside'])
    # A terminated job must take the running solver with it (see call).
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    counts = dict(done=0, failed=0, skipped=0, deferred=0)
    print(f'share {k}/{n}: {len(chosen)} runs, estimate {sum(r.estimate for r in chosen) * a.scale:.0f} s', flush=True)
    for r in chosen:
        root = out / r.name
        was = state(root)
        if was == 'done' or (was == 'failed' and not a.retry_failed):
            counts['skipped' if was == 'done' else 'failed'] += 1
            print(f'{r.name}: skipped, {was} earlier', flush=True)
            continue
        need, left = r.estimate * a.scale, None
        if a.time_limit is not None:
            left = a.time_limit - (time.monotonic() - begin)
            if need > left:
                counts['deferred'] += 1
                print(f'{r.name}: deferred, needs about {need:.0f} s, {left:.0f} s left'
                      + (' (more than the whole limit)' if need > a.time_limit else ''), flush=True)
                continue
        try:
            if was != 'missing':
                print(f'{r.name}: {was} folder moved to {move_aside(root, was).name}', flush=True)
            print(f'{r.name}: started, estimate {need:.0f} s', flush=True)
            result = execute(r, root, a.backend, mesh_dir, build_info)
        except OSError as e:
            counts['failed'] += 1
            print(f'{r.name}: failed, no result written: {e}', flush=True)
            continue
        counts['failed' if result['exit_code'] else 'done'] += 1
        print(f'{r.name}: {"failed" if result["exit_code"] else "done"}, exit codes {result["exit_codes"]}, '
              f'{sum(result["wall_steps_s"].values()):.0f} s' + (f', {result["error"]}' if result['error'] else ''),
              flush=True)
    print(', '.join(f'{v} {key}' for key, v in counts.items()), flush=True)
    return 1 if counts['failed'] else 0


def cmd_status(P, a):
    if not a.out.is_dir():
        P.error(f'{a.out} is not a folder')
    counts, builds = dict(done=0, failed=0, unfinished=0, missing=0), set()
    for r in select(a.group, a.only):
        s, text = state(a.out / r.name), ''
        counts[s] += 1
        if s in ('done', 'failed'):
            result = read_result(a.out / r.name)
            text = f'  exit codes {result["exit_codes"]}, driver {result["wall_s"]} s, estimate {r.estimate:.0f} s'
            builds.add(json.dumps([result['packages'], result['engine_commit']], sort_keys=True))
        print(f'{s:<10}  {r.name}{text}')
    print(', '.join(f'{v} {key}' for key, v in counts.items()))
    if len(builds) > 1:
        print(f'warning: the results come from {len(builds)} different builds')
    return 0


def _task(text):
    try:
        k, n = (int(v) for v in text.split('/'))
    except ValueError:
        raise argparse.ArgumentTypeError(f'{text!r} is not K/N') from None
    if not 1 <= k <= n:
        raise argparse.ArgumentTypeError(f'{text!r}: K must lie between 1 and N')
    return k, n


def _expect(text):
    name, _, version = text.partition('=')
    if not name or not version.strip('='):
        raise argparse.ArgumentTypeError(f'{text!r} is not PACKAGE=VERSION')
    return name.lower().replace('_', '-'), version.strip('=')


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    S = P.add_subparsers(dest='action', required=True)
    for name, work in (('list', cmd_list), ('run', cmd_run), ('status', cmd_status)):
        p = S.add_parser(name)
        p.set_defaults(work=work)
        p.add_argument('--group', action='append', choices=GROUPS, default=[], help='group of runs (repeatable)')
        p.add_argument('--only', nargs='+', default=[], metavar='NAME', help='only these runs')
        if name != 'list':
            p.add_argument('--out', type=Path, required=True, metavar='DIR', help='folder of the run folders')
        if name != 'status':
            p.add_argument('--backend', choices=['cpu', 'cuda'], default='cuda')
        if name == 'run':
            p.add_argument('--task', type=_task, default=(1, 1), metavar='K/N', help='share K of N of the runs')
            p.add_argument('--time-limit', type=float, default=None, metavar='S',
                           help='do not start a run whose estimate does not fit in S seconds from the start')
            p.add_argument('--scale', type=float, default=1.0, help='estimates times this factor (default 1.0)')
            p.add_argument('--mesh-dir', type=Path, default=None, help='folder of the round-bar meshes (v04)')
            p.add_argument('--retry-failed', action='store_true', help='repeat the runs that failed')
            p.add_argument('--expect', type=_expect, action='append', default=[], metavar='PACKAGE=VERSION',
                           help='refuse to start with another version, or with solver packages from outside '
                                'site-packages (repeatable)')
    a = P.parse_args(argv)
    try:
        return a.work(P, a)
    except ValueError as e:
        P.error(str(e))


if __name__ == '__main__':
    sys.exit(main())
