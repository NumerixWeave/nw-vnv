"""Quarter notched round bar mesh of V04 (Demo 04 round_bar_quarter): generate, refine, check.

generate  calls the round_bar_quarter generator of a NumerixWeave checkout
          (<nw-root>/tools/gen_fem_meshes.py, needs gmsh) with the demo parameters: element size
          0.34 mm, 60 axial layers, gmsh MeshSizeMax 0.2 mm, no smoothing, no topology
          optimisation. --factor F multiplies the two sizes by F and divides the layer count by F
          (F = 0.5 asks for a finer mesh). With F = 1 the file is compared with the demo digest.
refine    splits every HEX8 into eight with <nw-root>/tools/refine_hex_inp.py (no gmsh): the
          element size is halved everywhere and the faceted boundary is kept.
hex20     turns every C3D8 into a C3D20 with one new node at the midpoint of each element edge.
          Edges stay straight: the faceted boundary of the source mesh is kept, the new nodes are
          not moved onto the curved surface. Node sets gain the mid-edge nodes that belong to
          them; element blocks of other types and element sets are copied unchanged.
check     reads a C3D8 or C3D20 mesh and prints node and element counts, its node sets, the plane
          checks of the deck regions and the notch throat; exits with 1 when a coordinate is not
          finite, a node lies outside the quarter x >= 0, y >= 0, or a region is missing, off its
          plane or does not hold every node on its plane. Mid-edge nodes are checked too.

Coordinates are in mm (the deck scales them by mesh.scale_factor 1e-3).

Examples:
  python tools/mesh_v04.py generate --nw-root ~/NumerixWeave --out runs/V04/meshes/round_bar_quarter_f1.inp
  python tools/mesh_v04.py generate --nw-root ~/NumerixWeave --factor 0.5
  python tools/mesh_v04.py refine --nw-root ~/NumerixWeave --source runs/V04/meshes/round_bar_quarter_f1.inp
  python tools/mesh_v04.py hex20 --source runs/V04/meshes/round_bar_quarter_f1.inp --out runs/V04/meshes/round_bar_quarter_f1_hex20.inp
  python tools/mesh_v04.py check runs/V04/meshes/round_bar_quarter_f1.inp
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

from vvlib.v04 import REGIONS, add_mid_nodes, mesh_summary, read_hex_inp

ROOT = Path(__file__).resolve().parents[1]
MESH_DIR = ROOT / 'runs' / 'V04' / 'meshes'

# Demo 04 manifest entry fem04_round_bar_quarter at the baseline commit.
ELEMENT_SIZE_MM = 0.34
N_LAYERS = 60
GMSH_OPTIONS = {'Mesh.MeshSizeMax': 0.2, 'Mesh.Smoothing': 0, 'Mesh.RecombineOptimizeTopology': 0}
DEMO_SHA256 = '7d9fff123b82e846ceb5da6788172d835d0528a3ae274a03f93a3de3aef7ec9b'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'cannot load {path}')
    module = importlib.util.module_from_spec(spec)
    # Registered before running: dataclasses look their module up in sys.modules.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def default_name(factor):
    return f'round_bar_quarter_f{factor:g}.inp'


def generator_arguments(factor):
    """(element size in mm, keyword arguments) of the round_bar_quarter generator for a size factor."""
    if not factor > 0:
        raise ValueError('factor must be positive')
    layers = max(1, int(round(N_LAYERS / factor)))
    opts = dict(GMSH_OPTIONS)
    opts['Mesh.MeshSizeMax'] = GMSH_OPTIONS['Mesh.MeshSizeMax'] * factor
    return ELEMENT_SIZE_MM * factor, {'n_layers': layers, 'gmsh_options': opts}


def generate(nw_root, factor, out):
    """Write the mesh for size factor `factor` to `out`; returns (sha256, note)."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    module = _load(Path(nw_root) / 'tools' / 'gen_fem_meshes.py', 'gen_fem_meshes')
    size, kwargs = generator_arguments(factor)
    try:
        module.GENERATORS['round_bar_quarter'](float(size), out, **kwargs)
    finally:
        gmsh = sys.modules.get('gmsh')
        if gmsh is not None and gmsh.isInitialized():
            gmsh.finalize()
    if not out.is_file():
        raise RuntimeError(f'the generator did not write {out}')
    digest = sha256(out)
    note = ''
    if factor == 1:
        note = 'sha256 matches the demo mesh' if digest == DEMO_SHA256 else (
            'sha256 differs from the demo mesh (other gmsh, meshio or numpy version?)')
    return digest, note


def refine(nw_root, source, out):
    """Write the 1 -> 8 uniform refinement of `source` to `out`; returns the sha256."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    module = _load(Path(nw_root) / 'tools' / 'refine_hex_inp.py', 'refine_hex_inp')
    module.write_inp(module.Refiner(module.parse_inp(Path(source))).refine(), out)
    return sha256(out)


def _label_lines(labels):
    """Labels as comma-separated text, 16 per line."""
    return [', '.join(str(int(n)) for n in labels[i:i + 16]) for i in range(0, len(labels), 16)]


def _record_lines(labels):
    """One data record: lines of 16 labels, each but the last ending in a comma."""
    lines = _label_lines(labels)
    return [s + ',' for s in lines[:-1]] + lines[-1:]


def hex20(source, out):
    """Write the 20-node version of the C3D8 mesh `source` to `out`; returns the sha256. All nodes
    go into one *Node block and every node set into one *Nset block, each at the place of the
    first such block. C3D8 blocks keep their other options; other lines are copied."""
    source, out = Path(source), Path(out)
    if out.resolve() == source.resolve():
        raise ValueError('the output file must differ from the source')
    mesh = add_mid_nodes(read_hex_inp(source))
    row = {int(e): i for i, e in enumerate(mesh.elem_ids)}
    lines, mode, nodes_done, sets_done, pending = [], 'copy', False, set(), []
    for raw in source.read_text().splitlines():
        line = raw.strip()
        if line.startswith('**'):
            lines.append(raw)
            continue
        if line.startswith('*'):
            parts = [p.strip() for p in line.split(',')]
            key = parts[0].lower()
            opts = {k.strip().lower(): v.strip() for k, _, v in (p.partition('=') for p in parts[1:])}
            mode = 'copy'
            if key == '*node':
                mode = 'skip'
                if not nodes_done:
                    lines.append('*Node')
                    lines += [f'{int(n)}, ' + ', '.join(repr(float(v)) for v in x)
                              for n, x in zip(mesh.node_ids, mesh.coords)]
                    nodes_done = True
            elif key == '*nset':
                mode, name = 'skip', opts['nset']
                if name not in sets_done:
                    lines.append(f'*Nset, nset={name}')
                    lines += _label_lines(mesh.node_ids[mesh.nsets[name]])
                    sets_done.add(name)
            elif key == '*element' and opts.get('type', '').upper().startswith('C3D8'):
                mode = 'brick'
                kept = [p for p in parts[1:] if p and p.partition('=')[0].strip().lower() != 'type']
                lines.append(', '.join(['*Element', 'type=C3D20'] + kept))
            else:
                lines.append(raw)
            continue
        if mode == 'copy':
            lines.append(raw)
        elif mode == 'brick':
            pending += [int(v) for v in line.split(',') if v.strip()]
            if len(pending) >= 9:
                lines += _record_lines([pending[0], *mesh.node_ids[mesh.conn[row[pending[0]]]]])
                pending = []
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(lines) + '\n')
    return sha256(out)


def check(path, regions=REGIONS, rtol=1e-6):
    """Mesh summary and the list of problems: coordinates not finite, nodes outside the quarter
    x >= 0, y >= 0, a region missing, off its plane, or not holding every node on its plane."""
    s = mesh_summary(read_hex_inp(path), regions, rtol)
    tol = s['tol']
    problems = [] if s['finite'] else ['node coordinates hold NaN or infinite values']
    problems += [f'nodes at {k[-1]} down to {s[k]:.3g}: not the quarter x >= 0, y >= 0'
                 for k in ('min_x', 'min_y') if not s[k] >= -tol]
    problems += [f'node set {r} missing or empty' for r in s['missing']]
    problems += [f'node set {r} lies up to {v:.3g} off its plane' for r, v in s['plane_offset'].items()
                 if not v <= tol]
    problems += [f'{n} nodes on the plane of {r} are not in the set' for r, n in s['plane_unlisted'].items() if n]
    return s, problems


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = P.add_subparsers(dest='cmd', required=True)
    g = sub.add_parser('generate', help='run the round_bar_quarter generator (needs gmsh)')
    g.add_argument('--nw-root', type=Path, required=True, help='NumerixWeave checkout at the baseline commit')
    g.add_argument('--factor', type=float, default=1.0, help='element size factor (0.5 = finer)')
    g.add_argument('--out', type=Path, default=None)
    r = sub.add_parser('refine', help='1 -> 8 uniform HEX8 refinement')
    r.add_argument('--nw-root', type=Path, required=True)
    r.add_argument('--source', type=Path, required=True)
    r.add_argument('--out', type=Path, default=None)
    h = sub.add_parser('hex20', help='C3D8 to C3D20 with straight edges (the faceted boundary is kept)',
                       description='Turn every C3D8 into a C3D20 with mid-edge nodes at the edge midpoints. Edges stay '
                                   'straight and the faceted boundary of the source mesh is kept.')
    h.add_argument('--source', type=Path, required=True, help='C3D8 mesh')
    h.add_argument('--out', type=Path, default=None, help='C3D20 mesh (default: <source>_hex20.inp)')
    c = sub.add_parser('check',help='print counts, node sets and plane checks')
    c.add_argument('mesh', type=Path)
    c.add_argument('--json', type=Path, default=None, help='also write the summary to this file')
    a = P.parse_args(argv)

    if a.cmd == 'generate':
        out = a.out or MESH_DIR / default_name(a.factor)
        digest, note = generate(a.nw_root, a.factor, out)
        print(f'wrote {out}\nsha256 {digest}' + (f'\n{note}' if note else ''))
        path = out
    elif a.cmd == 'refine':
        out = a.out or a.source.with_name(a.source.stem + '_r1.inp')
        print(f'wrote {out}\nsha256 {refine(a.nw_root, a.source, out)}')
        path = out
    elif a.cmd == 'hex20':
        out = a.out or a.source.with_name(a.source.stem + '_hex20.inp')
        print(f'wrote {out}\nsha256 {hex20(a.source, out)}')
        path = out
    else:
        path = a.mesh
    s, problems = check(path)
    print(json.dumps(s, indent=2))
    if a.cmd == 'check' and a.json is not None:
        a.json.write_text(json.dumps(dict(s, problems=problems), indent=2) + '\n')
    for p in problems:
        print('problem:', p)
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
