"""Merge the nodal loads of a deck that carry the same force vector into one load entry each.

The starter decks give every loaded node its own node set and load entry. The solver applies a
traction entry's vector once per node of its set, so nodes with equal vectors can share one
entry without changing the applied forces. This keeps the number of entries below the solver's
limit on fine meshes (256 or more entries fail at setup).

Writes <out>/inputs/<case>.yaml and <out>/meshes/<case>.inp; the mesh gains node sets
load_group<k> and keeps its old sets. Vectors are grouped when they agree to a relative 1e-12
of the largest force component in the deck; the vector written is that of the first member.

Example: python tools/group_loads.py work/L8 V01 --out work/L8g
"""
import argparse
from pathlib import Path

import numpy as np
import yaml


def read_nsets(inp_text):
    """Node sets of an Abaqus input text as {name: [node ids]}."""
    sets, name = {}, None
    for line in inp_text.splitlines():
        if line.startswith('*'):
            name = None
            if line.lower().startswith('*nset'):
                name = line.split('nset=')[1].split(',')[0].strip()
                sets[name] = []
        elif name is not None:
            sets[name] += [int(v) for v in line.split(',') if v.strip()]
    return sets


def group(loads, nsets, rtol=1e-12):
    """Group traction entries by force vector. Returns (new load list, {set name: node ids}).
    Entries of other types are kept unchanged and in front."""
    kept = [e for e in loads if e['type'] != 'traction']
    tr = [e for e in loads if e['type'] == 'traction']
    if not tr:
        return kept, {}
    vals = np.array([e['value'] for e in tr], dtype=float)
    scale = np.abs(vals).max()
    groups = []
    for e, v in zip(tr, vals):
        for g in groups:
            if np.all(np.abs(g['value'] - v) <= rtol * scale):
                g['nodes'] += nsets[e['region']]
                break
        else:
            groups.append({'value': v, 'nodes': list(nsets[e['region']])})
    new_sets, out = {}, list(kept)
    for k, g in enumerate(groups):
        if len(set(g['nodes'])) != len(g['nodes']):
            raise ValueError('a node carries two load entries with the same vector')
        name = f'load_group{k}'
        new_sets[name] = sorted(g['nodes'])
        out.append({'type': 'traction', 'region': name, 'value': g['value'].tolist()})
    return out, new_sets


def main(argv=None):
    P = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    P.add_argument('root', type=Path, help='folder holding inputs/ and meshes/')
    P.add_argument('case')
    P.add_argument('--out', type=Path, required=True)
    a = P.parse_args(argv)
    deck_file = a.root / 'inputs' / f'{a.case}.yaml'
    deck = yaml.safe_load(deck_file.read_text())
    mesh_file = a.root / deck['mesh']['file']
    text = mesh_file.read_text()
    old = deck['boundary_conditions']['loads']
    loads, new_sets = group(old, read_nsets(text))
    if any(n in text for n in new_sets):
        raise ValueError('the mesh already has load_group sets')
    deck['boundary_conditions']['loads'] = loads
    for sub in ('inputs', 'meshes'):
        (a.out / sub).mkdir(parents=True, exist_ok=True)
    with (a.out / deck['mesh']['file']).open('w') as w:
        w.write(text if text.endswith('\n') else text + '\n')
        for name, ids in new_sets.items():
            w.write(f'*Nset, nset={name}\n')
            for i in range(0, len(ids), 12):
                w.write(', '.join(map(str, ids[i:i + 12])) + '\n')
    (a.out / 'inputs' / f'{a.case}.yaml').write_text(yaml.safe_dump(deck, sort_keys=False))
    print(a.case, len(old), 'load entries ->', len(loads))


if __name__ == '__main__':
    main()
