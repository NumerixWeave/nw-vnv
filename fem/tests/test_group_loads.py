import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import group_loads  # noqa: E402


def _case(tmp_path):
    (tmp_path / 'inputs').mkdir()
    (tmp_path / 'meshes').mkdir()
    (tmp_path / 'meshes' / 'X.inp').write_text(
        '*Node\n1, 0, 0, 0\n2, 0, 0, 1\n3, 1, 0, 0\n*Nset, nset=node1\n1\n*Nset, nset=node2\n2\n*Nset, nset=node3\n3\n')
    loads = [dict(type='traction', region='node1', value=[1.0, 2.0, 0.0]),
             dict(type='traction', region='node2', value=[1.0, 2.0, 0.0]),
             dict(type='traction', region='node3', value=[1.0, 2.5, 0.0])]
    deck = dict(mesh=dict(file='meshes/X.inp'), boundary_conditions=dict(loads=loads))
    (tmp_path / 'inputs' / 'X.yaml').write_text(yaml.safe_dump(deck))
    return loads


def test_equal_vectors_share_one_entry_and_forces_are_unchanged(tmp_path):
    loads = _case(tmp_path)
    out = tmp_path / 'g'
    group_loads.main([str(tmp_path), 'X', '--out', str(out)])
    deck = yaml.safe_load((out / 'inputs' / 'X.yaml').read_text())
    new = deck['boundary_conditions']['loads']
    assert len(new) == 2
    sets = group_loads.read_nsets((out / 'meshes' / 'X.inp').read_text())
    per_node = {}
    for e in new:
        for n in sets[e['region']]:
            per_node[n] = e['value']
    old_sets = {'node1': [1], 'node2': [2], 'node3': [3]}
    for e in loads:
        for n in old_sets[e['region']]:
            assert np.array_equal(per_node[n], e['value'])
    assert set(per_node) == {1, 2, 3}


def test_vectors_that_differ_stay_apart():
    loads = [dict(type='traction', region='a', value=[1.0, 0.0, 0.0]),
             dict(type='traction', region='b', value=[1.0 + 1e-9, 0.0, 0.0])]
    new, sets = group_loads.group(loads, {'a': [1], 'b': [2]})
    assert len(new) == 2 and len(sets) == 2
