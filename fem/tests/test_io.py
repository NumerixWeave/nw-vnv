import json

import numpy as np
import pytest

from synth import FEM, deck, mesh
from vvlib import fem, io

PILOTS = ['N01', 'N03', 'N04_pilot', 'V01', 'V03']


def test_read_n03_mesh():
    m = io.read_inp(FEM / 'meshes' / 'N03.inp')
    assert m.coords.shape == (24, 3) and m.conn.shape == (5, 8)
    assert list(m.node_ids) == list(range(1, 25)) and list(m.elem_ids) == [1, 2, 3, 4, 5]
    assert np.allclose(m.coords[5], [0.1, 0, 0])
    assert list(m.conn[0]) == [0, 1, 7, 6, 12, 13, 19, 18]
    assert {k: len(v) for k, v in m.nsets.items()} == {'cold': 4, 'probe': 4, 'hot': 4}
    assert np.allclose(m.coords[m.nsets['cold'], 0], 0)
    assert np.allclose(m.coords[m.nsets['hot'], 0], 0.1)
    assert np.allclose(m.coords[m.nsets['probe'], 0], 0.08)
    assert list(m.elsets['bulk']) == [0, 1, 2, 3, 4]
    assert np.isclose(fem.volume(m.coords, m.conn), 0.1 * 0.01 * 0.01, rtol=1e-12)


def test_read_inp_generate_and_continuation(tmp_path):
    p = tmp_path / 'cube.inp'
    p.write_text('*Heading\n** comment\n*NODE\n' +
                 ''.join(f'{i + 1}, {x}, {y}, {z}\n' for i, (x, y, z) in enumerate(
                     [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)])) +
                 '*Element, type=C3D8, elset=all\n7, 1, 2, 3, 4,\n5, 6, 7, 8\n'
                 '*Nset, nset=top, generate\n5, 8, 1\n*Elset, elset=one\n7\n')
    m = io.read_inp(p)
    assert list(m.conn[0]) == list(range(8)) and list(m.elem_ids) == [7]
    assert list(m.nsets['top']) == [4, 5, 6, 7] and list(m.elsets['one']) == [0]
    with pytest.raises(ValueError):
        p.write_text('*Node\n1, 0, 0, 0\n*Element, type=C3D20\n1, 1\n')
        io.read_inp(p)


def write_elements(path, n_nodes, text):
    """.inp with nodes 1 to n_nodes on a line, followed by `text`."""
    path.write_text('*Node\n' + ''.join(f'{n}, {n}, 0, 0\n' for n in range(1, n_nodes + 1)) + text)
    return path


@pytest.mark.parametrize('after', ['', '*Nset, nset=a\n1\n', '*Element, type=C3D8\n5, 6, 7, 8\n'])
def test_read_inp_refuses_an_unfinished_element(tmp_path, after):
    p = write_elements(tmp_path / 'm.inp', 8, '*Element, type=C3D8\n7, 1, 2, 3, 4,\n' + after)
    with pytest.raises(ValueError, match='incomplete element record'):
        io.read_inp(p)


@pytest.mark.parametrize('etype, n, width', [('C3D8', 8, 10), ('C3D8', 8, 5), ('C3D20', 20, 16)])
def test_read_inp_refuses_too_many_element_nodes(tmp_path, etype, n, width):
    def block(values):
        return f'*Element, type={etype}\n' + ',\n'.join(
            ', '.join(map(str, values[i:i + width])) for i in range(0, len(values), width)) + '\n'
    record = [7] + list(range(1, n + 1))
    p = write_elements(tmp_path / 'm.inp', n, block(record))
    assert np.array_equal(io.read_inp(p, etype).conn, [range(n)])
    write_elements(p, n, block(record + [1]))
    with pytest.raises(ValueError, match=f'more than the {n} {etype} nodes'):
        io.read_inp(p, etype)


@pytest.mark.parametrize('etype, n', [('C3D8', 8), ('C3D20', 20)])
def test_read_inp_empty_element_block(tmp_path, etype, n):
    m = io.read_inp(write_elements(tmp_path / 'm.inp', 8, f'*Element, type={etype}\n'), etype)
    assert m.conn.shape == (0, n) and m.nodes_per_element == n


@pytest.mark.parametrize('name', PILOTS)
def test_pilot_meshes_and_regions(name):
    d = deck(name)
    m = mesh(name)
    bcs = d['boundary_conditions']['dirichlet'] + d['boundary_conditions'].get('loads', [])
    assert all(b['region'] in m.nsets for b in bcs)
    _, detJ, _ = fem.geometry(m.coords[m.conn], fem.gauss_points()[0])
    assert np.all(detJ > 0)
    assert d['output']['format'] == 'npz'


def _steps(rng, n_nodes, n_elems):
    return [io.Step(k, 0.1 * (k + 1), 0.1, {
        'displacement': rng.normal(size=(n_nodes, 3)),
        'stress': rng.normal(size=(n_elems, 8, 6)) * 1e8,
        'peeq': rng.random((n_elems, 8)) * 1e-2}) for k in (0, 3, 7)]


def test_npz_round_trip(tmp_path):
    rng = np.random.default_rng(1)
    steps = _steps(rng, 24, 5)
    for s in steps:
        io.write_npz_step(tmp_path / 'results', s.step, s.time, s.dt, s.fields)
    r = io.read_results(tmp_path)
    assert r.format == 'npz' and [s.step for s in r.steps] == [0, 3, 7]
    for a, b in zip(steps, r.steps):
        assert (a.time, a.dt) == (b.time, b.dt)
        for k in a.fields:
            assert b.fields[k].dtype == np.float64 and np.array_equal(a.fields[k], b.fields[k])
    assert set(io.read_results(tmp_path, ['peeq']).steps[0].fields) == {'peeq'}
    assert r.at_time(0.4).step == 3 and r.at_time(0.45) is None


def test_steps_name_the_files_read(tmp_path):
    steps = _steps(np.random.default_rng(6), 24, 5)
    for s in steps:
        io.write_npz_step(tmp_path / 'npz', s.step, s.time, s.dt, s.fields)
    io.write_fastdump(tmp_path / 'dump', steps)
    s = io.read_results(tmp_path / 'npz', ['peeq']).steps[1]
    assert s.files == {'peeq': tmp_path / 'npz' / 'step_00000003' / 'peeq.npy'}
    s = io.read_results(tmp_path / 'dump', ['peeq']).steps[1]
    assert s.files == {'peeq': tmp_path / 'dump' / 'step_000003' / 'peeq.bin'}


def test_fastdump_round_trip(tmp_path):
    rng = np.random.default_rng(2)
    m = io.read_inp(FEM / 'meshes' / 'N03.inp')
    steps = _steps(rng, 24, 5)
    io.write_fastdump(tmp_path / 'results', steps, m.coords, m.conn)
    r = io.read_results(tmp_path / 'results')
    assert r.format == 'fastdump' and [s.step for s in r.steps] == [0, 3, 7] and not r.missing_steps
    for a, b in zip(steps, r.steps):
        assert (a.time, a.dt) == (b.time, b.dt)
        for k in a.fields:
            assert b.fields[k].shape == a.fields[k].shape
            assert np.array_equal(b.fields[k], a.fields[k].astype(np.float32).astype(np.float64))
    assert np.array_equal(r.X0, m.coords.astype(np.float32).astype(np.float64))
    assert np.array_equal(r.conn_raw, m.conn)


def test_fastdump_round_trip_20_nodes(tmp_path):
    rng = np.random.default_rng(7)
    coords, conn = rng.random((40, 3)), np.array([rng.permutation(40)[:20] for _ in range(5)])
    io.write_fastdump(tmp_path / 'a', _steps(rng, 40, 5), coords, conn)
    r = io.read_results(tmp_path / 'a')
    assert r.manifest['nverts'] == 20 and r.conn_raw.shape == (5, 20) and np.array_equal(r.conn_raw, conn)
    io.write_fastdump(tmp_path / 'b', _steps(rng, 40, 5))
    r = io.read_results(tmp_path / 'b')
    assert r.manifest['nverts'] == 8 and r.conn_raw is None


def test_at_time_without_dt(tmp_path):
    r = io.Results('npz', [io.Step(0, 0.5, float('nan'), {}), io.Step(1, 1.0, float('nan'), {})])
    assert r.at_time(1.0).step == 1 and r.at_time(1.0 + 1e-5) is None


def test_npz_without_dt(tmp_path):
    p = tmp_path / 'step_00000003'
    p.mkdir()
    np.savez(p / 'metadata.npz', step=np.int64(3), time=np.float64(0.4))
    r = io.read_results(tmp_path)
    assert np.isnan(r.steps[0].dt) and r.at_time(0.4).step == 3 and r.at_time(0.41) is None


def test_fastdump_steps_sorted_and_checked(tmp_path):
    rng = np.random.default_rng(4)
    steps = _steps(rng, 24, 5)
    io.write_fastdump(tmp_path, steps)
    man = json.loads((tmp_path / 'manifest.json').read_text())
    man['steps'] = [7, 0, 3]
    (tmp_path / 'manifest.json').write_text(json.dumps(man))
    assert [s.step for s in io.read_results(tmp_path).steps] == [0, 3, 7]
    meta = json.loads((tmp_path / 'step_000003' / 'meta.json').read_text())
    meta['step'] = 4
    (tmp_path / 'step_000003' / 'meta.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='meta.json step'):
        io.read_results(tmp_path)


def test_fastdump_mesh_files_of_wrong_size_refused(tmp_path):
    rng = np.random.default_rng(5)
    m = io.read_inp(FEM / 'meshes' / 'N03.inp')
    io.write_fastdump(tmp_path, _steps(rng, 24, 5), m.coords, m.conn)
    np.zeros(5 * 7, dtype='<i4').tofile(tmp_path / 'conn.bin')
    with pytest.raises(ValueError, match='conn.bin'):
        io.read_results(tmp_path)


def test_fastdump_missing_step_folder(tmp_path):
    rng = np.random.default_rng(3)
    steps = _steps(rng, 24, 5)
    io.write_fastdump(tmp_path, steps)
    for p in (tmp_path / 'step_000003').iterdir():
        p.unlink()
    (tmp_path / 'step_000003').rmdir()
    r = io.read_results(tmp_path)
    assert [s.step for s in r.steps] == [0, 7] and r.missing_steps == [3] and r.X0 is None
