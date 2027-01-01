"""Run loading, mesh resolution, field shape checks and residual helpers."""
import math

import numpy as np
import pytest

from synth import FEM, deck, make_run, mesh, n04_steps
from vvlib import common, io


def test_missing_mesh_refused_without_override(tmp_path):
    run = make_run(tmp_path, 'N04_pilot', n04_steps(), mesh_file='/nonexistent/meshes/N04.inp')
    with pytest.raises(FileNotFoundError, match='--mesh'):
        common.load_run(run)


def test_missing_mesh_read_from_override(tmp_path):
    run = make_run(tmp_path, 'N04_pilot', n04_steps(), mesh_file='/nonexistent/meshes/N04.inp')
    _, m, _, path, warnings = common.load_run(run, mesh_file=FEM / 'meshes' / 'N04.inp')
    assert path == FEM / 'meshes' / 'N04.inp' and len(m.coords) == 8
    assert any('given explicitly' in w for w in warnings)


def test_override_of_present_mesh_refused(tmp_path):
    run = make_run(tmp_path, 'N04_pilot', n04_steps())
    with pytest.raises(ValueError, match='is present'):
        common.load_run(run, mesh_file=FEM / 'meshes' / 'N03.inp')
    common.load_run(run, mesh_file=FEM / 'meshes' / 'N04.inp')


def test_fields_of_another_mesh_refused(tmp_path):
    # A run of a refined mesh evaluated against a coarser mesh file.
    steps = n04_steps()
    for s in steps:
        s.fields['displacement'] = np.zeros((27, 3))
    run = make_run(tmp_path, 'N04_pilot', steps, mesh_file='/nonexistent/meshes/N04.inp')
    with pytest.raises(ValueError, match='displacement'):
        common.load_run(run, mesh_file=FEM / 'meshes' / 'N04.inp')


def test_gauss_field_of_wrong_element_count_refused(tmp_path):
    steps = n04_steps()
    for s in steps:
        s.fields['peeq'] = np.zeros((8, 8))
    with pytest.raises(ValueError, match='peeq'):
        common.load_run(make_run(tmp_path, 'N04_pilot', steps))


def test_scale_factor_refused(tmp_path):
    def edit(d):
        d['mesh']['scale_factor'] = 0.001
    with pytest.raises(ValueError, match='scale_factor'):
        common.load_run(make_run(tmp_path, 'N04_pilot', n04_steps(), edit=edit))


def test_check_order_mismatch_refused():
    m = mesh('N04_pilot')
    res = io.Results('fastdump', [], X0=m.coords.copy(), conn_raw=m.conn[:, ::-1].copy())
    with pytest.raises(ValueError, match='conn.bin'):
        common.check_order(m, res)
    res = io.Results('fastdump', [], X0=m.coords[::-1].copy())
    with pytest.raises(ValueError, match='X0.bin'):
        common.check_order(m, res)


def test_check_order_nan_coordinates_refused():
    m = mesh('N04_pilot')
    X0 = m.coords.copy()
    X0[3, 1] = np.nan
    with pytest.raises(ValueError, match='X0.bin'):
        common.check_order(m, io.Results('fastdump', [], X0=X0))
    assert common.check_order(m, io.Results('fastdump', [], X0=m.coords.copy())) == [
        'X0.bin matches the mesh node order']


def test_gauss_field_of_other_layout_refused(tmp_path):
    # (E, 8, 2, 3) has the size of (E, 8, 6) but is not a stress layout; a trailing unit axis is accepted.
    steps = n04_steps()
    for s in steps:
        s.fields['stress'] = s.fields['stress'].reshape(1, 8, 2, 3)
    with pytest.raises(ValueError, match='stress'):
        common.load_run(make_run(tmp_path / 'a', 'N04_pilot', steps))
    steps = n04_steps()
    for s in steps:
        s.fields['peeq'] = s.fields['peeq'][..., None]
    _, _, res, _, _ = common.load_run(make_run(tmp_path / 'b', 'N04_pilot', steps))
    assert res.steps[0].fields['peeq'].shape == (1, 8)


def test_dirichlet_residual_values_and_nan():
    d, m = deck('N04_pilot'), mesh('N04_pilot')
    u = np.zeros((8, 3))
    u[m.nsets['z1'], 2] = 1.5e-5        # table value at t = 0.5 s
    assert common.dirichlet_residual(d, m, 'displacement', u, 0.5) == pytest.approx(0.0, abs=1e-20)
    u[m.nsets['x0'][1], 0] = -2e-7
    assert common.dirichlet_residual(d, m, 'displacement', u, 0.5) == pytest.approx(2e-7, rel=1e-12)
    u[m.nsets['y0'][0], 1] = np.nan
    assert math.isnan(common.dirichlet_residual(d, m, 'displacement', u, 0.5))
    assert common.dirichlet_residual(d, m, 'temperature', u, 0.5) == 0.0
    assert math.isnan(common.largest([0.0, float('nan'), 1.0]))


def test_nodal_loads():
    d, m = deck('V01'), io.read_inp(FEM / 'meshes' / 'V01.inp')
    F = common.nodal_loads(d, m)
    assert F.shape == (len(m.coords), 3) and np.isclose(F[m.nsets['node1'][0], 0], 2.4504285082390154)
    total = F.sum(axis=0)
    first = d['boundary_conditions']['loads'][0]
    first['region'] = 'bore'
    G = common.nodal_loads(d, m)
    extra = (len(m.nsets['bore']) - 1) * np.asarray(first['value'])
    assert np.allclose(G.sum(axis=0), total + extra)
    first['type'] = 'pressure'
    with pytest.raises(ValueError, match='nodal force'):
        common.nodal_loads(d, m)


def test_final_step_and_deck_values():
    d = deck('N04_pilot')
    res = io.Results('npz', [io.Step(0, 1.0, 0.05, {}), io.Step(1, 3.0, 0.05, {})])
    assert common.final_step(res, d).step == 1
    with pytest.raises(ValueError, match='total time'):
        common.final_step(io.Results('npz', [io.Step(0, 1.0, 0.05, {})]), d)
    common.check_deck_values({'E': (210e9, 210000000000.0)})
    with pytest.raises(ValueError, match='E: deck'):
        common.check_deck_values({'E': (200e9, 210e9)})
