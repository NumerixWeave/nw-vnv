"""Path integral of the cohesive law (vvlib/cohesive_path.py) and its row in the V06c extraction."""
import types

import numpy as np
import pytest

from vvlib import cohesive_path, flexure, v06b

CARD = dict(law='bk', sigma_n=30e6, sigma_s=60e6, G_Ic=280.0, G_IIc=800.0, bk_eta=1.45, K_n=1e14, K_s=1e14)
LAW = cohesive_path.law_of(CARD)


def ramp(end_n, end_s, n=400):
    t = np.linspace(0, 1, n + 1)[1:, None]
    return t * np.atleast_1d(end_n), t * np.atleast_1d(end_s)


def test_fixed_mix_dissipates_the_toughness():
    B = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    dn, ds = ramp(8e-5 * np.sqrt(1 - B), 8e-5 * np.sqrt(B))
    w_n, w_s, d = cohesive_path.dissipation(dn, ds, LAW)
    assert np.all(d == 1.0)
    assert w_n + w_s == pytest.approx(flexure.bk(B, 280.0, 800.0, 1.45), rel=1e-4)
    assert w_s / (w_n + w_s) == pytest.approx(B, abs=1e-12)


def test_changing_mix_depends_on_the_path():
    """Slip first and opening later, and the reverse, end at the same separation."""
    dn, ds = ramp(8e-5, 8e-5)
    late, early = np.maximum(2 * dn - 8e-5, 0), np.minimum(2 * dn, 8e-5)
    a = sum(cohesive_path.dissipation(late, np.minimum(2 * ds, 2e-5), LAW)[:2])
    b = sum(cohesive_path.dissipation(early, np.clip(2 * ds - 8e-5, 0, 2e-5), LAW)[:2])
    fine = sum(cohesive_path.dissipation(late, np.minimum(2 * ds, 2e-5), LAW, substeps=400)[:2])
    assert abs(a - b) / b > 0.02 and a == pytest.approx(fine, rel=1e-4)


def test_unloading_dissipates_nothing_and_other_laws_are_refused():
    dn, ds = ramp(1e-5, 0.0)
    there = sum(cohesive_path.dissipation(dn, ds, LAW)[:2])
    back = sum(cohesive_path.dissipation(np.vstack([dn, dn[::-1], dn]), np.vstack([ds] * 3), LAW)[:2])
    assert there > 0 and back == pytest.approx(there, rel=1e-12)
    with pytest.raises(ValueError, match='bk only'):
        cohesive_path.law_of({**CARD, 'law': 'bilinear'})


def two_bricks():
    """Unit square interface at z = 0 between two bricks with their own nodes."""
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float) * 1e-3
    layers = [np.column_stack([sq, np.full(4, z)]) for z in (-1e-3, 0.0, 0.0, 1e-3)]
    return types.SimpleNamespace(coords=np.vstack(layers), conn=np.array([[8, 9, 10, 11, 12, 13, 14, 15],
                                                                          [0, 1, 2, 3, 4, 5, 6, 7]]))


def make_data(n_written=300):
    mesh = two_bricks()
    dn, ds = ramp(np.full(4, 6e-5), np.full(4, 6e-5), 300)
    steps = []
    for a, b in zip(dn, ds):
        u = np.zeros((16, 3))
        u[8:12, 2], u[8:12, 0] = a, 0.6 * b
        u[4:8, 0] = -0.4 * b
        steps.append(types.SimpleNamespace(fields={'displacement': u}))
    deck = {'materials': [{'Elastic': {'E': 1.0}, 'regions': [0]}, {'Cohesive': CARD}]}
    return dict(mesh=mesh, res=types.SimpleNamespace(steps=steps[:n_written]), deck=deck,
                probes={'step': np.arange(-1, 300)}, info={'damage_full': 1 - 1e-9})


def test_run_row_uses_the_pairs_of_the_mesh(tmp_path):
    data = make_data()
    x, y = data['mesh'].coords[4:8, :2].T
    np.savez(tmp_path / 'cohesive_final.npz', x=x, y=y, area=np.full(4, 2.5e-7), damage=np.array([1.0, 1, 1, 0.5]))
    exact = 3 * 2.5e-7 * flexure.bk(0.5, 280.0, 800.0, 1.45)
    row = v06b.path_row(tmp_path, data, 2 * 1.01 * exact, 2.0, 2, 'interface', 1.0, '')
    assert row['reference'] == pytest.approx(2 * exact, rel=1e-4)
    assert row['error'] == pytest.approx(1.0, abs=0.02) and row['within_limit'] is True


def test_run_row_is_blocked_without_the_whole_path(tmp_path):
    np.savez(tmp_path / 'cohesive_final.npz', x=np.zeros(1), y=np.zeros(1), area=np.ones(1), damage=np.ones(1))
    row = v06b.path_row(tmp_path, make_data(10), 1.0, 1.0, 2, 'interface', 1.0, '')
    assert row['note'].startswith('blocked: 10 displacement steps') and row['threshold'] == 2
