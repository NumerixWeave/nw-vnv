import pytest
import importlib.util
import json
import math
import runpy

import numpy as np

from synth import FEM

REF = FEM / 'tools' / 'reference.py'


def _load():
    spec = importlib.util.spec_from_file_location('reference_under_test', REF)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_import_has_no_output(capsys):
    _load()
    assert capsys.readouterr().out == ''


def test_script_output_matches_analytical_targets(capsys):
    runpy.run_path(str(REF), run_name='__main__')
    printed = json.loads(capsys.readouterr().out)
    stored = json.loads((FEM / 'analytical_targets.json').read_text())
    # The series sum differs in the last digit between platforms, so compare to 1e-13 relative.
    _assert_close(printed, stored)


def _assert_close(a, b):
    if isinstance(b, dict):
        assert a.keys() == b.keys()
        for k in b:
            _assert_close(a[k], b[k])
    elif isinstance(b, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _assert_close(x, y)
    else:
        assert a == pytest.approx(b, rel=1e-13, abs=1e-300)


def test_t3_defaults_and_boundaries():
    ref = _load()
    assert ref.t3() == ref.t3(20000, 32., .08)
    assert ref.t3(2000, 10., 0.) == 0.0
    assert math.isclose(ref.t3(2000, 10., .1), 100 * math.sin(math.pi * 10 / 40), abs_tol=1e-9)


def test_lame_fields_consistent():
    ref = _load()
    r = np.linspace(.01, .02, 11)
    sr, st, sz = ref.lame_stress(r)
    assert math.isclose(sr[0], -1e6, rel_tol=1e-12) and abs(sr[-1]) < 1e-6
    assert math.isclose(st[0], 1666666.6666666663, rel_tol=1e-12)
    er, et = ref.lame_strain(r)
    assert np.allclose(et * r, ref.lame_displacement(r), rtol=1e-14)
    h = 1e-7
    du = (ref.lame_displacement(r + h) - ref.lame_displacement(r - h)) / (2 * h)
    assert np.allclose(du, er, rtol=1e-6)
    E, nu = 210e9, .3
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    assert np.allclose(lam * (er + et) + 2 * mu * er, sr, rtol=1e-10, atol=1e-6)
    assert np.allclose(lam * (er + et) + 2 * mu * et, st, rtol=1e-10)
    assert np.allclose(lam * (er + et), sz, rtol=1e-10)


def test_v03_free_face_closed_form():
    ref = _load()
    c = ref.v03_wave_speed()
    tp = 1 / c + 2e-5
    assert math.isclose(ref.v03_free_face_velocity(tp), 2.0, rel_tol=1e-12)
    assert ref.v03_free_face_velocity(0.99 / c) == 0.0
    assert ref.v03_free_face_velocity(1 / c + 4.1e-5) == 0.0
    assert math.isclose(ref.v03_free_face_velocity(3 / c + 2e-5), -2.0, rel_tol=1e-12)


def test_v03_velocity_along_the_bar():
    ref = _load()
    c, T, L = ref.v03_wave_speed(), ref.V03_PULSE_S, 1.0
    for t in np.linspace(0, 6e-4, 241):
        assert math.isclose(ref.v03_velocity(t, L), ref.v03_free_face_velocity(t), abs_tol=1e-14)
        assert math.isclose(ref.v03_velocity(t, 0.0), ref.v03_drive_velocity(t), abs_tol=1e-14)
    z = 0.5
    # Incident pulse at midspan, then the pulse reflected from the free face (same velocity sign),
    # then the one reflected again from the held end (sign changed).
    assert math.isclose(ref.v03_velocity(z / c + T / 2, z), 1.0, rel_tol=1e-12)
    assert math.isclose(ref.v03_velocity((2 * L - z) / c + T / 2, z), 1.0, rel_tol=1e-12)
    assert math.isclose(ref.v03_velocity((2 * L + z) / c + T / 2, z), -1.0, rel_tol=1e-12)
    assert ref.v03_velocity(z / c + 1.1 * T, z) == 0.0


# Independent checks of t3: the heat equation T_t = alpha T_xx by finite differences on the
# function, the boundary values and the initial state.
ALPHA = 35 / (7200 * 440.5)       # k / (rho cp), m^2/s, from cases/N03.yaml


@pytest.mark.parametrize('t, x', [(20., .06), (30., .08), (5., .09)])
def test_t3_satisfies_heat_equation(t, x):
    ref = _load()
    T = lambda tt, xx: ref.t3(20000, tt, xx)   # noqa: E731
    # The residual of the central differences falls as hx**2; at hx = 0.25 mm it is near 1e-4.
    ht, hx = 1e-3, 2.5e-4
    Tt = (T(t + ht, x) - T(t - ht, x)) / (2 * ht)
    Txx = (T(t, x + hx) - 2 * T(t, x) + T(t, x - hx)) / hx ** 2
    assert abs(Tt - ALPHA * Txx) < 1e-3 * max(abs(Tt), 1e-2)
    assert abs(Tt) > 1e-2


def test_t3_initial_state_and_boundaries():
    ref = _load()
    for x in (0., .02, .05, .08, .1):
        assert abs(ref.t3(20000, 0., x)) < 1e-9
    # Shortly after the start the heat has not reached the interior far from the hot end,
    # although the linear lift alone is 100 r sin(pi t / 40) there.
    for x in (.02, .05):
        assert abs(ref.t3(20000, .5, x)) < 1e-4
        assert 100 * x / .1 * math.sin(math.pi * .5 / 40) > 0.1
    for t in (3., 17., 32.):
        assert abs(ref.t3(20000, t, 0.)) < 1e-12
        assert math.isclose(ref.t3(20000, t, .1), 100 * math.sin(math.pi * t / 40), abs_tol=1e-9)


# Independent checks of j2: yield condition, plastic tangent, elastic unloading, step size.
E, H, Y = 210e9, 1e9, 250e6


def test_j2_yield_condition_and_plastic_tangent():
    ref = _load()
    r = list(ref.j2((0., .002, .003), E, H, Y))
    for s in r[1:]:
        assert s['peeq'] > 0
        assert math.isclose(abs(s['sigma_Pa']), Y + H * s['peeq'], rel_tol=1e-12)
    tangent = (r[2]['sigma_Pa'] - r[1]['sigma_Pa']) / (r[2]['strain'] - r[1]['strain'])
    assert math.isclose(tangent, E * H / (E + H), rel_tol=1e-9)
    assert r[0]['sigma_Pa'] == 0.0 and r[0]['peeq'] == 0.0


def test_j2_elastic_below_yield():
    ref = _load()
    e = 0.9 * Y / E
    s = list(ref.j2((0., e), E, H, Y))[-1]
    assert s['peeq'] == 0.0 and math.isclose(s['sigma_Pa'], E * e, rel_tol=1e-14)


def test_j2_elastic_unloading_and_reverse_yield():
    ref = _load()
    r = list(ref.j2((0., .003, .0025, -.003), E, H, Y))
    top, back, rev = r[1], r[2], r[3]
    assert back['peeq'] == top['peeq']
    assert math.isclose(back['sigma_Pa'] - top['sigma_Pa'], -E * .0005, rel_tol=1e-9)
    assert rev['sigma_Pa'] < 0 and rev['peeq'] > top['peeq']
    assert math.isclose(-rev['sigma_Pa'], Y + H * rev['peeq'], rel_tol=1e-12)


def test_j2_step_size_invariance():
    ref = _load()
    turning = (0., .003, 0., -.003)
    fine = [0.]
    for a, b in zip(turning[:-1], turning[1:]):
        fine += list(np.linspace(a, b, 101)[1:])
    coarse = list(ref.j2(turning, E, H, Y))
    by_fine = list(ref.j2(fine, E, H, Y))
    for k, c in enumerate(coarse):
        f = by_fine[100 * k]
        assert f['strain'] == pytest.approx(c['strain'], abs=1e-18)
        assert math.isclose(f['sigma_Pa'], c['sigma_Pa'], rel_tol=1e-9, abs_tol=1e-3)
        assert math.isclose(f['peeq'], c['peeq'], rel_tol=1e-9, abs_tol=1e-15)


def test_j2_path_matches_default():
    ref = _load()
    assert list(ref.j2()) == list(ref.j2((0, .003, 0, -.003), 210e9, 1e9, 250e6))
