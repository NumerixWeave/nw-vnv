import numpy as np
import pytest

from synth import TEST_CONV, annulus_mesh, mesh
from vvlib import fem

RNG = np.random.default_rng(7)


def distorted_hex():
    return (fem.CORNERS + 1) / 2 * [0.02, 0.01, 0.015] + RNG.uniform(-0.002, 0.002, size=(8, 3))


def test_partition_of_unity_and_kronecker():
    xi = RNG.uniform(-1, 1, size=(50, 3))
    assert np.allclose(fem.shape(xi).sum(axis=-1), 1.0, atol=1e-15)
    assert np.allclose(fem.dshape(xi).sum(axis=-2), 0.0, atol=1e-15)
    assert np.allclose(fem.shape(fem.CORNERS), np.eye(8))


def test_dshape_matches_finite_differences():
    xi = RNG.uniform(-1, 1, size=3)
    h = 1e-6
    fd = np.stack([(fem.shape(xi + h * e) - fem.shape(xi - h * e)) / (2 * h) for e in np.eye(3)], axis=-1)
    assert np.allclose(fem.dshape(xi), fd, atol=1e-9)


def test_gauss_points_reject_bad_order():
    with pytest.raises(ValueError):
        fem.gauss_points(np.ones((8, 3)))


@pytest.mark.parametrize('signs', [None, TEST_CONV['gauss_signs']])
def test_extrapolation_exact_for_linear_field(signs):
    Xe = distorted_hex()[None]
    xi, _ = fem.gauss_points(signs)
    a, c = RNG.normal(size=3), 3.0
    x_gp = fem.geometry(Xe, xi)[0]
    nodal = fem.gp_to_element_nodes(x_gp @ a + c, xi)
    assert np.allclose(nodal[0], Xe[0] @ a + c, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize('name', ['N03', 'V01', 'N01'])
def test_nodal_average_and_interpolation_exact_for_linear_field(name):
    m = mesh(name)
    xi, _ = fem.gauss_points(TEST_CONV['gauss_signs'])
    a = np.array([1.5, -2.0, 0.7])
    gp = fem.geometry(m.coords[m.conn], xi)[0] @ a
    nodal = fem.gp_to_nodes(gp, m.conn, len(m.coords), xi)
    assert np.allclose(nodal, m.coords @ a, rtol=1e-11, atol=1e-13)
    e = len(m.conn) // 2
    p = fem.shape(np.array([0.3, -0.2, 0.1])) @ m.coords[m.conn[e]]
    assert np.isclose(fem.interpolate(m.coords, m.conn, nodal, p), p @ a, rtol=1e-11)


def test_locate_outside_raises():
    m = mesh('N03')
    with pytest.raises(ValueError):
        fem.interpolate(m.coords, m.conn, np.zeros(len(m.coords)), [0.2, 0.005, 0.005])


def test_strain_of_linear_displacement():
    m = mesh('N04_pilot')
    G = RNG.normal(size=(3, 3)) * 1e-3
    eps = fem.strain(m.coords, m.conn, m.coords @ G.T, fem.gauss_points()[0])
    assert np.allclose(eps, 0.5 * (G + G.T), atol=1e-15)


def test_energies_of_uniform_states():
    m = mesh('V03')
    rho, E, nu = 7800.0, 210e9, 0.3
    V = fem.volume(m.coords, m.conn)
    assert np.isclose(V, 1e-4, rtol=1e-12)
    v = np.tile([0.1, -0.2, 0.3], (len(m.coords), 1))
    ke = 0.5 * rho * V * 0.14
    assert np.isclose(fem.kinetic_energy_consistent(m.coords, m.conn, rho, v), ke, rtol=1e-12)
    assert np.isclose(fem.lumped_mass(m.coords, m.conn, rho).sum(), rho * V, rtol=1e-12)
    eps = np.diag([1e-4, -2e-5, 3e-5])
    se = 0.5 * float(fem.energy_product(eps, E, nu)) * V
    assert np.isclose(fem.strain_energy(m.coords, m.conn, m.coords @ eps, E, nu), se, rtol=1e-10)


def test_voigt_round_trip_and_hooke():
    comps = TEST_CONV['stress_components']
    v = RNG.normal(size=(4, 8, 6))
    t = fem.voigt_to_tensor(v, comps)
    assert np.allclose(t, np.swapaxes(t, -1, -2)) and np.allclose(fem.tensor_to_voigt(t, comps), v)
    with pytest.raises(ValueError):
        fem.voigt_to_tensor(v, ('xx', 'yy', 'zz', 'xy', 'yx', 'xz'))
    s = fem.hooke(np.diag([1e-3, 0, 0]), 210e9, 0.3)
    lam, mu = fem.lame_parameters(210e9, 0.3)
    assert np.allclose(np.diag(s), [(lam + 2 * mu) * 1e-3, lam * 1e-3, lam * 1e-3])


def test_hoop_component():
    s = np.diag([1.0, 2.0, 3.0])
    assert np.isclose(fem.hoop(s, np.array([1.0, 0.0])), 2.0)
    assert np.isclose(fem.hoop(s, np.array([0.0, 1.0])), 1.0)


def test_hoop_component_with_shear():
    sxx, syy, sxy = 3.0, -1.0, 0.7
    s = np.array([[sxx, sxy, 0.4], [sxy, syy, -0.2], [0.4, -0.2, 5.0]])
    for th in (0.3, 1.1, 2.5, -0.8):
        c, n = np.cos(th), np.sin(th)
        expected = sxx * n * n + syy * c * c - 2 * sxy * n * c
        assert np.isclose(fem.hoop(s, np.array([2 * c, 2 * n])), expected, rtol=1e-14)


def _voigt_stiffness(E, nu):
    """6x6 isotropic stiffness acting on engineering strain (xx, yy, zz, yz, xz, xy), from the
    compliance matrix."""
    S = np.zeros((6, 6))
    S[:3, :3] = -nu / E
    np.fill_diagonal(S[:3, :3], 1 / E)
    S[3:, 3:] = np.eye(3) * 2 * (1 + nu) / E
    return np.linalg.inv(S)


def _engineering(eps):
    return np.array([eps[0, 0], eps[1, 1], eps[2, 2], 2 * eps[1, 2], 2 * eps[0, 2], 2 * eps[0, 1]])


def test_hooke_and_energy_with_shear():
    E, nu = 210e9, 0.3
    C = _voigt_stiffness(E, nu)
    for _ in range(5):
        a = RNG.normal(size=(3, 3)) * 1e-3
        eps = 0.5 * (a + a.T)
        sig_v = C @ _engineering(eps)
        sig = fem.hooke(eps, E, nu)
        comps = ('xx', 'yy', 'zz', 'yz', 'xz', 'xy')
        assert np.allclose(fem.tensor_to_voigt(sig, comps), sig_v, rtol=1e-12, atol=1e-3)
        assert np.isclose(fem.energy_product(eps, E, nu), sig_v @ _engineering(eps), rtol=1e-12)


def test_strain_energy_with_shear():
    m = mesh('V03')
    E, nu = 210e9, 0.3
    G = RNG.normal(size=(3, 3)) * 1e-4
    eps = 0.5 * (G + G.T)
    expected = 0.5 * float(_engineering(eps) @ _voigt_stiffness(E, nu) @ _engineering(eps)) * 1e-4
    assert np.isclose(fem.strain_energy(m.coords, m.conn, m.coords @ G.T, E, nu), expected, rtol=1e-10)


def test_kinetic_energy_of_linear_velocity():
    # v_z = z on the 1 m bar of section 1e-4 m^2 and 100 elements: the consistent mass gives
    # rho A / 6 exactly; the row-sum lumped mass gives the trapezoidal value rho A (1/3 + h^2/6) / 2.
    m = mesh('V03')
    rho, A, h = 7800.0, 1e-4, 0.01
    v = np.zeros_like(m.coords)
    v[:, 2] = m.coords[:, 2]
    ke_c = fem.kinetic_energy_consistent(m.coords, m.conn, rho, v)
    ke_l = 0.5 * float(np.sum(fem.lumped_mass(m.coords, m.conn, rho) * v[:, 2] ** 2))
    assert np.isclose(ke_c, rho * A / 6, rtol=1e-10)
    assert np.isclose(ke_l, 0.5 * rho * A * (1 / 3 + h * h / 6), rtol=1e-10)


def test_gauss_rule_3_exact_to_degree_5():
    xi, w = fem.gauss_rule(3)
    assert xi.shape == (27, 3) and np.isclose(w.sum(), 8.0, rtol=1e-14)
    f = np.prod(xi ** 4, axis=1) + np.prod(xi ** 5, axis=1)
    assert np.isclose(w @ f, (2 / 5) ** 3, rtol=1e-13)
    g = np.prod((1 - xi ** 2) ** 2, axis=1)
    assert np.isclose(w @ g, (16 / 15) ** 3, rtol=1e-13)
    xi2, w2 = fem.gauss_points()
    assert not np.isclose(w2 @ np.prod((1 - xi2 ** 2) ** 2, axis=1), (16 / 15) ** 3, rtol=1e-3)


def test_inverted_element_rejected():
    Xe = distorted_hex()[[4, 5, 6, 7, 0, 1, 2, 3]][None]
    with pytest.raises(ValueError, match='Jacobian'):
        fem.geometry(Xe, fem.gauss_points()[0])


def test_locate_curved_element_bounding_box():
    # Outer arc of the quarter annulus: a point on the arc between two outer nodes is inside the
    # bounding box of the chordal element but outside the element.
    m = annulus_mesh(4, 16)
    th = (7 + 0.5) * np.pi / 2 / 16
    outside = np.array([0.02 * np.cos(th), 0.02 * np.sin(th), 0.005])
    inside = np.array([0.0199 * np.cos(th), 0.0199 * np.sin(th), 0.005])
    assert fem.locate(m.coords, m.conn, outside) == []
    with pytest.raises(ValueError):
        fem.interpolate(m.coords, m.conn, np.zeros(len(m.coords)), outside)
    hits = fem.locate(m.coords, m.conn, inside)
    assert len(hits) == 1 and np.all(np.abs(hits[0][1]) <= 1)


def test_natural_coords_degenerate_element():
    Xe = np.zeros((8, 3))
    assert fem.natural_coords(Xe, np.array([0.1, 0.1, 0.1])) is None
