"""TiFEM output conventions used by the extractors.

A value of None means the convention has not been confirmed against the solver source. Every
quantity that depends on an unconfirmed convention is reported as blocked, with the reason, and
is not computed. When a value is filled in, cite the solver file and line next to it.

Conventions that the extractors use without a citation, and how each run checks them:
- Node rows of nodal fields follow the ascending node labels of the input .inp file, and element
  rows of Gauss point fields follow the ascending element labels. FastDump runs are compared with
  X0.bin and conn.bin when present; every run reports Dirichlet residuals on named node sets.
- Nodal vector fields (displacement, velocity) have components x, y, z in the mesh frame, in m and
  m/s. Checked by the same Dirichlet residuals.
- The metadata time of a step is the physical time of the fields in that step, in s.
"""
import numpy as np

from .fem import HEX20_GAUSS_SIGNS, TET4_POINTS, TET10_POINTS, solver_rule

# Names of the six stress components of Gauss point stress arrays of shape (Ne, nGP, 6), in storage
# order; Cauchy stress in Pa (small strain), tension positive.
# Source: tifem FE_Integrators/_pf_base.py:1036 and ticonstit bricks/j2_small_strain.py:5
# at NumerixWeave 54d91cb39.
STRESS_COMPONENTS = ('xx', 'yy', 'zz', 'xy', 'xz', 'yz')

# Natural coordinates of the 8 Gauss points in storage order, as signs of 1/sqrt(3), shape (8, 3),
# relative to the C3D8 node order of the input mesh: xi varies slowest, zeta fastest.
# Source: tifem Ref_elements/HEX8.py:251-253 (fill_GPs) at NumerixWeave 54d91cb39.
GAUSS_SIGNS = ((-1, -1, -1), (-1, -1, 1), (-1, 1, -1), (-1, 1, 1),
               (1, -1, -1), (1, -1, 1), (1, 1, -1), (1, 1, 1))

# The same for hex20, relative to the C3D20 node order: xi varies fastest, zeta slowest.
# Source: tifem Ref_elements/HEX20.py:276-283 (fill_GPs) at NumerixWeave 54d91cb39.
GAUSS_SIGNS_HEX20 = tuple(tuple(int(v) for v in row) for row in HEX20_GAUSS_SIGNS)

# Natural coordinates of the tetrahedron integration points in storage order, relative to the C3D4
# and C3D10 node order: the centroid for tet4; for tet10 the point nearest corner 1 first, then
# those nearest corners 2, 3 and 4 (coordinates g = (5 - sqrt 5) / 20 and h = (5 + 3 sqrt 5) / 20).
# Source: tifem Ref_elements/Tet4.py:43-48 and Ref_elements/Tet10.py:177-186 (fill_GPs) at
# NumerixWeave 69799b6ef. Gauss point fields have shape (Ne, 1, 6) and (Ne, 4, 6): the solver
# places them on (nelm, element.nGP), tifem Sim_managers/allocation/field_allocator.py:635-640.
GAUSS_POINTS_TET4 = tuple(tuple(float(v) for v in row) for row in TET4_POINTS)
GAUSS_POINTS_TET10 = tuple(tuple(float(v) for v in row) for row in TET10_POINTS)

# Convention that holds the integration point order of each element type.
GAUSS_KEY = {'hex8': 'gauss_signs', 'hex20': 'gauss_signs_hex20', 'tet4': 'gauss_points_tet4',
             'tet10': 'gauss_points_tet10'}
# Integration points per element in the solver output, by element type.
GAUSS_COUNT = {'hex8': 8, 'hex20': 8, 'tet4': 1, 'tet10': 4}

# Time at which the written velocity applies, relative to the metadata time of its step, in units
# of dt (0.0: same instant as displacement; -0.5: half a step earlier). The explicit strategy is
# velocity Verlet, so velocity and displacement are written at the same instant.
# Source: tifem Sim_managers/strategies/explicit_dynamic.py:486, 860 and 1727 at NumerixWeave
# 54d91cb39. Runs agree: the drive residual is at rounding level for 0.0 and about
# pi dt / (2 T) for -0.5.
VELOCITY_TIME_SHIFT_DT = 0.0


class ConventionError(RuntimeError):
    """Raised when a quantity needs a convention that has not been confirmed."""


def resolve(overrides=None):
    """Conventions in force: module values updated with an optional mapping of overrides
    (keys 'stress_components', 'gauss_signs', 'gauss_signs_hex20', 'gauss_points_tet4',
    'gauss_points_tet10', 'velocity_time_shift_dt')."""
    out = dict(stress_components=STRESS_COMPONENTS, gauss_signs=GAUSS_SIGNS, gauss_signs_hex20=GAUSS_SIGNS_HEX20,
               gauss_points_tet4=GAUSS_POINTS_TET4, gauss_points_tet10=GAUSS_POINTS_TET10,
               velocity_time_shift_dt=VELOCITY_TIME_SHIFT_DT)
    for k, v in (overrides or {}).items():
        if k not in out:
            raise KeyError(f'unknown convention {k!r}')
        out[k] = v
    return out


def missing(conv, *names):
    """Names among `names` whose convention is still None."""
    return [n for n in names if conv[n] is None]


def gauss_xi(conv, element):
    """Natural coordinates (nGP, 3) of the solver's integration points of `element` in storage
    order, from the conventions `conv`."""
    nodes = {'hex8': 8, 'hex20': 20, 'tet4': 4, 'tet10': 10}[element]
    return solver_rule(nodes, np.asarray(conv[GAUSS_KEY[element]], dtype=float))[0]
