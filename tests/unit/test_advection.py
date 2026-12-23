import numpy as np
import pytest

from wam2layers.model.grid import Grid, face_fluxes, net_outflow
from wam2layers.model.solvers.limiters import limited_advection
from wam2layers.model.solvers.mpdata import mpdata_advection
from wam2layers.model.solvers.upwind import horizontal_advection


def test_advection():
    """With the same wind everywhere, a fraction moves to the cells downwind."""
    q = np.zeros((5, 5))
    q[2, 2] = 1
    uniform = np.full((5, 5), 0.5)
    fx, fy = face_fluxes(uniform, uniform, Grid.create(1, 1, 1, (5, 5)))
    tendency = horizontal_advection(q, fx, fy)
    expected = np.zeros((5, 5))
    expected[2, 2] = -1
    expected[1, 2] = 0.5  # north
    expected[2, 3] = 0.5  # east
    np.testing.assert_almost_equal(tendency, expected)


def test_periodic():
    """On a periodic grid, what leaves on the east side comes back on the west side."""
    q = np.zeros((3, 4))
    q[1, 3] = 1
    eastward = np.full((3, 4), 0.5)
    fx, fy = face_fluxes(
        eastward, 0 * eastward, Grid.create(1, 1, 1, (3, 4), periodic=True)
    )
    tendency = horizontal_advection(q, fx, fy)
    assert tendency[1, 3] == -0.5
    assert tendency[1, 0] == 0.5


@pytest.mark.parametrize("periodic", [False, True])
def test_outer_faces(periodic):
    """Only interior faces carry a flux: M x (N-1) east-west, (M-1) x N north-south.

    On a periodic grid, the east side of the last column is interior too. Either way,
    nothing leaves the grid through its faces, so the net outflows add up to zero.
    """
    M, N = 4, 5
    rng = np.random.default_rng(0)
    u, v = rng.uniform(0.5, 1, (M, N)), rng.uniform(0.5, 1, (M, N))
    fx, fy = face_fluxes(u, v, Grid.create(1, 1, 1, (M, N), periodic=periodic))

    interior_east = M * N if periodic else M * (N - 1)
    assert np.count_nonzero(fx) == interior_east
    assert np.count_nonzero(fy) == (M - 1) * N
    assert not fy[-1].any()  # the south side of the last row
    assert abs(net_outflow(fx, fy).sum()) < 1e-12


@pytest.mark.parametrize("scheme", ["mpdata", "mc"])
def test_uniform_fraction_stays_uniform(scheme):
    """Where all moisture has the same tracked fraction, it keeps that fraction.

    Also where the wind converges and the mass per cell differs: the corrections must
    not mistake a change in mass for a change in the fraction.
    """
    rng = np.random.default_rng(1)
    mass = rng.uniform(1, 2, (6, 7))
    u, v = rng.uniform(-0.2, 0.2, (6, 7)), rng.uniform(-0.2, 0.2, (6, 7))
    fx, fy = face_fluxes(u, v, Grid.create(1, 1, 1, (6, 7)))
    s = np.full((6, 7), 0.3)
    if scheme == "mpdata":
        transport = mpdata_advection(s, fx, fy, mass, 1)
    else:
        transport = limited_advection(s, fx, fy, mass, 1, scheme)
    new_mass = mass - net_outflow(fx, fy)
    np.testing.assert_allclose((s * mass + transport) / new_mass, 0.3, rtol=1e-12)


def test_mpdata_nonoscillatory():
    """A block with sharp edges stays between 0 and 1; without the option it doesn't."""
    start = np.array(3 * [(abs(np.arange(-40, 41)) <= 6).astype(float)])
    u, v, mass = np.full(start.shape, 0.2), np.zeros(start.shape), np.ones(start.shape)
    highest = {}
    for nonoscillatory in [True, False]:
        s = start
        for _ in range(100):
            s = s + mpdata_advection(s, u, v, mass, 1, True, nonoscillatory)
        assert s.min() >= 0
        highest[nonoscillatory] = s.max()
    assert highest[True] <= 1 + 1e-12
    assert highest[False] > 1.01


def test_every_scheme_has_a_solver():
    """The schemes in the config are the solvers in the table, and the other way round."""
    from typing import get_args

    from wam2layers.config import Config
    from wam2layers.model.solvers import SOLVERS

    schemes = get_args(Config.model_fields["advection_scheme"].annotation)
    assert set(schemes) == set(SOLVERS)
