import numpy as np
import pytest

from wam2layers.tracking.core import (
    Grid,
    face_fluxes,
    horizontal_advection,
    net_outflow,
)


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
