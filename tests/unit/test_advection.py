import numpy as np

from wam2layers.tracking.core import Grid, face_fluxes, horizontal_advection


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
