import numpy as np
import pytest

from wam2layers.tracking import advect


def test_advection():
    """Of the water in each cell, half goes to the north and half to the east."""
    fraction = np.zeros((1, 5, 5))
    fraction[0, 2, 2] = 1
    wind = np.full((1, 5, 5), 0.5)
    expected = np.zeros((1, 5, 5))
    expected[0, 2, 2] = -1
    expected[0, 1, 2] = 0.5  # north
    expected[0, 2, 3] = 0.5  # east
    np.testing.assert_almost_equal(advect(fraction, wind, wind), expected)


@pytest.mark.parametrize("periodic", [True, False])
def test_nothing_disappears(periodic):
    """What leaves one cell enters another, and nothing moves through the edges."""
    fraction, eastward, northward = np.random.default_rng(1).uniform(
        -1, 1, (3, 2, 5, 6)
    )
    change = advect(fraction, eastward, northward, periodic)
    np.testing.assert_allclose(change.sum(axis=(1, 2)), 0, atol=1e-12)

    if periodic:  # the world has no first column, so the result can't depend on it
        rolled = [np.roll(x, 2, axis=2) for x in [fraction, eastward, northward]]
        result = advect(*rolled, around_the_world=True)
        np.testing.assert_allclose(result, np.roll(change, 2, axis=2))


def test_edge_is_closed():
    """Water that reaches the last column only continues in the first one if periodic."""
    fraction, wind = np.zeros((1, 3, 4)), np.ones((1, 3, 4))
    fraction[:, :, -1] = 1
    assert (advect(fraction, wind, 0 * wind, around_the_world=True)[:, :, 0] == 1).all()
    assert (
        advect(fraction, wind, 0 * wind, around_the_world=False)[:, :, 0] == 0
    ).all()
