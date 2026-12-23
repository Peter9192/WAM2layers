import numpy as np
import pytest

from wam2layers.tracking.core import horizontal_advection


@pytest.mark.parametrize("sign, gains", [(1, [(1, 2), (2, 3)]), (-1, [(3, 2), (2, 1)])])
def test_advection(sign, gains):
    """With wind from the southwest, cells in the north and east gain, and vice versa."""
    s = np.zeros((5, 5))
    s[2, 2] = 1
    f = np.full((5, 5), sign * 0.5)
    expected = np.zeros((5, 5))
    expected[2, 2] = -1
    for cell in gains:
        expected[cell] = 0.5
    np.testing.assert_almost_equal(horizontal_advection(s, f, f), expected)


def test_advection_across_periodic_boundary():
    s, f = np.zeros((3, 4)), np.full((3, 4), 0.5)
    s[1, 3] = 1
    gain = horizontal_advection(s, f, 0 * f, periodic_x=True)
    np.testing.assert_almost_equal(gain[1], [0.5, 0, 0, -0.5])
