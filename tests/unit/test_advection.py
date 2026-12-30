import numpy as np

from wam2layers.tracking.core import horizontal_advection


def test_advection():
    q = np.zeros((5, 5))
    q[2, 2] = 1
    u = np.ones((3, 4)) * 0.5
    v = np.ones((4, 3)) * 0.5
    tendency = horizontal_advection(q, u, v)
    expected = np.zeros((5, 5))
    expected[2, 2] = -1
    expected[1, 2] = 0.5  # north
    expected[2, 3] = 0.5  # east
    np.testing.assert_almost_equal(tendency, expected)
