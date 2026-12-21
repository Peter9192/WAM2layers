import numpy as np
import xarray as xr

from wam2layers.preprocessing.shared import move_negative_moisture


def test_move_negative_moisture():
    """Negative moisture goes to the level below, and the column total stays the same.

    Levels are from the top down. In the second column, two negative levels in a row
    pass their deficit on, down to a level that can take it.
    """
    cwv = xr.DataArray(
        np.array([[0.1, -0.2], [-0.3, -0.1], [1.0, 2.0]]),
        dims=["level", "longitude"],
    )
    fixed, moved = move_negative_moisture(cwv)

    np.testing.assert_allclose(fixed.values, [[0.1, 0], [0, 0], [0.7, 1.7]])
    np.testing.assert_allclose(fixed.sum("level"), cwv.sum("level"))
    np.testing.assert_allclose(moved, 0.3 + 0.2 + 0.3)


def test_negative_moisture_at_the_bottom_is_removed():
    """What is still negative at the bottom can't go anywhere, so it is set to 0."""
    cwv = xr.DataArray(np.array([[-0.5], [0.2]]), dims=["level", "longitude"])
    fixed, _ = move_negative_moisture(cwv)
    np.testing.assert_allclose(fixed.values, [[0], [0]])
