import numpy as np

from wam2layers.tracking.core import limit_exchange, limit_wind


def make_step(eastward=0, northward=0, downward=0):
    """Return a timestep with 10 kg in each cell of the lower layer and 6 in the upper."""
    water = np.stack([np.full((3, 3), 10.0), np.full((3, 3), 6.0)])
    return {
        "water_start": water,
        "water_end": water,
        "eastward": np.full((2, 3, 3), float(eastward)),
        "northward": np.full((2, 3, 3), float(northward)),
        "downward": np.full((3, 3), float(downward)),
    }


def test_no_wind():
    """Without wind, the fluxes should stay 0, and not become NaN."""
    step, factor = limit_wind(make_step())

    np.testing.assert_array_equal(step["eastward"], 0)
    np.testing.assert_array_equal(step["northward"], 0)
    np.testing.assert_array_equal(factor, 1)


def test_strong_wind():
    """At most half of the water moves: 5 and 3 kg. The direction stays the same."""
    step, factor = limit_wind(make_step(eastward=8, northward=-2))

    np.testing.assert_allclose(step["eastward"][:, 1, 1], [4, 2.4])
    np.testing.assert_allclose(step["northward"][:, 1, 1], [-1, -0.6])
    np.testing.assert_allclose(factor[:, 1, 1], [0.5, 0.3])


def test_strong_vertical_flux():
    """With the mixing, 1 + 3 times the net flux can at most be the 6 kg in the upper layer."""
    for downward, expected in [(1, 1), (5, 1.5), (-5, -1.5)]:
        step = limit_exchange(make_step(downward=downward), mixing=3)
        np.testing.assert_allclose(step["downward"], expected)
