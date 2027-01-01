import numpy as np

from wam2layers.tracking import limit


def make_step(eastward=0, northward=0, downward=0):
    """Return a timestep with 10 kg in each cell of the lower layer and 6 in the upper."""
    water = np.stack([np.full((3, 3), 10.0), np.full((3, 3), 6.0)])
    return {
        "start": water,
        "end": water,
        "eastward": np.full((2, 3, 3), float(eastward)),
        "northward": np.full((2, 3, 3), float(northward)),
        "downward": np.full((1, 3, 3), float(downward)),
    }


def test_no_wind():
    """Without wind, the fluxes should stay 0, and not become NaN."""
    step = limit(make_step(), mixing_factor=3)
    for name in ["eastward", "northward", "downward"]:
        np.testing.assert_array_equal(step[name], 0)


def test_strong_wind():
    """At most half of the water moves: 5 and 3 kg. The direction stays the same."""
    step = limit(make_step(eastward=8, northward=-2), mixing_factor=3)
    np.testing.assert_allclose(step["eastward"][:, 1, 1], [4, 2.4])
    np.testing.assert_allclose(step["northward"][:, 1, 1], [-1, -0.6])


def test_strong_vertical_flux_in_three_layers():
    """A layer in the middle loses water through two boundaries: at most half through each."""
    step = make_step()
    step["start"] = step["end"] = np.stack(
        [np.full((3, 3), x) for x in [10.0, 6.0, 2.0]]
    )
    step["eastward"] = step["northward"] = np.zeros((3, 3, 3))
    step["downward"] = np.stack([np.full((3, 3), -5.0), np.full((3, 3), 5.0)])
    step = limit(step, mixing_factor=1)
    np.testing.assert_allclose(step["downward"][:, 1, 1], [-3, 2])


def test_strong_vertical_flux():
    """At most the 6 kg in the upper layer moves. The mixing doesn't limit the net flux."""
    for downward, expected in [(1, 1), (5, 5), (-8, -6)]:
        step = limit(make_step(downward=downward), mixing_factor=3)
        np.testing.assert_allclose(step["downward"], expected)


def test_strong_mixing():
    """The layers of 10 and 6 kg exchange at most what mixes them completely, see `limit`."""
    for downward, expected in [(1, 3), (2, 10 * 4 / 16), (-2, 8 * 6 / 16)]:
        step = limit(make_step(downward=downward), mixing_factor=3)
        np.testing.assert_allclose(step["mixed"], expected)
