import numpy as np
import pytest

from wam2layers.tracking import make_it_fit


@pytest.mark.parametrize(
    "tracked, water, expected, lost, gained",
    [
        ((10, 0), (8, 12), (8, 2), 0, 0),
        ((10, 0), (8, 1), (8, 1), 1, 0),
        ((-3, 0), (8, 12), (0, 0), 0, 3),
        ((9, 2, 4), (8, 4, 3), (8, 4, 3), 0, 0),
    ],
    ids=[
        "fits in the other layer",
        "does not fit",
        "more left than there was",
        "three layers",
    ],
)
def test_clipping(tracked, water, expected, lost, gained):
    """Tracked water stays between 0 and all water, and the budget is closed.

    The numbers are for each layer, with the lowest one first.
    """
    tracked, water = np.reshape(tracked, (-1, 1, 1)), np.reshape(water, (-1, 1, 1))
    result, too_much, too_little = make_it_fit(tracked, water)

    np.testing.assert_array_equal(result.flatten(), expected)
    assert (too_much.sum(), too_little.sum()) == (lost, gained)
    assert result.sum() == tracked.sum() - lost + gained
