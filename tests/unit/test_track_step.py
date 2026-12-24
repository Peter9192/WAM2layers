import numpy as np
import pytest

from wam2layers.tracking.core import track_step


@pytest.mark.parametrize(
    "s_end, leaves, s_track_end, losses, gains",
    [
        ((8, 12), 0, (8, 2), 0, 0),
        ((8, 1), 0, (8, 1), 1, 0),
        ((8, 12), 13, (0, 0), 0, 3),
    ],
    ids=["fits in the other layer", "does not fit", "more leaves than there is"],
)
def test_clipping(s_end, leaves, s_track_end, losses, gains):
    """Tracked moisture stays between 0 and all moisture, and the budget is closed.

    At the start, both layers have 10 kg m-2, and only that in the lower one is tracked.
    There is no wind or vertical flux, so only the storages at the end and the moisture
    that leaves the lower layer matter. Pairs of numbers are for the lower and upper layer.
    """

    def field(lower, upper):
        return np.stack([np.full((3, 3), float(lower)), np.full((3, 3), float(upper))])

    none = field(0, 0)
    result, found, lost, gained = track_step(
        s_track=field(10, 0),
        s_start=field(10, 10),
        s_end=field(*s_end),
        fx=none,
        fy=none,
        fz=none[0],
        enters=none,
        leaves=field(leaves, 0),
        area=1,
        dt=1,
        kvf=3,
    )

    middle = (..., 1, 1)  # there is no tracking along the edge
    np.testing.assert_allclose(result[middle], s_track_end)
    assert (lost[middle], gained[middle]) == (losses, gains)
    budget = 10 - found.sum(axis=0) - lost + gained
    np.testing.assert_allclose(result.sum(axis=0)[middle], budget[middle])
