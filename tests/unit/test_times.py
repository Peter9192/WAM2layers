from itertools import pairwise

import numpy as np

from wam2layers.tracking.core import reverse, split

# All water goes from 6 to 12 kg, and 3 kg of each flux moves
FLUXES = ["eastward", "northward", "downward", "rain", "evaporation"]
INTERVAL = {"start": np.array(6.0), "end": np.array(12.0)}
INTERVAL |= {name: np.array(3.0) for name in FLUXES}


def test_equal_timesteps():
    """Each step continues where the last one ended, and all steps together are the interval."""
    steps = list(split(INTERVAL, 8))
    assert (steps[0]["start"], steps[-1]["end"]) == (6, 12)
    for step, next_step in pairwise(steps):
        assert step["end"] == next_step["start"] == step["start"] + 6 / 8
    for name in FLUXES:
        assert sum(step[name] for step in steps) == 3


def test_backward_has_the_same_steps_in_reverse():
    backward = list(split(reverse(INTERVAL), 8))
    assert [reverse(step) for step in backward[::-1]] == list(split(INTERVAL, 8))
