import numpy as np
from numpy.testing import assert_almost_equal, assert_array_equal

from wam2layers.preprocessing.utils import midpoints
from wam2layers.scripts.era5_model_levels import get_edges, load_era5_ab


def test_midpoints():
    a = np.array([1, 2, 3])
    result = midpoints(a)
    expected = [1.5, 2.5]
    assert_array_equal(result, expected)


def test_get_edges():
    """With all levels, these are the edges in the table."""
    original_a, original_b = load_era5_ab()
    a, b = get_edges(tuple(range(1, 138)))
    assert_array_equal(original_a, a)
    assert_array_equal(original_b, b)


def test_get_edges_of_some_levels():
    """Halfway between the levels, and together they are the whole atmosphere."""
    original_a, original_b = load_era5_ab()
    a, b = get_edges((20, 100, 137))
    middle = midpoints(original_b)
    assert_array_equal(a[[0, -1]], original_a[[0, -1]])
    expected = [0, (middle[19] + middle[99]) / 2, (middle[99] + middle[136]) / 2, 1]
    assert_almost_equal(b, expected)
