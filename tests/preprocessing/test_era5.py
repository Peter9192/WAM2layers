import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_almost_equal, assert_array_equal

from wam2layers.atmosphere.era5 import get_edges, load_era5_ab, model_level_edges
from wam2layers.atmosphere.utils import midpoints


def test_midpoints():
    a = np.array([1, 2, 3])
    result = midpoints(a)
    expected = [1.5, 2.5]
    assert_array_equal(result, expected)


@pytest.mark.parametrize("levels", ["all", [20, 100, 137]])
def test_layers_span_the_atmosphere(levels):
    """The thickness of all layers together is the surface pressure."""
    surface_pressure = xr.DataArray([100_000.0, 60_000.0], dims="longitude")
    dp = model_level_edges(surface_pressure, levels).diff("level")
    assert dp.level[-1] == 137
    np.testing.assert_allclose(dp.sum("level"), surface_pressure)


# This test fails, would be nice to have a proper way to do it.
# By using @xfail, we tell pytest that this test is expected to fail
@pytest.mark.xfail(reason="Reconstruction of edges is not exact.")
def test_get_edges():
    original_a, original_b = load_era5_ab()

    all_levels = list(range(1, 138))
    reconstructed_a, reconstructed_b = get_edges(all_levels)
    assert_almost_equal(original_a, reconstructed_a)
    assert_almost_equal(original_b, reconstructed_b)
