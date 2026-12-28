import numpy as np
import xarray as xr

from wam2layers.preprocessing.layers import (
    convert_to_kg_water,
    correct_total_water,
    integrate,
)


def test_integrate_three_levels():
    """One level in the upper layer and two in the lower one, with an easy answer."""
    g = 9.80665
    levels = xr.Dataset(
        {
            "q": ("level", [0.001, 0.01, 0.01]),
            # 5000, 1000 and 2000 kg m-2
            "dp": ("level", [5000 * g, 1000 * g, 2000 * g]),
            "u": ("level", [20, 10, 1]),
            "v": ("level", [0, -10, 1]),
            "is_lower": ("level", [False, True, True]),
        }
    )
    water = convert_to_kg_water(levels.q, levels.dp)
    np.testing.assert_allclose(water, [5, 10, 20])

    layers = integrate(levels, water)
    expected = {"s_upper": 5, "s_lower": 30, "fx_upper": 100, "fx_lower": 120}
    expected |= {"fy_upper": 0, "fy_lower": -80}
    assert {name: round(layers[name].item(), 6) for name in layers} == expected


def test_correct_total_water():
    """A tenth more water in total means a tenth more in each level."""
    water = xr.DataArray([5.0, 10.0, 20.0], dims="level")
    corrected, correction = correct_total_water(water, xr.DataArray(38.5))
    np.testing.assert_allclose(corrected, [5.5, 11, 22])
    np.testing.assert_allclose(correction, 1.1)
