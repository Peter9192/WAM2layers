import numpy as np
import pytest

from wam2layers.tracking.core import calculate_fz

TIMESTEP = 600  # s


@pytest.mark.parametrize("precip, evap", [(0, 1e-4), (1e-4, 0), (1e-4, 1e-4)])
def test_no_vertical_flux_if_column_is_in_balance(precip, evap):
    """If precipitation and evaporation explain all changes, fz should be 0."""
    uniform = np.ones((2, 3, 3))  # lower and upper layer
    no_wind = 0 * uniform

    # Both layers contain 10 kg m-2 on average, so they produce equal precipitation
    change_lower = (evap - precip / 2) * TIMESTEP
    change_upper = -precip / 2 * TIMESTEP
    change = np.reshape([change_lower, change_upper], (2, 1, 1)) * uniform
    s0, s1 = 10 - change / 2, 10 + change / 2

    fz = calculate_fz(
        no_wind, no_wind, precip, evap, s0, s1, area=1e8, dt=TIMESTEP, kvf=3
    )

    np.testing.assert_allclose(fz, 0, atol=1e-12)
