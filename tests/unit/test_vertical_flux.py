import numpy as np
import pytest

from wam2layers.tracking.core import calculate_fz

TIMESTEP = 600  # s


@pytest.mark.parametrize("precip, evap", [(0, 1e-4), (1e-4, 0), (1e-4, 1e-4)])
def test_no_vertical_flux_if_column_is_in_balance(precip, evap):
    """If precipitation and evaporation explain all changes, fz should be 0."""
    uniform = np.ones((3, 3))
    no_wind = np.zeros((2, 3, 3))

    # Both layers contain 10 kg m-2 on average, so they produce equal precipitation
    change_lower = (evap - precip / 2) * TIMESTEP
    change_upper = -precip / 2 * TIMESTEP
    s_mean = np.array([10 * uniform, 10 * uniform])
    change = np.array([change_lower * uniform, change_upper * uniform])

    fz = calculate_fz(
        fx=no_wind,
        fy=no_wind,
        s0=s_mean - change / 2,
        s1=s_mean + change / 2,
        precip=precip * uniform,
        evap=evap * uniform,
        area=1,
        dt=TIMESTEP,
        kvf=3,
    )

    np.testing.assert_allclose(fz, 0, atol=1e-12)
