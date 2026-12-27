import numpy as np
import pytest

from wam2layers.tracking.core import calculate_fz, diagnose_transport, divergence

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

    fz = calculate_fz(no_wind, no_wind, precip, evap, s0, s1, area=1e8, dt=TIMESTEP)

    np.testing.assert_allclose(fz, 0, atol=1e-12)


def test_transport_explains_the_change():
    """Water at the end = water at the start + what moved. The part that the input doesn't
    explain is the same fraction of the water in both layers."""
    rng = np.random.default_rng(seed=1)
    area, size, dt = 1e8, 1e4, 3600

    def random_input():
        s = rng.uniform(5, 20, (2, 5, 5))
        return {
            "s": s,
            "fx": rng.normal(0, 50, s.shape),
            "fy": rng.normal(0, 50, s.shape),
        }

    before, after = random_input(), random_input()
    precip, evap = rng.uniform(0, 1e-4, (2, 5, 5))

    fx, fy, fz = diagnose_transport(
        before, after, precip, evap, area, dy=size, dx=size, dt=dt
    )

    np.testing.assert_allclose(fx, (before["fx"] + after["fx"]) / 2 * size)
    np.testing.assert_allclose(fy, (before["fy"] + after["fy"]) / 2 * size)

    s_mean = (before["s"] + after["s"]) / 2
    change = -np.stack([divergence(u, v) for u, v in zip(fx, fy)]) / area
    change += [evap + fz, -fz] - precip * s_mean / s_mean.sum(axis=0)
    unexplained = (after["s"] - before["s"] - dt * change) / after["s"]
    np.testing.assert_allclose(unexplained[0], unexplained[1])
