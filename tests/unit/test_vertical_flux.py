import numpy as np
import pytest

from wam2layers.model.vertical import calculate_fz

TIMESTEP = 600  # s


@pytest.mark.parametrize("precip, evap", [(0, 1e-4), (1e-4, 0), (1e-4, 1e-4)])
def test_no_vertical_flux_if_column_is_in_balance(precip, evap):
    """If precipitation and evaporation explain all changes, fz should be 0."""
    uniform = np.ones((3, 3))
    no_wind = np.zeros((2, 2, 3, 3))  # through the sides of the cells

    # Both layers contain 10 kg m-2 on average, so they produce equal precipitation
    change_lower = (evap - precip / 2) * TIMESTEP
    change_upper = -precip / 2 * TIMESTEP
    s_mean = np.array([10 * uniform, 10 * uniform])
    change = np.array([change_lower * uniform, change_upper * uniform])

    fz = calculate_fz(
        fx=no_wind[0],
        fy=no_wind[1],
        s0=s_mean - change / 2,
        s1=s_mean + change / 2,
        precip=precip * uniform,
        evap=evap * uniform,
        area=1,
        dt=TIMESTEP,
        kvf=3,
    )

    np.testing.assert_allclose(fz, 0, atol=1e-12)


def test_vertical_flux_is_limited():
    """The gross vertical flux can at most empty the layer with the least moisture.

    Here 8 kg/m2 moves down during the step, but the layers hold 5 and 6 on average.
    With kvf = 3, the gross flux is 4 times the net flux, so the net flux is limited
    to 5 / 4.
    """
    uniform = np.ones((3, 3))
    no_wind = np.zeros((2, 2, 3, 3))  # through the sides of the cells
    fz = calculate_fz(
        fx=no_wind[0],
        fy=no_wind[1],
        s0=np.array([1 * uniform, 10 * uniform]),
        s1=np.array([9 * uniform, 2 * uniform]),
        precip=0 * uniform,
        evap=0 * uniform,
        area=1,
        dt=TIMESTEP,
        kvf=3,
    )
    np.testing.assert_allclose(fz * TIMESTEP, 5 / 4)


def test_vertical_flux_between_three_layers():
    """The flux through each interface is what the layers below it gained.

    The top layer loses 3, the middle one gains 1 and the bottom one 2, so 2 passes the
    lower interface and 3 the upper one. With kvf = 0, the limit does not act.
    """
    uniform = np.ones((3, 3))
    no_wind = np.zeros((3, 3, 3))  # three layers
    s0 = np.array([10 * uniform, 10 * uniform, 10 * uniform])
    s1 = np.array([12 * uniform, 11 * uniform, 7 * uniform])
    fz = calculate_fz(
        no_wind, no_wind, s0, s1, 0 * uniform, 0 * uniform, area=1, dt=1, kvf=0
    )
    np.testing.assert_allclose(fz[:, 1, 1], [2, 3])


def test_middle_layer_is_shared_between_its_sides():
    """A layer between two others can't lose more than it holds through both sides.

    The middle layer gives 1 to the layer below and 1 to the layer above. With kvf = 1
    the gross flux through each side is twice that, 4 in all, more than the 3 it holds
    on average. Each side may take half of it: a gross flux of 1.5, so a net flux of
    0.75. Limiting each side on its own allows a net flux of 1.5, so all 4 would leave.
    """
    uniform = np.ones((3, 3))
    no_wind = np.zeros((3, 3, 3))
    s0 = np.array([10 * uniform, 4 * uniform, 10 * uniform])
    s1 = np.array([11 * uniform, 2 * uniform, 11 * uniform])
    fz = calculate_fz(
        no_wind, no_wind, s0, s1, 0 * uniform, 0 * uniform, area=1, dt=1, kvf=1
    )
    np.testing.assert_allclose(fz[:, 1, 1], [0.75, -0.75])
