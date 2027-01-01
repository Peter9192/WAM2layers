import numpy as np
import pytest

from wam2layers.transport import calculate_fz, divergence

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

    grid = {"area": 1e8, "dy": 1e4, "dx": 1e4}
    fz, _ = calculate_fz(no_wind, no_wind, precip, evap, s0, s1, **grid, dt=TIMESTEP)

    np.testing.assert_allclose(fz[0, 1, 1], 0, atol=1e-12)  # unknown at the edges


def random_weather(rng, shape, n_layers=2):
    """Return the arguments of calculate_fz, with the weather of a random interval."""
    layers = (n_layers, *shape)
    fx, fy = rng.uniform(-100, 100, layers), rng.uniform(-100, 100, layers)
    precip, evap = rng.uniform(0, 1e-4, shape), rng.uniform(0, 1e-4, shape)
    s0, s1 = rng.uniform(5, 20, layers), rng.uniform(5, 20, layers)
    return fx, fy, precip, evap, s0, s1


GRID = {"area": 1e10, "dy": 1e5, "dx": np.linspace(1e5, 9e4, 5)[:, None]}


@pytest.mark.parametrize("n_layers", [2, 4])
def test_transport_explains_the_change(n_layers):
    """Water at the end = water at the start + what moved. The part that the input doesn't
    explain is the same fraction of the water in each layer."""
    dt = 3600
    weather = random_weather(np.random.default_rng(seed=1), (5, 6), n_layers)
    fx, fy, precip, evap, s0, s1 = weather

    fz, error = calculate_fz(*weather, **GRID, dt=dt)

    change = -divergence(fx, fy, **GRID)
    change[0] += evap
    change[:-1] += fz
    change[1:] -= fz
    change -= precip * (s0 + s1) / (s0 + s1).sum(axis=0)
    unexplained = s1 - s0 - dt * change
    lowest, *others = (unexplained / s1)[:, 1:-1, 1:-1]
    for layer in others:
        np.testing.assert_allclose(layer, lowest)
    np.testing.assert_allclose(unexplained.sum(axis=0), error * dt)


def test_divergence_of_known_wind():
    """Per m of its side, 1 kg/s more leaves a cell in the east than enters in the west."""
    fx = np.broadcast_to(np.arange(6.0), (2, 5, 6))
    result = divergence(fx, 0 * fx, area=100 * 200, dy=100, dx=200)
    np.testing.assert_allclose(result[:, 1:-1, 1:-1], 1 / 200)


@pytest.mark.parametrize("periodic_x", [True, False])
def test_vertical_flux_is_missing_at_the_edges(periodic_x):
    """It depends on the transport from all neighbours, so without them it's unknown."""
    weather = random_weather(np.random.default_rng(seed=1), shape=(5, 6))
    (fz,), _ = calculate_fz(*weather, **GRID, dt=3600, periodic_x=periodic_x)

    known = np.isfinite(fz)
    assert not known[[0, -1]].any()
    assert known[1:-1, 1:-1].all()
    assert (known[1:-1, [0, -1]] == periodic_x).all()

    if periodic_x:  # the world has no first column, so the result can't depend on it
        shifted = [np.roll(x, 2, axis=-1) for x in weather]
        (result,), _ = calculate_fz(*shifted, **GRID, dt=3600, periodic_x=True)
        np.testing.assert_allclose(result, np.roll(fz, 2, axis=-1))


def test_more_times_at_once():
    """The same as one time after the other."""
    rng = np.random.default_rng(seed=1)
    intervals = [random_weather(rng, shape=(5, 6)) for _ in range(3)]
    # Rain and evaporation have no layers, so time comes first there
    axis = [1 if field.ndim == 3 else 0 for field in intervals[0]]
    together = [np.stack(x, axis=a) for x, a in zip(zip(*intervals), axis)]
    (fz,), error = calculate_fz(*together, **GRID, dt=3600)
    for i, weather in enumerate(intervals):
        (one_fz,), one_error = calculate_fz(*weather, **GRID, dt=3600)
        expected = one_fz, one_error
        np.testing.assert_array_equal((fz[i], error[i]), expected)
