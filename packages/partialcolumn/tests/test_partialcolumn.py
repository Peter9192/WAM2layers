import numpy as np
import pytest

import partialcolumn
from partialcolumn import Layers, Points

LEVELS = np.array([100.0, 200, 300, 500, 700, 850, 925, 1000])
RNG = np.random.default_rng(1)
SURFACE = RNG.uniform(550, 1030, (5, 6))  # some columns miss the lowest levels, others don't
BOUNDARY = RNG.uniform(150, 540, (5, 6))


def primitive(p):
    """Integral of the line 3 + 0.02 p."""
    return 3 * p + 0.01 * p**2


@pytest.mark.parametrize("order", [1, -1])
def test_a_straight_line_is_exact(order):
    p = LEVELS[::order]
    values = np.where(p[:, None, None] > SURFACE, 1e9, 3 + 0.02 * p[:, None, None])
    columns = Points(p, start=0, end=SURFACE)
    ends = 3.0, 3 + 0.02 * SURFACE
    for a, b in [(0, BOUNDARY), (BOUNDARY, SURFACE), (0, SURFACE), (BOUNDARY, BOUNDARY + 7)]:
        expected = primitive(b) - primitive(a)
        np.testing.assert_allclose(columns.between(a, b).integral(values, *ends), expected)
        np.testing.assert_allclose(columns.between(a, b).mean(values, *ends), expected / (b - a))


def test_parts_add_up():
    p = np.sort(RNG.uniform(0, 1000, (9, 5, 6)), axis=0)
    columns = Points(p, 0, 1000)
    values = RNG.normal(size=p.shape)
    parts = columns.between(0, BOUNDARY), columns.between(BOUNDARY, 1000)
    whole = columns.between(0, 1000)
    np.testing.assert_allclose(sum(part.integral(values) for part in parts), whole.integral(values))
    np.testing.assert_allclose(sum(part.thickness for part in parts), whole.thickness)


def test_against_numpy_trapezoid():
    p = np.sort(RNG.uniform(0, 1000, 12))
    values = RNG.normal(size=12)
    x = np.sort([*p, 300, 640])
    y = np.interp(x, p, values)
    keep = (x >= 300) & (x <= 640)
    result = Points(p).between(300, 640).integral(values)
    assert result == pytest.approx(np.trapezoid(y[keep], x[keep]))


def test_without_values_at_the_ends_the_nearest_point_is_used():
    values = np.array([7.0, 2, 2, 5])
    columns = Points([10.0, 20, 30, 40], start=4, end=33)  # the last point is outside
    assert columns.between(4, 10).mean(values) == pytest.approx(7)
    assert columns.between(30, 33).mean(values) == pytest.approx(2)


@pytest.mark.parametrize("order", [1, -1])
def test_layers(order):
    edges = np.array([0.0, 10, 30, 60])[::order]
    values = np.array([1.0, 2, 3])[::order]
    layers = Layers(edges)
    assert layers.between(0, 60).integral(values) == 10 + 40 + 90
    assert layers.between(5, 40).integral(values) == 5 + 40 + 30
    np.testing.assert_allclose(layers.between(0, np.array([10, 20])).integral(values), [10, 30])
    assert np.isnan(layers.between(70, 80).mean(values))


def test_product_of_two_fields():
    part = Points(LEVELS, 0, SURFACE).between(0, SURFACE)
    twice = part.sample(np.full(8, 3.0)) * part.sample(np.full(8, 2.0)) * part.thickness
    np.testing.assert_allclose(twice.sum(axis=0), 6 * SURFACE)


def test_nonsense_is_refused():
    with pytest.raises(ValueError, match="only increase"):
        Points([1, 3, 2])
    with pytest.raises(ValueError, match="before its end"):
        Points([1, 2, 3], start=5, end=4)
    with pytest.raises(TypeError, match="Averages over layers"):
        Layers([0, 1, 2]).between(0, 1).integral([1, 2], end=3)


def test_xarray():
    xr = pytest.importorskip("xarray")
    p = xr.DataArray(LEVELS, dims="level")
    surface = xr.DataArray(SURFACE, dims=("lat", "lon"), coords={"lat": range(5)})
    boundary = xr.DataArray(BOUNDARY[0], dims="lon")
    values = (3 + 0.02 * p).expand_dims(time=2, lat=5, lon=6).transpose("time", "lat", "lon", "level")
    ends = 3.0, 3 + 0.02 * surface
    result = partialcolumn.integral(values, p, boundary, surface, "level", (0, surface), ends)
    assert result.dims == ("time", "lat", "lon")
    assert list(result.lat) == list(range(5))
    np.testing.assert_allclose(result[1], primitive(SURFACE) - primitive(BOUNDARY[0]))

    edges = xr.DataArray([0.0, 10, 30], dims="level")
    averages = xr.DataArray([[1.0, 2], [3, 5]], dims=("x", "level"))
    np.testing.assert_allclose(partialcolumn.mean(averages, edges, 0, 20, "level"), [1.5, 4])
    with pytest.raises(ValueError, match="as many positions"):
        partialcolumn.mean(averages, p, 0, 20, "level")
