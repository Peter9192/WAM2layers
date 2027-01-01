"""Tracking on a grid on a flat map, such as a Lambert projection, where north is not up everywhere."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from matplotlib import pyplot as plt
from test_data.samples import atmosphere, lambert_grid, turn_to_grid

import wam2layers as wam
from wam2layers.preprocessing import apply_conventions, close_balance
from wam2layers.tracking import get_budget
from wam2layers.utils.grid import (
    EARTH_RADIUS,
    get_cell_sizes,
    select_domain,
    to_xyz,
    turn_to_north,
)

# Far from 8 degrees east, so that north is 16 degrees to the left of up
GRID = lambert_grid(size=22000, rows=70, columns=80, centre=(1.5e6, 0))
START = pd.Timestamp("2021-07-10")


@pytest.fixture(scope="module")
def wam_input():
    """Return a day in which air turns around an axis, with the same amount of water everywhere."""
    air = atmosphere(START, GRID.latitude, GRID.longitude)
    u, v = turn_to_grid(air.u, air.v)
    water = xr.full_like(u, 20) * xr.DataArray([1, 1], {"layer": ["lower", "upper"]})
    times = pd.date_range(START, periods=9, freq="3h")
    layers = xr.Dataset({"s": water, "fx": water * u, "fy": water * v})
    layers = layers.expand_dims(time=times)
    none = xr.zeros_like(layers.s.isel(layer=0, drop=True))
    layers = close_balance(layers.assign(precip=none, evap=none))
    credit = {"source": "Test", "references": "A paper", "license": "CC0"}
    return apply_conventions(layers, "Test", credit)


def test_direction_of_the_grid():
    """And the size of the cells: at 50 degrees north, distances on the map are true."""
    u, v = xr.full_like(GRID.latitude, 3), xr.full_like(GRID.latitude, 4)
    there = turn_to_grid(u, v)
    xr.testing.assert_allclose(turn_to_north(*there)[0], u)
    xr.testing.assert_allclose(turn_to_north(*there)[1], v)
    # At 8 + d degrees east, the map is turned by d * sin(50)
    x, y = turn_to_north(xr.ones_like(u), xr.zeros_like(u))
    turned = -np.degrees(np.arctan2(y, x))[1:-1, 1:-1]
    expected = (GRID.longitude - 8) * np.sin(np.radians(50))
    np.testing.assert_allclose(turned, expected[1:-1, 1:-1], atol=0.05)

    area, dy, dx = get_cell_sizes(GRID)
    here = abs(GRID.latitude.values - 50) < 0.2
    np.testing.assert_allclose(dx[here], 22000, rtol=1e-3)
    np.testing.assert_allclose(area[here], 22000**2, rtol=1e-3)


def test_input_is_accepted(wam_input, caplog):
    wam.check_input(wam_input, box=(25, 48, 35, 52))
    assert not caplog.text
    residual = abs(wam_input.residual).max() * 86400  # mm per day, of 40 mm of water
    assert residual < 0.1  # this wind doesn't make water pile up
    wam.check_input(wam_input, box=(-10, 48, 35, 52))
    assert "doesn't cover the whole box" in caplog.text


def test_blob_moves_with_the_wind(wam_input):
    """It ends where the air went, and no water is lost."""
    still = wam_input.isel(time=slice(0, 2))  # only to get the output of a run
    empty = wam.track(still, evaporation=xr.zeros_like(still.evap.isel(time=0)))
    distance = np.hypot(GRID.latitude - 50, (GRID.longitude - 28) * 0.64)
    blob = np.exp(-((distance / 1.0) ** 2))  # of about 100 km
    empty["in_atmosphere"] = empty.in_atmosphere * 0 + blob

    tags = xr.zeros_like(wam_input.evap.isel(time=0))
    output = wam.track(wam_input, evaporation=tags, previous=empty, timestep=300)
    area = get_cell_sizes(output)[0]

    def centre(tagged):
        """Return the mean position of tagged water, from the centre of the earth."""
        kg = (tagged.sum("layer") * area).values[..., None]
        mean = (to_xyz(GRID.latitude, GRID.longitude) * kg).sum(axis=(0, 1))
        return mean / np.linalg.norm(mean)

    start, end = centre(empty.in_atmosphere), centre(output.in_atmosphere)
    axis = to_xyz(50, 100)  # as in `atmosphere`
    angle = 12 * 86400 / EARTH_RADIUS
    along = axis * (axis @ start) * (1 - np.cos(angle))
    expected = (start * np.cos(angle) + np.cross(axis, start) * np.sin(angle)) + along

    moved = np.linalg.norm(expected - start) * EARTH_RADIUS
    assert moved > 700e3
    assert np.linalg.norm(end - expected) * EARTH_RADIUS < 0.02 * moved

    before = float((empty.in_atmosphere * area).sum())
    after = float((output.in_atmosphere * area).sum())
    left = float((output.left_domain * area).sum())  # the last bit of the blob
    np.testing.assert_allclose(after + left, before, rtol=1e-6)
    assert left < 0.005 * before
    assert output.flux_factor.min() == 1  # the timestep is short enough


def test_back_and_in_a_file(wam_input, tmp_path):
    """Regions, figures and files work as for other grids."""
    rain = wam_input.assign(precip=wam_input.precip + 1e-4)
    region = wam.load_region([26, 48, 30, 51], rain)
    output = wam.track(rain, rain=region)
    area = get_cell_sizes(output)[0]
    tagged = (output.tagged * area).sum() / (region * area).sum()
    np.testing.assert_allclose(tagged, 1e-4 * 86400, rtol=1e-3)  # mm
    budget = get_budget(output)
    somewhere = budget["found"] + budget["left_domain"] + budget["in_atmosphere"]
    np.testing.assert_allclose(somewhere, 100, atol=0.1)  # percent

    wam.write_output(output, tmp_path)
    [file] = tmp_path.glob("*.nc")
    result = wam.read_output(file)
    for name in ["found", "in_atmosphere", "latitude"]:
        np.testing.assert_allclose(result[name], output[name], rtol=1e-6)

    region.rename("region").to_netcdf(tmp_path / "region.nc")
    np.testing.assert_array_equal(wam.load_region(tmp_path / "region.nc", rain), region)
    with pytest.raises(ValueError, match="another grid"):
        wam.load_region(tmp_path / "region.nc", rain.isel(x=slice(10, 60)))

    plt.close(wam.plot_output(output, region)[0])
    plt.close(wam.plot_input(rain, START, "2021-07-11", region)[0])
    with pytest.raises(ValueError, match="report"):
        wam.create_report([output], tmp_path / "report.html")


def test_select_box():
    """We get the smallest block of rows and columns that has the box."""
    block = select_domain(GRID, [26, 48, 30, 51])
    inside = (block.latitude > 48) & (block.latitude < 51)
    inside &= (block.longitude > 26) & (block.longitude < 30)
    for edge in [{"x": 0}, {"x": -1}, {"y": 0}, {"y": -1}]:
        assert inside.isel(edge).any()
    everywhere = (GRID.latitude > 48) & (GRID.latitude < 51)
    everywhere &= (GRID.longitude > 26) & (GRID.longitude < 30)
    assert inside.sum() == everywhere.sum()
