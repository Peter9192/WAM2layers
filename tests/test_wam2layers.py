"""Tests of the model: against the results of version 3, and against what we know must be true.

The expected results in test_data/verify_output are those of version 3. If you change the model
on purpose, replace them.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import wam2layers

DATA = Path(__file__).parent / "test_data"
EXPECTED = DATA / "verify_output"
sys.path += [str(DATA.parents[1] / "forcing"), str(DATA.parents[1] / "examples")]


def assert_similar(result, expected, tolerance=1e-5):
    """Compare all variables. The tolerance is relative to the largest value of each."""
    for name in expected.data_vars:
        if name.endswith("_bnds"):
            continue
        a, b = np.squeeze(result[name].values), np.squeeze(expected[name].values)
        assert a.shape == b.shape, name
        assert np.abs(a - b).max() <= tolerance * np.abs(b).max(), name


def track(*args, **kwargs):
    return xr.concat(list(wam2layers.track(*args, timestep=600, **kwargs)), "time")


@pytest.fixture(params=["backward", "forward"])
def case(request):
    """Arguments for a backward (Rhine) and a forward experiment (Lake Volta)."""
    if request.param == "backward":
        day, region, period = "2022-08-31", "rhine", ("2022-08-31T12:00", "2022-08-31T23:00")
    else:
        day, region, period = "1979-07-01", "lake_volta", ("1979-07-01T00:00", "1979-07-01T12:00")
    return {
        "forcing": xr.open_dataset(EXPECTED / f"preprocessed_data/{day}_fluxes_storages.nc"),
        "region": xr.open_dataarray(DATA / f"region_{region}.nc"),
        "direction": request.param,
        "tagging_period": period,
    }


@pytest.fixture
def globe():
    """Random weather on a coarse global grid."""
    random = np.random.default_rng(1)
    shape = (5, 18, 36)
    sizes = {"s": (10, 20), "f": (-300, 300), "p": (0, 1e-4), "e": (0, 1e-4)}
    return xr.Dataset(
        {
            name: (("time", "latitude", "longitude"), random.uniform(*sizes[name[0]], shape))
            for name in wam2layers.FORCING
        },
        coords={
            "time": xr.date_range("2000-02-28T22", periods=5, freq="h", calendar="noleap"),
            "latitude": np.arange(85.0, -90, -10),
            "longitude": np.arange(-180.0, 180, 10),
        },
    )


# --- Against version 3 ----------------------------------------------------------------


def test_same_results_as_version_3(case):
    result = track(**case, output_frequency="6h")
    file = {
        "backward": "backtrack_2022-08-31T18-00.nc",
        "forward": "forwardtrack_1979-07-01T23-00.nc",
    }[case["direction"]]
    expected = xr.open_dataset(EXPECTED / file)
    assert_similar(result.sel(time=expected.time), expected)


def test_era5_model_levels(tmp_path, monkeypatch):
    import era5_model_levels

    monkeypatch.delitem(era5_model_levels.SURFACE_VARIABLES, "tcw")  # not in the test data
    era5_model_levels.make_forcing("2022-08-31", "2022-08-31", str(DATA / "era5"), str(tmp_path))
    file = "2022-08-31_fluxes_storages.nc"
    assert_similar(
        xr.open_dataset(tmp_path / file), xr.open_dataset(EXPECTED / "preprocessed_data" / file)
    )


def test_era5_pressure_levels(tmp_path):
    import era5_pressure_levels

    folder = str(DATA / "era5_pl")
    era5_pressure_levels.make_forcing("2020-01-01", "2020-01-01", folder, str(tmp_path))
    file = "2020-01-01_fluxes_storages.nc"
    assert_similar(
        xr.open_dataset(tmp_path / file), xr.open_dataset(EXPECTED / "preprocessed_data" / file)
    )


def test_cmip6(tmp_path):
    """The same humidity and wind everywhere, with some dew, in a calendar without leap days."""
    import cmip6

    def write(name, value, start, step, n, levels=()):
        coords = {
            "time": xr.date_range(start, periods=n, freq=step, calendar="noleap", use_cftime=True),
            "plev": list(levels),
            "lat": [-30.0, 0.0, 30.0],
            "lon": [0.0, 90.0, 180.0, 270.0],
        }
        if not levels:
            del coords["plev"]
        data = xr.DataArray(value, coords, list(coords), name=name)
        data.to_netcdf(tmp_path / f"{name}_test.nc")

    for name, surface_name, value in [
        ("hus", "huss", 0.01),
        ("ua", "uas", 10.0),
        ("va", "vas", 5.0),
    ]:
        levels = [1e5, 85e3, 5e4, 25e3] if name == "hus" else [85e3, 5e4, 25e3]
        write(name, value, "2000-02-28T06", "6h", 8, levels)
        write(surface_name, value, "2000-02-28T06", "6h", 8)
    write("ps", 98e3, "2000-02-28T06", "6h", 8)
    write("pr", 1e-5, "2000-02-28T01:30", "3h", 16)
    write("hfls", -2.45e6 * 2e-5, "2000-02-28T01:30", "3h", 16)

    cmip6.make_forcing("2000-02-28", "2000-03-01", str(tmp_path), str(tmp_path / "forcing"))
    forcing = xr.open_mfdataset(str(tmp_path / "forcing/*.nc"))
    assert forcing.time.dt.strftime("%m-%d %H").values.tolist()[2:5] == [
        "02-28 18",
        "03-01 00",
        "03-01 06",
    ]
    assert forcing.longitude.values.tolist() == [-180, -90, 0, 90]
    assert forcing.latitude.values.tolist() == [30, 0, -30]
    # From the top to the first level, the humidity increases linearly from zero
    water = 0.01 * (98e3 - 25e3 / 2) / 9.80665
    np.testing.assert_allclose(forcing.s_upper + forcing.s_lower, water, rtol=1e-5)
    np.testing.assert_allclose(forcing.fx_lower / forcing.s_lower, 10, rtol=1e-5)
    np.testing.assert_allclose(forcing.precip, 3e-5, rtol=1e-5)
    assert (forcing.evap == 0).all()


def test_scripts_for_pressure_levels_share_the_same_code():
    """The scripts are independent, but a correction in one is needed in all of them."""
    import inspect

    import arco_era5
    import cmip6
    import era5_pressure_levels

    for script in (arco_era5, cmip6):
        assert inspect.getsource(script.two_layers) == inspect.getsource(
            era5_pressure_levels.two_layers
        )


# --- Against what we know -------------------------------------------------------------


def test_restart_continues_where_it_stopped(case):
    at_once = track(**case, output_frequency="6h")
    forcing = case["forcing"]
    noon = forcing.time[12].values
    parts = [forcing.sel(time=slice(None, noon)), forcing.sel(time=slice(noon, None))]
    if case["direction"] == "backward":
        parts.reverse()

    first = track(**case | {"forcing": parts[0]}, output_frequency="6h")
    second = track(
        **case | {"forcing": parts[1]}, output_frequency="6h", restart=first.isel(time=-1)
    )
    assert second.sizes["time"] == 2
    assert_similar(second, at_once.sel(time=second.time), 1e-6)


def test_no_water_disappears(case):
    result = track(**case, output_frequency="6h")
    area = wam2layers.describe_grid(case["forcing"])[2]

    def amount(*names):
        return sum((result[name] * area).sum(["latitude", "longitude"]) for name in names)

    if case["direction"] == "backward":
        tagged, tracked = amount("tagged_precip"), amount("e_track")
    else:
        tagged, tracked = amount("tagged_evap"), amount("p_track_upper", "p_track_lower")
    in_air = amount("s_track_upper_restart", "s_track_lower_restart")[-1]
    balance = tagged + amount("gains") - tracked - amount("losses")
    np.testing.assert_allclose(balance.sum(), in_air, rtol=1e-4)
    assert in_air > 0


@pytest.mark.parametrize("direction", ["backward", "forward"])
def test_globe_has_no_edge(globe, direction):
    """If we turn the world by half a circle, the results should turn too."""
    region = xr.zeros_like(globe.precip[0], float).drop_vars("time")
    region[4:14, 33:] = 1  # touches the last longitude
    result = track(globe, region, direction)
    turned = track(globe.roll(longitude=18), region.roll(longitude=18), direction).roll(
        longitude=-18
    )
    assert_similar(result, turned, 1e-6)
    assert result.s_track_lower_restart[-1, 8, 0] > 0  # it did cross the date line


@pytest.mark.parametrize("direction", ["backward", "forward"])
def test_no_wind(globe, direction):
    """Without wind, all tracked water stays above the region."""
    region = xr.zeros_like(globe.precip[0], float).drop_vars("time")
    region[4:8, 4:8] = 1
    for name in ("fx_upper", "fx_lower", "fy_upper", "fy_lower"):
        globe[name][:] = 0
    result = track(globe, region, direction)
    in_air = result.s_track_upper_restart + result.s_track_lower_restart
    assert (in_air.where(region == 1, drop=True) > 0).all()
    assert (in_air.where(region == 0) > 0).sum() == 0


def test_wind_moves_water_at_the_right_speed():
    """Tracked water in a uniform wind moves with the speed of the wind, forward and backward."""
    longitude = np.arange(-60, 60.5, 0.5)
    time = xr.date_range("2000-01-01", periods=49, freq="h")
    shape = (49, 9, 241)
    fields = dict.fromkeys(wam2layers.FORCING, 0.0)
    fields |= {"s_upper": 10.0, "s_lower": 10.0, "fx_upper": 100.0, "fx_lower": 100.0}  # 10 m/s
    fields |= {"precip": 1e-5, "evap": 1e-5}
    forcing = xr.Dataset(
        {k: (("time", "latitude", "longitude"), np.full(shape, v)) for k, v in fields.items()},
        coords={"time": time, "latitude": np.arange(2, -2.5, -0.5), "longitude": longitude},
    )
    region = (abs(forcing.longitude) < 2) * xr.ones_like(forcing.latitude)
    for direction, sign, start in [("forward", 1, time[0]), ("backward", -1, time[-1])]:
        # Tag during the first time step only
        result = track(forcing, region, direction, tagging_period=(start, start)).isel(time=-1)
        in_air = (result.s_track_upper_restart + result.s_track_lower_restart)[4]
        centre = (in_air * forcing.longitude).sum() / in_air.sum()
        distance = 10 * 48 * 3600 / 111e3  # degrees
        assert centre == pytest.approx(sign * distance, rel=0.01)


def test_region_that_moves(case):
    """A region with a time dimension: here it is only there during the first six hours."""
    region, start = case["region"], case["forcing"].time[0].values
    times = [start, start + np.timedelta64(6, "h")]
    moving = xr.concat([region, 0 * region], "time").assign_coords(time=times)
    result = track(
        **case | {"region": moving, "tagging_period": (None, None)}, output_frequency="3h"
    )
    tagged = result["tagged_precip" if case["direction"] == "backward" else "tagged_evap"]
    tagged = tagged.sortby("time").sum(["latitude", "longitude"])
    assert tagged[0] > 0
    assert (tagged.sel(time=slice(start + np.timedelta64(9, "h"), None)) == 0).all()


def test_regions():
    import regions

    grid = xr.open_dataset(EXPECTED / "preprocessed_data/2022-08-31_fluxes_storages.nc")
    assert regions.box(grid, 4, 47, 8, 51).sum() == 17 * 17
    centre = xr.DataArray([4.0, 6.0], dims="time", coords={"time": grid.time[:2]})
    moving = regions.box(grid, centre - 1, 47, centre + 1, 51)
    assert moving.sum(["latitude", "longitude"]).values.tolist() == [9 * 17, 9 * 17]
    basin = regions.shapefile(grid, DATA / "shape/Rhine.shp")
    assert basin.sel(latitude=50, longitude=8) == 1  # near Mainz
    assert basin.sel(latitude=49, longitude=2) == 0  # near Paris
    assert ((basin > 0) & (basin < 1)).any()


@pytest.mark.parametrize(
    "change, message",
    [
        ({"direction": "sideways"}, "direction"),
        ({"tagging_period": ("2100-01-01", "2100-01-02")}, "tagging period"),
        ({"region": xr.DataArray([[1.0]], {"latitude": [0.0], "longitude": [100.0]})}, "region"),
    ],
)
def test_mistakes_give_a_clear_error(case, change, message):
    with pytest.raises(ValueError, match=message):
        track(**case | change)


def test_missing_values_give_a_clear_error(case):
    forcing = case["forcing"].load()
    forcing.s_lower[3, 2, 2] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        track(**case | {"forcing": forcing})
