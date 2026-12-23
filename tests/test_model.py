"""Does the model do what it should? Mostly small made-up cases where we know the answer."""

import numpy as np
import pytest
import xarray as xr

import wam2layers as wam
from wam2layers import numerics
from wam2layers.budget import _terms

pytestmark = pytest.mark.filterwarnings("ignore:There are only", "ignore:The water balance")


def weather(nlat=15, nlon=30, hours=49, u=0.0, v=0.0, upper=10.0, lower=10.0, evap=0.0,
            precip=0.0, dlon=1.0, west=0.0, calendar="standard"):  # fmt: skip
    """The same weather everywhere. u and v in m/s; numbers can be arrays as well."""
    lat = 40.0 - np.arange(nlat)
    time = xr.date_range("2001-02-01", periods=hours, freq="1h", calendar=calendar,
                         use_cftime=calendar != "standard")  # fmt: skip
    fields = dict(s_upper=upper, s_lower=lower, fx_upper=u * upper, fx_lower=u * lower,
                  fy_upper=v * upper, fy_lower=v * lower, evap=evap, precip=precip)  # fmt: skip
    dims = ("time", "latitude", "longitude")
    shape = (hours, nlat, nlon)
    return xr.Dataset(
        {name: (dims, np.broadcast_to(np.asarray(f, "f4"), shape)) for name, f in fields.items()},
        coords={"time": time, "latitude": lat, "longitude": west + dlon * np.arange(nlon)},
    )


BOX = [9.5, 29.5, 15.5, 35.5]  # whole cells


def test_water_goes_with_the_wind_at_the_right_speed():
    data = weather(u=10.0, precip=1e-5)
    result = wam.track(data, BOX, ("2001-02-02T23:00", "2001-02-03T00:00"), output="1h")
    water = (result.s_track_upper + result.s_track_lower) * result.area
    centre = (water * water.longitude).sum(["latitude", "longitude"]) / water.sum(
        ["latitude", "longitude"]
    )
    moved = float(centre[-2] - centre[-12])  # 10 hours, without the hour with rain
    metres_per_degree = 111089.56 * np.cos(np.deg2rad(32.5))
    assert moved == pytest.approx(10 * 3600 * 10 / metres_per_degree, rel=0.02)


def test_without_wind_water_stays_in_its_column():
    """Also: no wind at all shouldn't give a division by zero."""
    data = weather(evap=2e-5, precip=2e-5)
    result = wam.track(data, BOX, ("2001-02-02", "2001-02-02"))
    table = wam.budget(result)["%"]
    assert np.isfinite(result.e_track).all()
    assert table["outside the domain"] == 0
    assert table["the region itself"] + table["still in the air"] == pytest.approx(100, abs=0.2)
    # Of the water, evaporation / water leaves each second. There is 2 days for it, and the
    # rain falls in the last one. With one well-mixed column:
    rate, day = 2e-5 / 20, 86400
    in_air = (1 - np.exp(-rate * day)) / (rate * day) * np.exp(-rate * day)
    assert table["still in the air"] / 100 == pytest.approx(in_air, abs=0.02)


@pytest.mark.parametrize("direction", ["backward", "forward"])
def test_all_water_is_accounted_for(direction):
    rng = np.random.default_rng(1)
    noise = rng.uniform(0.5, 1.5, (49, 15, 30))
    data = weather(u=15 * noise, v=5 * noise, upper=5 * noise, lower=20 / noise,
                   evap=5e-5 * noise, precip=1e-4 / noise)  # fmt: skip
    result = wam.track(data, BOX, ("2001-02-01T20:00", "2001-02-02T04:00"), direction)
    terms = _terms(result)
    tagged = terms.pop("tagged")
    terms.pop("region area")
    assert sum(terms.values()) == pytest.approx(tagged, rel=1e-5)


def test_forward_and_backward_agree():
    """Rain in B from evaporation in A is the same, whether you start in A or in B."""
    data = weather(u=12.0, evap=3e-5, precip=3e-5)
    event = ("2001-02-01", "2001-02-02")
    a, b = [3, 28, 8, 37], [14, 28, 19, 37]
    back = wam.track(data, b, event)
    forward = wam.track(data, a, event, direction="forward")
    in_a = float((back.e_track.sum("time") * forward.region * back.area).sum())
    in_b = float((forward.p_track.sum("time") * back.region * back.area).sum())
    assert in_a > 0
    assert in_a == pytest.approx(in_b, rel=0.05)


def test_world_has_no_first_longitude():
    """The same weather, with the date line elsewhere, should give the same result."""
    rng = np.random.default_rng(2)
    noise = np.repeat(np.repeat(rng.uniform(0.7, 1.3, (1, 15, 36)), 49, 0), 1, 2)
    data = weather(nlon=36, dlon=10, west=-180, u=30 * noise, upper=8 * noise, lower=20.0,
                   precip=1e-4, evap=3e-5)  # fmt: skip
    shifted = data.roll(longitude=9, roll_coords=True)
    shifted["longitude"] = np.arange(-270, 90, 10)
    event = ("2001-02-02", "2001-02-02")
    one = wam.track(data, [-190, 28, -160, 36], event, timestep=1800)
    other = wam.track(shifted, [170, 28, 200, 36], event, timestep=1800)
    np.testing.assert_allclose(
        one.e_track.values, np.roll(other.e_track.values, -9, axis=2), rtol=1e-4, atol=1e-6
    )
    # The edges are the south and north only
    assert (one.left_domain[:, 1:-1] == 0).all()


def test_vertical_flux_never_empties_a_layer():
    rng = np.random.default_rng(3)
    shape = (8, 9)
    state0, state1 = (
        {k: rng.uniform(0.1, 30, shape).astype("f4") for k in numerics.LAYERS} for _ in range(2)
    )
    fluxes = {f"f{x}_{k}": rng.normal(0, 1e8, shape) for x in "xy" for k in numerics.LAYERS}
    fluxes |= {"precip": np.zeros(shape), "evap": np.zeros(shape)}
    grid = numerics.Grid(area=np.full((8, 1), 1e10), periodic=False)
    for kvf in (0, 3):
        down = numerics.vertical_flux(fluxes, state0, state1, grid, 900, kvf)
        least = np.minimum(state0["upper"] + state1["upper"], state0["lower"] + state1["lower"]) / 2
        assert (np.abs(down) * 900 * (kvf + 1) <= least * (1 + 1e-6)).all()
        assert (np.abs(down) > 0).any()


def test_vertical_flux_closes_the_balance():
    """All rain and evaporation, without wind: the exchange follows from the two balances."""
    one = np.ones((5, 5))
    state = {"upper": 5 * one, "lower": 15 * one}
    fluxes = {f"f{x}_{k}": 0 * one for x in "xy" for k in numerics.LAYERS}
    fluxes |= {"precip": 0 * one, "evap": 4e-5 * one}
    grid = numerics.Grid(area=np.full((5, 1), 1e10), periodic=False)
    down = numerics.vertical_flux(fluxes, state, state, grid, 600, 3)
    # Evaporation enters the lower layer, and has to be shared 15 : 5. Upward is negative
    np.testing.assert_allclose(down, -4e-5 * 5 / 20)


def test_excess_moves_to_the_other_layer():
    one = np.ones((5, 5))
    start = {"upper": 10 * one, "lower": 10 * one}
    end = {"upper": 2 * one, "lower": 20 * one}  # the upper layer loses most of its water
    fluxes = {f"f{x}_{k}": 0 * one for x in "xy" for k in numerics.LAYERS}
    fluxes |= {"precip": 0 * one, "evap": 0 * one}
    tracked = {k: np.zeros((5, 5)) for k in numerics.LAYERS}
    tracked["upper"][2, 2] = 6
    grid = numerics.Grid(area=np.full((5, 1), 1e10), periodic=False)
    new, happened = numerics.step(tracked, fluxes, 0 * one, start, end, 0, grid, 600, 3, True)
    assert new["upper"][2, 2] == 2
    assert new["lower"][2, 2] == 4
    assert happened["lost"].sum() == 0


def test_added_water_is_counted():
    """More evaporation than there is water: the rest is invented, and the budget says so."""
    one = np.ones((5, 5))
    state = {"upper": 10 * one, "lower": 1 * one}
    fluxes = {f"f{x}_{k}": 0 * one for x in "xy" for k in numerics.LAYERS}
    fluxes |= {"precip": 0 * one, "evap": 3 * one / 600}
    tracked = {"upper": 0 * one, "lower": np.pad(np.ones((3, 3)), 1)}
    grid = numerics.Grid(area=np.full((5, 1), 1e10), periodic=False)
    new, happened = numerics.step(tracked, fluxes, 0 * one, state, state, 0, grid, 600, 3, True)
    assert new["lower"][2, 2] == 0
    assert happened["gained"][2, 2] == pytest.approx(2)
    assert happened["found"][2, 2] == pytest.approx(3)


def test_nothing_is_cut_off_in_the_example():
    data = wam.example()
    result = wam.track(data, [4, 49, 9, 52], ("2021-07-13", "2021-07-14"))
    table = wam.budget(result)["%"]
    assert abs(table["cut off"]) < 0.1 and abs(table["added (-)"]) < 0.1
    assert table["total"] == pytest.approx(100, abs=0.1)
    # The same case on the full grid of ERA5 gives 43% (28 + 12 + 2)
    found = table[["the region itself", "other land", "other sea"]].sum()
    assert found == pytest.approx(43, abs=2)


def test_long_time_step_is_noticed():
    with pytest.warns(UserWarning, match="time step of 3600 s is too long"):
        wam.track(weather(u=60.0, precip=1e-5), BOX, ("2001-02-02", "2001-02-02"), timestep=3600)


def test_other_calendars():
    data = weather(u=10.0, precip=1e-5, calendar="360_day", hours=24 * 30 + 1)
    result = wam.track(data, BOX, ("2001-02-29", "2001-02-30"), lead="2D")
    assert result.sizes["time"] == 4
    normal = wam.track(weather(u=10.0, precip=1e-5, hours=97), BOX, ("2001-02-03", "2001-02-04"))
    np.testing.assert_allclose(result.e_track.values, normal.e_track.values, atol=1e-7)


def test_constant_wind_and_humidity_on_pressure_levels():
    """All water is in one easy integral: q x surface pressure / g, apart from the top."""
    dims, shape = ("time", "level", "latitude", "longitude"), (3, 20, 5, 6)
    coords = {"time": xr.date_range("2001-01-01", periods=3, freq="1h"),
              "level": np.linspace(50, 1000, 20), "latitude": 50.0 - np.arange(5),
              "longitude": np.arange(6.0)}  # fmt: skip
    one = xr.DataArray(np.ones(shape), coords, dims)
    flat = one.isel(level=0, drop=True)
    data = wam.two_layers(q=0.004 * one, u=10 * one, v=-5 * one, surface_pressure=97123.0 * flat,
                          precip=0 * flat, evap=-1e-5 * flat, check=False)  # fmt: skip
    # Above the highest level (50 hPa) humidity goes down to zero, hence the 25
    np.testing.assert_allclose(
        data.s_upper + data.s_lower, 0.004 * (97123 - 2500) / 9.80665, rtol=1e-5
    )
    np.testing.assert_allclose(data.s_lower * 9.80665 / 0.004, 97123 * (1 - 0.72878581) - 7438.8,
                               rtol=1e-5)  # fmt: skip
    np.testing.assert_allclose(data.fx_lower, 10 * data.s_lower, rtol=1e-5)
    np.testing.assert_allclose(data.fy_upper, -5 * data.s_upper, rtol=1e-5)
    np.testing.assert_allclose(data.precip, 1e-5, rtol=1e-5)  # dew
    assert (data.evap == 0).all()


def test_era5_model_levels():
    """All 137 levels together are the whole atmosphere; the lower layer starts below 111."""
    dims, shape = ("time", "level", "latitude", "longitude"), (3, 137, 5, 6)
    coords = {
        "time": xr.date_range("2001-01-01", periods=3, freq="1h"),
        "level": np.arange(1, 138),
        "latitude": 50.0 - np.arange(5),
        "longitude": np.arange(6.0),
    }
    one = xr.DataArray(np.ones(shape), coords, dims)
    flat = one.isel(level=0, drop=True)
    data = wam.two_layers(
        q=0.004 * one,
        u=one.where(one.level == 112, 0),  # wind in one level only, just in the lower layer
        v=one.where(one.level == 111, 0),
        surface_pressure=1e5 * flat,
        precip=0 * flat,
        evap=0 * flat,
        era5_model_levels=True,
        check=False,
    )
    np.testing.assert_allclose(data.s_upper + data.s_lower, 0.004 * 1e5 / 9.80665, rtol=1e-5)
    assert (data.fx_lower > 0).all() and (data.fx_upper == 0).all()
    assert (data.fy_upper > 0).all() and (data.fy_lower == 0).all()
