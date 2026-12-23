"""Moving regions, the date line, and the parts of the sources that need no internet.

The sources themselves are only read in `test_online`, if you ask for it: WAM_ONLINE=1 pytest.
"""

import os

import numpy as np
import pytest
import xarray as xr

import wam2layers as wam
from wam2layers.wings import questions
from wam2layers.wings.sources import cut, regrid, side_by_side, ukesm


def weather(longitude, hours=48, **options):
    latitude = np.arange(20.0, -21, -2)
    options = dict(water=[15, 10], east=[5, 12], rain=1e-5, evaporation=1e-5) | options
    return wam.made_up(hours, latitude, longitude, every=6, **options)


@pytest.mark.parametrize(
    "latitude", [0, 60]
)  # there, a degree of longitude is half as long
def test_a_circle_has_the_right_size(latitude):
    forcing = wam.made_up(
        48, np.arange(80.0, -21, -2), np.arange(-40.0, 41, 2), every=6
    )
    path = questions.path(["2000-01-01", "2000-01-03"], [latitude, latitude], [0, 0])
    tag = questions.around(path, forcing, km=1000)
    area = xr.DataArray(wam.Flow(forcing).area[:, 0], dims="latitude")
    circle = 2 * np.pi * questions.RADIUS**2 * (1 - np.cos(1000 / questions.RADIUS))
    assert float((tag[3] * area).sum() / 1e6) == pytest.approx(circle, rel=0.01)


def test_the_circle_is_where_the_storm_was_during_the_interval():
    forcing = weather(np.arange(-40.0, 41, 2))
    path = questions.path(["2000-01-01T06", "2000-01-02T06"], [0, 0], [-20, 20])
    tag = questions.around(path, forcing, km=500)
    centre = (tag * tag.longitude).sum(("latitude", "longitude")) / tag.sum(
        ("latitude", "longitude")
    )
    # The value of 12 h is the rain from 6 to 12 h: the storm went from -20 to -10 degrees
    assert float(centre[2]) == pytest.approx(-15, abs=0.2)
    assert not tag[:2].any() and not tag[6:].any()  # before and after the path


def shifted(turn, crossing=170.0):
    """The same weather and storm, on another part of the earth."""
    longitude = np.arange(-40.0, 41, 2) + turn
    forcing = weather(longitude)
    path = questions.path(["2000-01-01T12", "2000-01-02T12"], [0, 8], [turn, turn + 16])
    return forcing, path


def test_the_date_line_changes_nothing():
    here, path = shifted(0)
    there, crossing = shifted(170)
    crossing["longitude"] = (
        crossing.longitude + 180
    ) % 360 - 180  # as a database gives it
    split = there.assign_coords(longitude=(there.longitude + 180) % 360 - 180).sortby(
        "longitude"
    )
    with pytest.raises(
        ValueError, match="evenly spaced"
    ):  # what the core says without help
        wam.Flow(split)
    joined = side_by_side(split)
    np.testing.assert_allclose(joined.longitude, there.longitude)
    a = wam.track(here, rain=questions.around(path, here, 700))
    b = wam.track(joined, rain=questions.around(crossing, joined, 700))
    assert float(a.found.sum()) > 0
    np.testing.assert_allclose(a.found, b.found, atol=1e-9 * float(a.found.max()))


def test_a_globe_has_no_seam():
    latitude, longitude = np.arange(90.0, -91, -10), np.arange(-180.0, 180, 10)
    wind = 15 * np.cos(np.deg2rad(latitude))[:, None] * np.ones(36)
    wave = 5 * np.sin(np.deg2rad(3 * longitude)) * np.cos(np.deg2rad(latitude))[:, None]
    globe = wam.made_up(48, latitude, longitude, 20.0, wind, wave, 1e-5, 1e-5, every=6)
    assert side_by_side(globe) is globe and wam.Flow(globe).wraps
    path = questions.path(["2000-01-02", "2000-01-03"], [40, 50], [175, -175])
    tag = questions.around(path, globe, 1500)
    origin = wam.track(globe, rain=tag)
    turned = globe.roll(
        longitude=12, roll_coords=False
    )  # the weather moves 120 degrees to the east
    path = path.assign(longitude=path.longitude + 120)
    other = wam.track(turned, rain=questions.around(path, turned, 1500))
    np.testing.assert_allclose(
        origin.found.roll(longitude=12, roll_coords=False), other.found, atol=1e-9
    )
    kg = wam.budget(origin)
    assert (
        abs(float(kg.edge)) < 1e-9 * float(kg.tagged) and float(kg.found) > 0
    )  # a globe has no edge


def test_storm_follows_its_own_low():
    """A deeper low that is too far away is another storm."""
    times = np.datetime64("2000-01-01", "ns") + np.arange(5) * np.timedelta64(6, "h")
    latitude, longitude = np.arange(40.0, -1, -2), np.arange(150.0, 211, 2)
    field = np.full((5, len(latitude), len(longitude)), 1010e2)
    for i in range(5):
        field[i, 15 - i, 12 + 2 * i] = 980e2  # 10 to 18 N, from 174 to 190 E
        field[i, 0, 2] = 950e2  # 40 N
    pressure = xr.DataArray(
        field,
        dict(time=times, latitude=latitude, longitude=longitude),
        ("time", "latitude", "longitude"),
    )
    path = questions.storm(pressure, start=(10, 174))
    np.testing.assert_allclose(path.latitude, 10 + 2 * np.arange(5))
    np.testing.assert_allclose(path.longitude, 174 + 4 * np.arange(5))


def test_same_question_to_two_grids():
    fine, coarse = weather(np.arange(-40.0, 41, 2)), weather(np.arange(-40.0, 41, 4))
    path = questions.path(["2000-01-01", "2000-01-03"], [0, 5], [0, 10])
    answers = questions.ask(
        {"fine": fine, "coarse": coarse}, lambda f: questions.around(path, f, 1000)
    )
    table = questions.compare(answers)
    assert table.misplaced["fine"] == 0 and 0 < table.misplaced["coarse"] < 0.15
    assert table["tagged (km3)"]["coarse"] == pytest.approx(
        table["tagged (km3)"]["fine"], rel=0.02
    )
    wrong = questions.ask(
        {"fine": fine, "coarse": coarse.assign(east=-coarse.east)},
        lambda f: questions.around(path, f, 1000),
    )
    assert questions.compare(wrong).misplaced["coarse"] > 2 * table.misplaced["coarse"]


def test_coarse_maps_count_kilograms():
    """1 mm at 60 degrees is half as much water as 1 mm at the equator."""
    globe = wam.made_up(
        12, np.arange(89.0, -90, -2), np.arange(-179.0, 180, 2), every=6
    )
    ones = xr.ones_like(globe.rain[0])
    maps = questions.coarse(xr.Dataset({"found": ones}), 10.0)
    row = maps.isel(longitude=0)
    assert float(row.sel(latitude=65) / row.sel(latitude=5)) == pytest.approx(
        np.cos(np.deg2rad(65)) / np.cos(np.deg2rad(5))
    )


def test_regrid_keeps_the_total():
    rng = np.random.default_rng(1)
    latitude, longitude = np.arange(88.75, -90, -2.5), np.arange(0.0, 360, 5)
    field = xr.DataArray(
        rng.random((72, 72)),
        dict(latitude=latitude, longitude=longitude),
        ("latitude", "longitude"),
    )
    other = regrid(field, np.arange(85.0, -90, -10), np.arange(-175.0, 180, 10))

    def total(x, step):
        sides = np.sin(np.deg2rad(x.latitude + step / 2)) - np.sin(
            np.deg2rad(x.latitude - step / 2)
        )
        return float((x.mean("longitude") * sides).sum())

    assert total(other, 10) == pytest.approx(total(field, 2.5), rel=1e-12)
    half = field.isel(longitude=slice(0, 36))  # from 0 to 175 degrees
    assert np.isfinite(regrid(half, [0.0, -10], [100.0, 110])).all()
    assert np.isnan(
        regrid(half, [0.0, -10], [300.0, 310])
    ).all()  # no data there: missing


def test_cut_across_the_date_line():
    globe = xr.Dataset(
        coords=dict(latitude=[10.0, 0, -10], longitude=np.arange(0.0, 360, 10))
    )
    assert list(cut(globe, [170, -5, -170, 20]).longitude) == [170, 180, 190]
    assert list(cut(globe, [170, -5, -170, 20]).latitude) == [10, 0]


def climate_model():
    """Files with the names and grids of UKESM, but made-up weather, on land 200 m high.

    The winds change in a straight line with longitude, latitude and height.
    """
    time = xr.date_range(
        "2021-07-12", periods=5, freq="6h", calendar="360_day", use_cftime=True
    )
    days = xr.date_range(
        "2021-07-11T12", periods=3, freq="1D", calendar="360_day", use_cftime=True
    )
    lat, lon = np.arange(41.25, 50, 1.25), np.arange(0.9375, 20, 1.875)
    border = np.array([0, 100, 400, 1000, 2500, 6000, 12000, 30000.0])
    lev, between = (
        (border[1:] + border[:-1]) / 2,
        np.block([10, border[1:-1]]),
    )  # winds: halfway

    def field(name, value, units, lat=lat, lon=lon, lev=lev, time=time):
        dims = dict(time=time, lev=lev, lat=lat, lon=lon)
        if lev is None:
            del dims["lev"]
        value = np.broadcast_to(
            np.asarray(value, float), [len(x) for x in dims.values()]
        )
        return xr.Dataset({name: (list(dims), value, dict(units=units))}, dims)

    q = field("hus", (0.01 * np.exp(-lev / 2000))[:, None, None], "1")
    q["lev_bnds"] = (("lev", "bnds"), np.stack([border[:-1], border[1:]], 1))
    q["b_bnds"] = (
        ("lev", "bnds"),
        np.stack([1 - border[:-1] / 30000, 1 - border[1:] / 30000], 1),
    )
    q["orog"] = (("lat", "lon"), np.full((len(lat), len(lon)), 200.0))
    side, north, up = lon - 0.9375, np.arange(40.625, 50, 1.25), between[:, None, None]
    files = dict(
        hus=q, ta=field("ta", 270, "K"), ps=field("ps", 1e5, "Pa", lev=None),
        ua=field("ua", 10 + side / 4 + up / 1000, "m s-1", lon=side, lev=between),
        va=field("va", north[:, None] / 10 + up / 1000, "m s-1", lat=north, lev=between),
        pr=field("pr", np.array([1, 2, 3])[:, None, None] * 1e-5, "kg m-2 s-1", lev=None, time=days),
        hfls=field("hfls", 49, "W m-2", lev=None, time=days),
    )  # fmt: skip
    half = days[1] - days[0]
    for name in ("pr", "hfls"):
        ends = np.array([[t - half / 2, t + half / 2] for t in days])
        files[name]["time_bnds"] = (("time", "bnds"), ends)
        files[name].time.attrs["bounds"] = "time_bnds"
    return files


def test_ukesm_grids_heights_and_days():
    air = ukesm.combine(climate_model())
    # By hand: the pressure 100 and 400 m up, in air of 270 K. Over land of 200 m the levels are a bit
    # thinner. Vapour makes air lighter, as if it were a little warmer
    pressure = 1e5
    for level, thick, height in ((-1, 100, 50), (-2, 300, 250)):
        warm = 270 * (1 + 0.608 * 0.01 * np.exp(-height / 2000))
        pressure *= np.exp(-9.80665 * thick * (1 - 200 / 30000) / (287.05 * warm))
        np.testing.assert_allclose(air.p_top.isel(level=level), pressure, rtol=1e-6)
    np.testing.assert_allclose(
        air.p_top.isel(level=slice(1, None)), air.p_bottom.isel(level=slice(None, -1))
    )
    height = xr.DataArray([21000, 9000, 4250, 1750, 700, 250, 50.0], dims="level")
    east, north = (
        (10 + air.longitude / 4 + height / 1000),
        (air.latitude / 10 + height / 1000),
    )
    np.testing.assert_allclose(
        air.u, east.transpose("level", ...).broadcast_like(air.u).transpose(*air.u.dims)
    )
    np.testing.assert_allclose(
        air.v, north.broadcast_like(air.v).transpose(*air.v.dims)
    )
    np.testing.assert_allclose(
        air.rain[1:, 0, 0], [2e-5] * 4
    )  # all on the 12th: the second day
    np.testing.assert_allclose(
        air.rain[0, 0, 0], 1e-5
    )  # the interval before midnight: the first
    np.testing.assert_allclose(air.evaporation, 2e-5)
    assert air.u.dims == ("time", "level", "latitude", "longitude")
    wam.track(wam.to_layers(air), rain=1.0)


@pytest.mark.skipif(
    not os.environ.get("WAM_ONLINE"),
    reason="reads from public servers; set WAM_ONLINE=1",
)
def test_online():
    """ERA5 from the cloud against files of the Climate Data Store, and NCEP against ERA5."""
    from wam2layers.wings.sources import arco, layers, ncep

    files = wam.to_layers(
        wam.open_atmosphere("tests/test_data/era5_pl/*.nc", wam.recipes.era5)
    )
    cloud = layers(arco, "2020-01-01", "2020-01-01T18", [0, 45, 10, 55])
    for name, most in dict(water=0.05, east=0.2, north=0.1).items():
        same = regrid(files[name].sel(time=cloud.time), cloud.latitude, cloud.longitude)
        known = np.isfinite(same.values)
        assert known.any()
        off = (
            abs(same.values - cloud[name].values)[known].mean()
            / abs(same.values[known]).mean()
        )
        assert off < most, name
    rain = files.rain[1:19].coarsen(time=6).mean()
    same = regrid(rain, cloud.latitude, cloud.longitude).values
    known = np.isfinite(same)
    assert np.corrcoef(same[known], cloud.rain.values[1:][known])[0, 1] > 0.99

    box = [160, 30, 220, 75]
    era5, other = (layers(s, "2022-09-14", "2022-09-16", box) for s in (arco, ncep))
    wet = regrid(era5.rain, other.latitude, other.longitude).values
    fit = {}  # the label of a flux: 6 hours too early, right, 6 hours too late
    for lag in (-1, 0, 1):
        x, y = wet[1:-1], np.roll(other.rain.values, lag, 0)[1:-1]
        known = np.isfinite(x)
        fit[lag] = np.corrcoef(x[known], y[known])[0, 1]
    assert max(fit, key=fit.get) == 0
