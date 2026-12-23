"""What users and wings rely on: hooks, errors that say what is wrong, files."""

import functools
import runpy
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

import wam2layers as wam

STORED = "tests/test_data/verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc"
pytestmark = pytest.mark.filterwarnings("ignore:.*(unexplained|without a reason)")


@pytest.fixture(scope="module")
def day():
    return wam.open_forcing(STORED).isel(time=slice(0, 7))


@pytest.fixture(scope="module")
def rain(day):
    return wam.region([6, 49, 8, 51], day) * wam.during(day, "2022-08-31T03")


@pytest.mark.parametrize("name", ["purist", "toolmaker"])
def test_script(name, monkeypatch):
    """The other scripts need a wing; maintainer.py takes a minute, and is the exam."""
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.setattr("matplotlib.figure.Figure.savefig", lambda *a, **k: None)
    runpy.run_path(f"scripts/council/{name}.py")


def test_engine(day, rain):
    """An engine replaces the two functions that touch the tags."""
    calls = []

    def backward(*args):
        calls.append(1)
        return wam.moves.backward(*args)

    engine = SimpleNamespace(backward=backward, __name__="mine")
    output = wam.track(day, rain=rain, engine=engine)
    assert len(calls) == output.steps
    assert output.engine == "mine"
    xr.testing.assert_equal(output, wam.track(day, rain=rain))


def test_changes_explain_a_step(day):
    """For a film: before + named changes = after, backward; hiding one shows."""
    flow = wam.Flow(day)
    chance = np.random.default_rng(1).uniform(0, 1, (2, 41, 41, 1))
    tag = np.ones((41, 41, 1))
    for m in reversed(flow.moves(3)):
        books = {n: np.zeros((41, 41, 1)) for n in ("found", "edge", "appeared")}
        books |= {n: np.zeros((41, 41, 1)) for n in ("vanished", "tagged")}
        earlier = wam.moves.backward(m, chance, tag, books)
        change = wam.changes(m.reverse, chance)
        change["evaporation"] = change.pop("rain")
        change["rain"] = m.rain[..., None] * tag
        change["unexplained"] = (
            m.vanished[..., None] * earlier - m.appeared[..., None] * chance
        )
        assert set(change) == set(wam.PROCESSES)
        gap = m.before[..., None] * earlier - m.after[..., None] * chance
        gap -= sum(change.values())
        assert abs(gap).max() < 1e-12 * m.after.max()
        for name, kg in change.items():
            assert abs(gap + kg).max() > 1e-9 * m.after.max(), name
        chance = earlier


def test_another_rule(day, rain):
    """Another rule for unexplained water is a change of the moves."""

    class Apart(wam.Flow):
        def moves(self, i):
            return [
                replace(m, edge_out=m.edge_out + m.vanished, vanished=0 * m.vanished)
                for m in super().moves(i)
            ]

    usual, apart = wam.track(day, rain=rain), Apart(day).track(rain=rain)
    kg = wam.budget(apart)
    np.testing.assert_allclose(
        kg.found + kg.edge + kg.in_air + kg.unexplained, kg.tagged
    )
    assert apart.appeared.sum() < usual.appeared.sum()


def test_tags(day, rain):
    """A dict of tags gives one answer per name; so does any other dimension."""
    many = wam.track(day, rain={"all": rain, "half": rain / 2})
    np.testing.assert_allclose(
        many.found.sel(tag="half") * 2, many.found.sel(tag="all")
    )
    rows = xr.DataArray(np.eye(41), dims=("row", "latitude"))
    by_row = wam.track(day, rain=rain * rows).found
    np.testing.assert_allclose(by_row.sum("row"), many.found.sel(tag="all"), atol=1e-12)
    assert by_row.dims == ("latitude", "longitude", "row")


def test_a_run_in_parts(day, rain):
    """The air of one run starts the next; also if the tags have no names."""
    half = xr.DataArray([1.0, 0.5], dims="tracer")  # no coordinate
    whole = wam.track(day, rain=rain * half)
    first, last = slice(0, 4), slice(3, None)
    late = wam.track(day.isel(time=last), rain=(rain * half).isel(time=last))
    early = wam.track(
        day.isel(time=first), rain=(rain * half).isel(time=first), air=late.in_air
    )
    np.testing.assert_allclose(early.found + late.found, whole.found, atol=1e-12)
    assert (early.found.sum(["latitude", "longitude"]) > 0).all()


def half(water, net, seconds):
    return abs(net) / 2


SECRET = 3


def secret(water, net, seconds):
    return SECRET * abs(net)


def test_mixing_is_written_down(day, rain):
    output = wam.track(day, rain=rain, mixing=half)
    assert "abs(net) / 2" in output.mixing
    assert wam.track(day, rain=rain, mixing=3).mixing == "3.0"
    k = 3
    for rule in (lambda w, n, s: k * abs(n), functools.partial(half), secret):
        with pytest.raises(ValueError, match="mixing hides"):
            wam.Flow(day, mixing=rule)


def test_output_can_be_stored(day, rain, tmp_path):
    output = wam.track(day, rain={"a": rain, "b": 1}, every="2h")
    output.to_netcdf(tmp_path / "origin.nc")
    stored = xr.open_dataset(tmp_path / "origin.nc")
    xr.testing.assert_allclose(stored.load(), output)
    assert stored.attrs["code"] == output.code
    for variable in stored.data_vars.values():
        assert {"units", "long_name", "description"} <= set(variable.attrs)


def test_errors_say_what_is_wrong(day, rain):
    with pytest.raises(ValueError, match="not both"):
        wam.track(day, rain=1, evaporation=1)
    with pytest.raises(ValueError, match="Nothing is tagged"):
        wam.track(day)
    with pytest.raises(ValueError, match="other times or places"):
        wam.track(day, rain=rain.isel(longitude=slice(5, None)))
    with pytest.raises(ValueError, match="from 0 to 1"):
        wam.track(day, rain=2)
    with pytest.raises(ValueError, match="No times between"):
        wam.during(day, "2021-01-01", "2021-02-01")
    with pytest.raises(ValueError, match="no cells"):
        wam.region([100, 0, 110, 10], day)
    with pytest.raises(ValueError, match="north to south"):
        wam.track(day.sortby("latitude"), rain=1)
    with pytest.raises(FileNotFoundError, match="nothing-"):
        wam.open_forcing("nothing-*.nc")
    with pytest.warns(UserWarning, match="Is a file missing"):
        wam.Flow(day.isel(time=[0, 1, 2, 5, 6]))


def test_warnings():
    """Unexplained water and wind that is held back are said out loud."""
    dry = wam.made_up(12, rain=1e-3)
    with pytest.warns(UserWarning, match="tagged water is unexplained"):
        wam.track(dry, rain=1)
    storm = wam.made_up(1, east=20_000)
    with pytest.warns(UserWarning, match="held back"):
        wam.track(storm, evaporation=1)


def test_misplaced(day, rain):
    assert wam.misplaced([1, 3], [2, 2]) == 0.25  # a quarter has to move
    output = wam.track(day, rain=rain)
    assert wam.misplaced(output, output.found * output.area * 5) < 1e-12


@pytest.mark.parametrize(
    ("unit", "factor"),
    [("kg kg-1", 1), ("kg/kg", 1), ("1", 1), ("g kg-1", 1e-3), ("g/kg", 1e-3)]
    + [("Pa", 1), ("hPa", 100), ("mbar", 100), ("millibars", 100)]
    + [("m/s", 1), ("m s**-1", 1), ("kg m^-2 s^-1", 1)]
    + [("mm/day", 1 / 86400), ("mm day-1", 1 / 86400)]
    + [("W/m2", 1 / 2.45e6), ("W m**-2", 1 / 2.45e6)]
    + [("kg m**-2", 1), ("mm", 1), ("m", 1000), ("m of water equivalent", 1000)],
)
def test_units(unit, factor):
    plain = unit.replace(" ", "").replace("^", "").replace("**", "")
    assert sys.modules["wam2layers.atmosphere"].UNITS[plain][0] == factor


def test_date_line():
    grid = wam.made_up(1, [1, 0], np.arange(-180, 180, 10.0))
    box = wam.region([170, -1, -170, 2], grid)
    assert list(box.longitude[box[0] == 1]) == [-180, -170, 170]


def raw(longitude, up=True):
    """A made-up file with levels numbered by height."""
    time = np.datetime64("2000-01-01", "ns") + np.arange(3) * np.timedelta64(1, "h")
    level = [1, 2, 3] if up else [3, 2, 1]
    grid = dict(time=time, level=level, latitude=[50.0, 49.0], longitude=longitude)
    shape = [len(x) for x in grid.values()]
    height = np.reshape(level, (1, 3, 1, 1))
    q = xr.DataArray(
        np.broadcast_to(0.01 / height, shape), grid, attrs={"units": "kg kg-1"}
    )
    wind = xr.DataArray(
        np.broadcast_to(longitude, shape) % 7, grid, attrs={"units": "m s-1"}
    )
    flat = q.isel(level=0, drop=True) * 0
    rain = (flat + 1e-5).assign_attrs(units="kg m-2 s-1")
    ps = (flat + 1e5).assign_attrs(units="Pa")
    return xr.Dataset(dict(q=q, u=wind, v=wind, rain=rain, e=rain, ps=ps))


HEIGHTS = wam.Recipe(
    "q", "u", "v", "rain", "e", "ps",
    edges=lambda level, ps: (ps * (1 - level / 3), ps * (1 - (level - 1) / 3)),
)  # fmt: skip


def test_levels_in_any_order():
    up, down = (
        wam.open_atmosphere(raw([0.0, 1.0], up), HEIGHTS) for up in (True, False)
    )
    xr.testing.assert_allclose(wam.to_layers(up, 3), wam.to_layers(down, 3))
    assert (up.p_bottom.diff("level") > 0).all()  # from the top down


@pytest.mark.parametrize(
    ("longitude", "ours"),
    [
        (
            [170.0, 175, 180, 185, 190],
            [170, 175, 180, 185, 190],
        ),  # one area, not two halves
        ([170.0, 175, 180, -175, -170], [170, 175, 180, 185, 190]),
        ([355.0, 0, 5], [-5, 0, 5]),
        ([20.0], [20]),
        (np.arange(0, 360, 1.0), np.arange(-180, 180)),  # a globe stays what it was
        (np.arange(0, 360, 0.7031), None),
    ],
)
def test_longitudes(longitude, ours):
    longitude = np.asarray(longitude)
    air = wam.open_atmosphere(raw(longitude, up=False), HEIGHTS)
    if ours is None:
        assert -180 <= air.longitude.min() and air.longitude.max() < 180
    else:
        np.testing.assert_allclose(air.longitude, ours)
    wind = dict(zip((longitude + 180) % 360 - 180, longitude % 7))
    here = (air.longitude.values + 180) % 360 - 180
    np.testing.assert_allclose(air.u[0, 0, 0], [wind[x] for x in here])


def test_cmip6_files(tmp_path):
    """Names of CMIP6, a calendar without leap days, and a variable in two files."""
    grid = {"lat": [10.0, 11.0], "lon": [0.0, 1.0]}
    level = {"plev": [85000.0, 50000.0, 25000.0]}
    day = dict(calendar="noleap", use_cftime=True)
    six = {"time": xr.date_range("2000-02-28", periods=9, freq="6h", **day)}
    three = {"time": xr.date_range("2000-02-28T01:30", periods=16, freq="3h", **day)}

    def write(name, value, units, *coords):
        coords = functools.reduce(dict.__or__, coords) | grid
        field = xr.DataArray(value, coords, coords, name, {"units": units})
        if "plev" in coords:
            field["plev"].attrs["units"] = "Pa"
        for part in (slice(0, 5), slice(5, None)):
            field.isel(time=part).to_netcdf(tmp_path / f"{name}_{part.start}.nc")

    write("hus", 0.01, "1", six, level)
    write("huss", 0.01, "1", six)
    for name, speed in (("ua", 10.0), ("va", -5.0)):
        write(name, speed, "m s-1", six, level)
        write(name + "s", speed, "m s-1", six)
    write("ps", 1e5, "Pa", six)
    write("pr", 1e-4, "kg m-2 s-1", three)
    write("hfls", 49.0, "W m-2", three)
    air = wam.open_atmosphere(tmp_path / "*.nc", wam.recipes.cmip6)
    forcing = wam.to_layers(air)
    assert forcing.sizes["time"] == 9
    water = 0.01 * (1e5 - 12500) / 9.80665  # up to half the pressure of the top level
    np.testing.assert_allclose(forcing.water.sum("layer"), water)
    np.testing.assert_allclose(forcing.north, -5 * forcing.water)
    np.testing.assert_allclose(forcing.evaporation[1:], 2e-5)
    late = wam.during(forcing, "2000-03-01")  # the day after 28 February
    assert late.sum() == 4
    assert wam.track(forcing, rain=late).tagged.min() > 0
