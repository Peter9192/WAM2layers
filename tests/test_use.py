"""What people do with the package: settings, figures, many runs, and mistakes."""

import io
import json
from urllib.parse import unquote

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
import shapely
import xarray as xr

import wam2layers as wam
from wam2layers.grid import cell_area, region_fraction
from wam2layers.track import Clock

matplotlib.use("agg")
RHINE = "tests/test_data/shape/Rhine.shp"
EVENT = dict(region=[4, 49, 9, 52], event=("2021-07-13", "2021-07-14"))


@pytest.fixture(scope="module")
def data():
    return wam.example()


@pytest.fixture(scope="module")
def result(data):
    return wam.track(data, **EVENT)


# ------------------------------------------------------------------- results and settings


@pytest.mark.parametrize("suffix", ["png", "pdf", "nc"])
def test_a_figure_can_be_made_again_from_its_settings(data, result, tmp_path, suffix):
    file = tmp_path / f"figure.{suffix}"
    if suffix == "nc":
        result.to_netcdf(file)
    else:
        wam.savefig(wam.plot_map(result), file, result)
    again = wam.track(data, **wam.settings(file)["track"])
    np.testing.assert_array_equal(again.e_track, result.e_track)
    assert wam.settings(again)["data"] == wam.settings(file)["data"]


def test_other_data_has_another_fingerprint(data, result):
    other = data.copy(deep=True)
    other.precip[-1, 5, 5] += 1e-6
    changed = wam.track(other, **EVENT)
    first, second = (wam.settings(r)["data"]["fingerprint"] for r in (result, changed))
    assert first != second


def test_budget_in_millimetres(data, result):
    """Compare with the rain in the input, added up in a simpler way."""
    rain = data.precip.sel(time=slice("2021-07-13", "2021-07-15T00:00"))
    mm = rain.integrate("time", datetime_unit="s")
    weights = result.region * result.area
    expected = float((mm * weights).sum() / weights.sum())
    table = wam.budget(result)
    assert table["mm"]["total"] == pytest.approx(expected, rel=0.01)
    box = 6.371e6**2 * np.deg2rad(5) * (np.sin(np.deg2rad(52)) - np.sin(np.deg2rad(49)))
    assert table["km3"]["total"] * 1e12 / table["mm"]["total"] == pytest.approx(box, rel=0.01)


def test_water_that_is_added_is_counted(result):
    """If the calculation invents water, the table has to show it."""
    changed = result.copy()
    changed["gained"] = result.gained + 0.1
    assert wam.budget(changed)["%"]["added (-)"] < -1
    assert "Careful" in wam.sentence(changed)


def test_texts(result):
    text = wam.sentence(result)
    assert "from 13 to 14 July 2021" in text and "60.0 mm" in text
    text = wam.methods(result)
    for part in ("ERA5", "time step of 900 s", "10.5194/gmd-18-4335-2025", "Copernicus"):
        assert part in text


def test_map_shows_the_numbers_and_the_region(result):
    fig = wam.plot_map(result)
    ax = fig.axes[0]
    np.testing.assert_allclose(ax.collections[0].get_array().ravel(),
                               result.e_track.sum("time").values.ravel())  # fmt: skip
    outline = np.concatenate(ax.collections[-1].get_segments())
    assert outline[:, 0].min() == pytest.approx(4)
    assert outline[:, 1].max() == pytest.approx(52)
    plt.close(fig)


def test_difference_of_runs(data, result):
    coarse = data.coarsen(latitude=2, longitude=2).mean()
    runs = {"one": result, "same": result, "two degrees": wam.track(coarse, **EVENT)}
    fig = wam.plot_difference(runs)
    assert np.abs(fig.axes[1].collections[0].get_array()).max() == 0
    assert "nearest cells" in fig.axes[2].get_title(loc="left")
    plt.close(fig)


# -------------------------------------------------------------------------------- regions


def test_regions_in_all_forms_are_the_same(data, tmp_path):
    box = region_fraction(data, [4, 49, 9, 52])
    geojson = tmp_path / "box.geojson"
    geojson.write_text(shapely.to_geojson(shapely.box(4, 49, 9, 52)))
    box.to_netcdf(tmp_path / "box.nc")
    for region in (geojson, tmp_path / "box.nc", box, box[::-1]):
        np.testing.assert_allclose(region_fraction(data, region), box, atol=1e-6)


def test_box_across_the_date_line(data):
    pacific = data.assign_coords(longitude=data.longitude.values + 180)
    here = region_fraction(data, [-5, 40, 5, 45])
    there = region_fraction(pacific, [175, 40, -175, 45])
    np.testing.assert_allclose(here, there, atol=1e-5)
    assert here.sum() > 0


def test_shapefile(data):
    fraction = region_fraction(data, RHINE)
    part = fraction.where(fraction > 0, drop=True)
    assert float(fraction.max()) == pytest.approx(1)
    # The Rhine basin is about 185 000 km2, from the Alps to the Dutch coast
    area = float((fraction * area_of(data)).sum()) / 1e6
    assert area == pytest.approx(185_000, rel=0.15)
    assert 46 < float(part.latitude.min()) < 47.5 and 51 < float(part.latitude.max()) < 53


def area_of(data):
    return xr.DataArray(cell_area(data), dims="latitude")


# ------------------------------------------------------------------------------ many runs


def test_continue_after_a_crash(data, tmp_path, capsys):
    options = dict(region=EVENT["region"], every="1D", folder=tmp_path, lead="2D")
    wam.track_each(data, start="2021-07-10", end="2021-07-11", **options)
    capsys.readouterr()
    runs = wam.track_each(data, start="2021-07-10", end="2021-07-12", **options)
    assert capsys.readouterr().out.split()[:2] == ["2021-07-12", "3"]  # only the last day
    assert runs.sizes["event"] == 3
    alone = wam.track(data, EVENT["region"], ("2021-07-11", "2021-07-11"), lead="2D")
    np.testing.assert_allclose(runs.e_track[1], alone.e_track.sum("time"), rtol=1e-4, atol=1e-6)
    table = wam.compare(runs)
    assert (table.drop(columns="tagged (mm)").sum(axis=1).round() == 100).all()

    with pytest.raises(ValueError, match="kvf was 3 and is now 0"):
        wam.track_each(data, start="2021-07-10", end="2021-07-12", **options, kvf=0)


def test_add_years_later(data, tmp_path):
    """More data at the end: the old runs still count, and the new ones get the same time step."""
    options = dict(region=EVENT["region"], every="1D", folder=tmp_path, lead="2D")
    half = data.sel(time=slice(None, "2021-07-08"))
    wam.track_each(half, start="2021-07-05", end="2021-07-06", **options, timestep=600)
    runs = wam.track_each(data, start="2021-07-05", end="2021-07-08", **options)
    assert runs.sizes["event"] == 4
    steps = {wam.settings(file)["track"]["timestep"] for file in tmp_path.glob("*.nc")}
    assert steps == {600}

    changed = data.assign(precip=data.precip * 1.1)
    with pytest.raises(ValueError, match="the data is different"):
        wam.track_each(changed, start="2021-07-05", end="2021-07-08", **options)


def test_data_on_disk_gives_the_same(data, result, tmp_path):
    for day, part in data.groupby(data.time.dt.strftime("%Y-%m-%d")):
        part.to_netcdf(tmp_path / f"{day}.nc")
    lazy = wam.open_data(tmp_path)
    assert lazy.precip.chunks
    np.testing.assert_allclose(wam.track(lazy, **EVENT).e_track, result.e_track, atol=1e-5)


def test_latitude_the_other_way_round_is_fine(data, result):
    flipped = wam.track(data.sortby("latitude"), **EVENT)
    np.testing.assert_array_equal(flipped.e_track, result.e_track)


# ------------------------------------------------------------------------------- mistakes


def test_dates_without_time_are_whole_days(data):
    clock = Clock(data)
    start, end = clock.period(("2021-07-13", "2021-07-13"))
    assert end - start == 86400
    start, end = clock.period(("2021-07-13T00:00", "2021-07-13T06:00"))
    assert end - start == 6 * 3600


@pytest.mark.parametrize(
    "change, message",
    [
        (dict(event=("2022-07-13", "2022-07-14")), "isn't inside the data, which has 2021"),
        (dict(event=("13-07-2021", "14-07-2021")), "Write it as '2021-07-13'"),
        (dict(event="2021-07-13"), "first and last time"),
        (dict(region=[100, 20, 110, 30]), "outside the data"),
        (dict(region=[4, 52, 9, 49]), "The order is"),
        (dict(region="nowhere.shp"), "There is no region file"),
        (dict(timestep=1000), "Choose for example 1080 s"),
        (dict(direction="back"), "'backward' or 'forward'"),
        (dict(lead="ten days"), "Write '10D'"),
    ],
)
def test_wrong_settings(data, change, message):
    with pytest.raises((ValueError, FileNotFoundError), match=message):
        wam.track(data, **{**EVENT, **change})


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda d: d.drop_vars("precip"), "precip: precipitation"),
        (lambda d: d.rename(evap="evaporation"), "Did you mean 'evaporation'"),
        (lambda d: d.assign(precip=d.precip * 3600), "too much for"),
        (lambda d: d.assign(precip=d.precip.assign_attrs(units="m")), "Convert the values"),
        (lambda d: d.assign(evap=-d.evap), "mostly negative"),
        (lambda d: d.where(d.latitude > 40), "missing values"),
        (lambda d: d.isel(time=[0, 1, 2, 5, 6, 7]), "gap in the data after"),
        (lambda d: d.isel(time=slice(None, None, -1)), "aren't in order"),
    ],
)
def test_wrong_data(data, change, message):
    with pytest.raises(ValueError, match=message):
        wam.track(change(data), **EVENT)


def test_one_missing_value_anywhere_is_found(data):
    broken = data.copy(deep=True)
    broken.precip[37, 3, 3] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        wam.track(broken, **EVENT)


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.assign_coords(latitude=d.latitude.values[::-1]),
        lambda d: d.assign(fy_upper=-d.fy_upper, fy_lower=-d.fy_lower),
        lambda d: d.assign(precip=d.precip / 3600, evap=d.evap / 3600),
        lambda d: d.assign(precip=d.precip * 3.6),  # metres per hour
    ],
)
def test_water_balance_shows_what_no_other_check_sees(data, change):
    with pytest.warns(UserWarning, match="water balance of the data doesn't fit"):
        wam.track(change(data), **EVENT)


def test_doubts_can_be_overruled_and_that_is_remembered(data, recwarn):
    wrong = data.assign(evap=-data.evap.where(data.evap > 1e-5, 0))
    result = wam.track(wrong, **EVENT, check=False)
    assert "checks of the input data were switched off" in wam.methods(result)
    assert json.loads(result.attrs["settings"])["track"]["check"] is False


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("days", [("2021-07-07", "2021-07-08"), ("2021-07-13", "2021-07-14")])
def test_good_data_gives_no_warnings(data, days):
    wam.track(data, EVENT["region"], days)


def test_download_tries_again_after_half_an_answer(monkeypatch, tmp_path):
    """The real server regularly sends an empty answer (without an error)."""
    asked = []

    def server(url, timeout):
        asked.append(url)
        hours = 24 if "[0:23]" in unquote(url) else 1
        numbers = np.full(hours * 61 * 61, 1e-5, ">f4").tobytes()
        full = b"Dataset {} \nData:\n" + bytes(8) + numbers
        return io.BytesIO({1: full[:15], 2: full[:500]}.get(len(asked), full))

    monkeypatch.setattr("wam2layers.data.urlopen", server)
    monkeypatch.setattr("wam2layers.data.urlretrieve", None)  # not needed here
    monkeypatch.setattr("wam2layers.data.clock.sleep", lambda seconds: None)
    domain = [-10, 30, 20, 60]
    data = wam.download_era5(tmp_path, domain, "2021-07-01", "2021-07-02")
    assert dict(data.sizes) == {"time": 49, "latitude": 61, "longitude": 61}
    assert len(asked) == 3 * 8 + 2  # 3 files with 8 variables, and 2 half answers
    with pytest.raises(ValueError, match="another domain"):
        wam.download_era5(tmp_path, [-20, 30, 10, 60], "2021-07-01", "2021-07-02")
