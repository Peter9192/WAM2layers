from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
import shapefile
import xarray as xr
from test_data.samples import lambert_grid

from wam2layers.io import (
    FILE,
    list_output,
    load_region,
    open_input,
    read_input,
    read_output,
    write_output,
)
from wam2layers.tracking import get_interval, track
from wam2layers.utils.grid import get_cell_sizes, select_domain

INPUT_DIR = Path("tests/test_data/verify_output/preprocessed_data")


@pytest.fixture
def ds():
    lon = np.arange(-180, 180, 30)
    lat = np.arange(90, -90, -30)
    time = np.arange(3)

    p = xr.DataArray(
        np.random.randn(len(time), len(lat), len(lon)),
        coords={"time": time, "latitude": lat, "longitude": lon},
    )
    e = xr.DataArray(
        np.random.randn(len(time), len(lat), len(lon)),
        coords={"time": time, "latitude": lat, "longitude": lon},
    )
    return xr.Dataset({"e": e, "p": p})


def test_select_domain(ds):
    """Check subdomain that fits in [-180, 180]."""
    bbox = [0, -20, 90, 60]
    sub = select_domain(ds, bbox)
    assert np.array_equal(sub.latitude, [60, 30, 0])
    assert np.array_equal(sub.longitude, [0, 30, 60, 90])


def test_columns_on_the_edge(ds):
    """They are in the domain, also if it crosses the antimeridian."""
    here = select_domain(ds, [-60, -20, 60, 60])
    across = select_domain(ds, [120, -20, -120, 60])
    assert np.array_equal(here.longitude, [-60, -30, 0, 30, 60])
    assert np.array_equal(across.longitude, [120, 150, -180, -150, -120])


def test_rolling_subdomain(ds):
    """Check subdomain that does not fit in [-180, 180] or [0, 360]."""
    bbox = [130, -20, 40, 60]
    sub = select_domain(ds, bbox)
    assert np.array_equal(sub.longitude, [150, -180, -150, -120, -90, -60, -30, 0, 30])


@pytest.mark.parametrize("box", [(0, 60, 10, 50), (0, 50, 190, 60)])
def test_impossible_box(ds, box):
    with pytest.raises(ValueError, match="In the box"):
        select_domain(ds, box)


def test_part_of_an_interval():
    """If tracking starts in between two times in the input, both parts are the whole."""

    def read(start, end):
        start, end = f"2022-08-31T{start}", f"2022-08-31T{end}"
        return get_interval(read_input(f"{INPUT_DIR}/{FILE}", start, end), 1)

    whole = read("12:00", "13:00")
    first, second = read("12:00", "12:15"), read("12:15", "13:00")

    quarter = 0.75 * whole["start"] + 0.25 * whole["end"]
    np.testing.assert_allclose(first["end"], quarter, rtol=1e-6)
    np.testing.assert_array_equal(second["start"], first["end"])
    for name in ["eastward", "northward", "downward", "rain", "evaporation"]:
        assert abs(whole[name]).max() > 0
        np.testing.assert_allclose(first[name], whole[name] / 4, rtol=1e-6)
        np.testing.assert_allclose(first[name] + second[name], whole[name], rtol=1e-6)


def test_several_days(tmp_path):
    """The input can come from several files. All times are there once, in order."""
    today = xr.open_dataset(INPUT_DIR / "2022-08-31_fluxes_storages.nc")
    today = today.fillna(0)  # the transport at the first time is unknown
    tomorrow = today.assign_coords(time=today.time + np.timedelta64(1, "D"))
    today.to_netcdf(tmp_path / "2022-08-31_fluxes_storages.nc")
    tomorrow.to_netcdf(tmp_path / "2022-09-01_fluxes_storages.nc")

    result = read_input(f"{tmp_path}/{FILE}", "2022-08-31T22:00", "2022-09-01T01:30")
    hours = [f"{time:%d %H:%M}" for time in result.indexes["time"]]
    assert hours == ["31 22:00", "31 23:00", "01 00:00", "01 01:00", "01 01:30"]
    np.testing.assert_array_equal(result.s[1], today.s[23])
    np.testing.assert_array_equal(result.s[2], today.s[0])
    np.testing.assert_allclose(result.s[4], (today.s[1] + today.s[2]) / 2, rtol=1e-6)


def test_missing_times(tmp_path):
    """Stop if there is a gap in the input, instead of continuing with fewer times."""
    ds = xr.open_dataset(INPUT_DIR / "2022-08-31_fluxes_storages.nc")
    ds.drop_isel(time=5).to_netcdf(tmp_path / "2022-08-31_fluxes_storages.nc")
    with pytest.raises(ValueError, match="between 2022-08-31 04:00:00 and"):
        read_input(f"{tmp_path}/{FILE}", "2022-08-31T04:00", "2022-08-31T05:00")

    ds.isel(time=slice(5, None)).to_netcdf(tmp_path / "2022-08-30_fluxes_storages.nc")
    with pytest.raises(ValueError, match="starts at 2022-08-31 05:00:00"):
        read_input(f"{tmp_path}/{FILE}", "2022-08-30T00:00", "2022-08-31T12:00")


@pytest.mark.parametrize("domain", [None, [2, 47, 8, 53]])
def test_region_in_a_file(domain):
    """A region on a larger grid than the input is fine, but not one on another grid."""
    file = "tests/test_data/region_rhine.nc"
    grid = xr.open_dataset(INPUT_DIR / "2022-08-31_fluxes_storages.nc")
    grid = select_domain(grid, domain)
    region = load_region(file, grid)
    assert region.shape == (grid.latitude.size, grid.longitude.size)
    assert region.sum() == select_domain(xr.open_dataarray(file), domain).sum() > 0

    with pytest.raises(ValueError, match="another grid"):
        load_region(file, grid.assign_coords(longitude=grid.longitude + 5))


@pytest.fixture
def triangles(tmp_path):
    """Write a shapefile with two triangles, that don't follow any grid. Return its name."""
    file = str(tmp_path / "triangles.shp")
    with shapefile.Writer(file) as shapes:
        shapes.field("name")
        for x in [3.1, 6.3]:
            shapes.record("triangle")
            shapes.poly([[(x, 48.2), (x + 1.3, 50.9), (x + 2.4, 48.7), (x, 48.2)]])
    return file


def regular_grid(dy, dx):
    coords = {"latitude": np.arange(55, 44, -dy), "longitude": np.arange(0, 12, dx)}
    return xr.Dataset(coords=coords)


@pytest.mark.parametrize(
    "grid",
    [
        regular_grid(0.25, 0.25),
        regular_grid(0.5, 0.625),
        lambert_grid(size=5500),
        lambert_grid(size=20000, rows=50, columns=50),
    ],
    ids=["square", "not square", "flat map", "large cells on a flat map"],
)
def test_area_of_shapes(triangles, grid):
    """The region includes both shapes, and has the same area on every grid."""
    # From the corners of a triangle, on a flat map, and then for the latitude in the middle
    in_degrees = 2 * abs(1.3 * (48.7 - 48.2) - 2.4 * (50.9 - 48.2)) / 2
    middle = (48.2 + 50.9 + 48.7) / 3
    expected = in_degrees * np.cos(np.radians(middle)) * (6.371e6 * np.pi / 180) ** 2

    region = load_region(triangles, grid)
    result = (region * get_cell_sizes(region)[0]).sum()
    np.testing.assert_allclose(result, expected, rtol=0.01)


def test_losses_in_the_output_file(tmp_path):
    """In the files, water that left the domain and water that didn't fit are together."""
    files, region = f"{INPUT_DIR}/{FILE}", "tests/test_data/region_rhine.nc"
    wam_input = read_input(files, "2022-08-31T12:00", "2022-08-31T15:00")
    output = track(wam_input, rain=load_region(region, wam_input))
    output["lost"] = output.lost + 1
    write_output(output, tmp_path)
    file = xr.open_dataset(tmp_path / "backtrack_2022-08-31T12-00.nc")
    np.testing.assert_allclose(file.losses[0], output.left_domain + 1, rtol=1e-6)


def test_write_output_of_other_times(tmp_path):
    """read_input gives times of cftime, but input that you made yourself can have others."""
    wam_input = xr.open_dataset(INPUT_DIR / "2022-08-31_fluxes_storages.nc")
    assert wam_input.time.dtype.kind == "M"  # of numpy
    output = track(wam_input, rain=load_region([4, 48, 7, 52], wam_input))
    write_output(output, tmp_path)
    assert (tmp_path / "backtrack_2022-08-31T00-00.nc").exists()


@pytest.mark.parametrize("tag", ["rain", "evaporation"])
def test_read_output(tmp_path, tag):
    """Reading gives what we wrote, including the period and where it comes from."""
    wam_input = read_input(
        f"{INPUT_DIR}/{FILE}", "2022-08-31T00:00", "2022-08-31T12:00"
    )
    output = track(wam_input, **{tag: load_region([4, 48, 7, 52], wam_input)})
    output["lost"] = output.lost + 1
    write_output(output, tmp_path)
    [file] = tmp_path.glob("*.nc")
    result = read_output(file)

    assert set(result.data_vars) == set(output.data_vars)
    for name in output.data_vars:
        assert output[name].max() > 0 or name == "gained"
        # Files have 32 bits, and left_domain is a difference
        np.testing.assert_allclose(result[name], output[name], rtol=1e-5, atol=1e-6)
    for name in ["layer", "start", "end"]:
        assert (result[name].values == output[name].values).all()
    assert output.attrs.items() <= result.attrs.items()
    assert "ERA5" in result.input


@pytest.mark.parametrize("tag", ["rain", "evaporation"])
def test_list_output(tmp_path, tag, caplog):
    """The output files of one run, in the order of the tracking."""
    hours = [f"2022-08-31T{hour:02d}:00" for hour in (0, 3, 6, 9, 12)]
    periods = list(pairwise(hours))[:: -1 if tag == "rain" else 1]

    def write(start, end, folder=tmp_path, **settings):
        wam_input = read_input(f"{INPUT_DIR}/{FILE}", start, end)
        region = load_region([4, 48, 7, 52], wam_input)
        write_output(track(wam_input, **{tag: region}, **settings), folder)

    for period in periods:
        write(*period)
    files = list_output(tmp_path)
    outputs = [read_output(file) for file in files]
    starts = [output.start.item().strftime("%Y-%m-%dT%H:%M") for output in outputs]
    assert starts == [start for start, _ in periods]
    assert "different" not in caplog.text

    write(*periods[1], timestep=300)  # part of an old run is still there
    assert list_output(tmp_path) == files
    assert "settings of" in caplog.text and "are different" in caplog.text

    files[1].unlink()
    with pytest.raises(ValueError, match="don't follow each other"):
        list_output(tmp_path)
    assert list_output(tmp_path, files[0].name) == files[:1]
    with pytest.raises(FileNotFoundError, match="No output files"):
        list_output(tmp_path / "empty")


def test_read_older_output(tmp_path):
    """Files of older versions don't say what is lost, and where we limited the flux."""
    file = "tests/test_data/verify_output/backtrack_2022-08-31T18-00.nc"
    old = xr.open_dataset(file).drop_vars(["lost", "flux_factor"], errors="ignore")
    old.to_netcdf(tmp_path / "old.nc")
    result = read_output(tmp_path / "old.nc")
    np.testing.assert_array_equal(result.left_domain, old.losses[0])
    assert (result.lost == 0).all() and result.flux_factor.isnull().all()


def test_try_again(monkeypatch):
    """Reading from a server sometimes fails the first time. This doesn't need a server."""
    answers = [IndexError("no data yet"), IndexError("no data yet"), "the data"]
    waiting = []

    def open_dataset(url, **settings):
        assert url == "https://server/2022-08-31_fluxes_storages.nc"
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr("wam2layers.io.xr.open_dataset", open_dataset)
    monkeypatch.setattr("wam2layers.io.clock.sleep", waiting.append)
    assert open_input(f"https://server/{FILE}", "2022-08-31") == "the data"
    assert len(waiting) == 2 and waiting[1] > waiting[0]
