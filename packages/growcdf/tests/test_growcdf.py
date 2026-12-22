import threading

import netCDF4
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import growcdf
from growcdf import AppendError


def data(start="2020-01-01", steps=3, freq="6h", seed=0, use_cftime=False, calendar="standard"):
    if use_cftime:
        time = xr.date_range(start, periods=steps, freq=freq, calendar=calendar, use_cftime=True)
    else:
        time = pd.date_range(start, periods=steps, freq=freq)
    values = np.random.default_rng(seed).normal(15, 5, (steps, 4, 5)).astype("f4")
    return xr.Dataset(
        {"t2m": (("time", "lat", "lon"), values, {"units": "degC"}), "height": ("lat", [1.0, 2, 3, 4])},
        coords={"time": time, "lat": [3.0, 2, 1, 0], "lon": np.arange(5)},
    )


def read(path, **options):
    with xr.open_dataset(path, **options) as ds:
        return ds.load()


@pytest.fixture
def path(tmp_path):
    return tmp_path / "output.nc"


def test_in_parts_is_the_same_as_at_once(path):
    everything = data(steps=10)
    with growcdf.Writer(path) as output:
        for part in (slice(0, 1), slice(1, 6), slice(6, 10)):
            output.append(everything.isel(time=part))
    xr.testing.assert_identical(read(path), everything)


def test_file_from_somebody_else(path):
    """Packed as integers, times in a unit of their own: the usual file from a data centre."""
    first, second = data(), data("2020-01-01 18:00", seed=1)
    packed = {"dtype": "i2", "scale_factor": 0.01, "add_offset": 10.0, "_FillValue": -32767}
    hours = {"units": "hours since 1900-01-01", "dtype": "i4"}
    first.to_netcdf(path, unlimited_dims=["time"], encoding={"t2m": packed, "time": hours})
    second["t2m"][0, 0, 0] = np.nan
    growcdf.append(second, path)
    result = read(path)
    xr.testing.assert_allclose(result, xr.concat([first, second], "time", data_vars="minimal"), atol=0.0051)
    assert np.isnan(result.t2m[3, 0, 0])
    assert result.time.encoding["units"] == "hours since 1900-01-01"


@pytest.mark.parametrize("calendar", ["noleap", "360_day"])
def test_other_calendars(path, calendar):
    first = data("2020-02-28", freq="12h", use_cftime=True, calendar=calendar)
    second = data("2020-03-02", use_cftime=True, calendar=calendar)
    growcdf.append(first, path)
    growcdf.append(second, path)
    assert list(read(path).time.values) == [*first.time.values, *second.time.values]


def test_times_with_bounds(path):
    def with_bounds(ds):
        half = pd.Timedelta("3h")
        ds["bnds"] = ("time", "nv"), np.stack([ds.time - half, ds.time + half], axis=1)
        ds.time.attrs["bounds"] = "bnds"
        return ds

    first, second = with_bounds(data()), with_bounds(data("2020-01-02"))
    growcdf.append(first, path)
    growcdf.append(second, path)
    np.testing.assert_array_equal(read(path).bnds[3:], second.bnds)


def test_text_numbers_and_other_dimensions(path):
    def runs(i):
        return xr.Dataset({"score": ("run", [i / 2]), "name": ("run", [f"run {i}"])}, {"run": [i]})

    for i in range(3):
        growcdf.append(runs(i), path, dim="run")
    result = read(path)
    assert list(result.name.values) == ["run 0", "run 1", "run 2"]
    assert list(result.score.values) == [0, 0.5, 1]


def test_steps_that_are_there_already(path):
    old, new = data(), data("2020-01-01 06:00", seed=1)  # two of three steps overlap
    growcdf.append(old, path)
    with pytest.raises(AppendError, match="already has time = 2020-01-01T06"):
        growcdf.append(new, path)
    xr.testing.assert_identical(read(path), old)

    growcdf.append(new, path, existing="skip")
    np.testing.assert_array_equal(read(path).t2m, np.concatenate([old.t2m, new.t2m[2:]]))
    growcdf.append(new, path, existing="replace")
    np.testing.assert_array_equal(read(path).t2m, np.concatenate([old.t2m[:1], new.t2m]))


def test_step_that_was_only_half_written(path):
    growcdf.append(data(), path)
    with netCDF4.Dataset(path, "a") as file:
        file["t2m"][3] = -1  # and then the computer stopped
    second = data("2020-01-01 18:00", seed=1)
    growcdf.append(second, path)
    np.testing.assert_array_equal(read(path).t2m[3:], second.t2m)
    assert read(path).sizes["time"] == 6


def change(ds, what):
    if what == "grid":
        return ds.assign_coords(lat=ds.lat + 1)
    if what == "size":
        return ds.isel(lon=slice(2))
    if what == "missing variable":
        return ds.drop_vars("t2m")
    if what == "extra variable":
        return ds.assign(extra=ds.t2m)
    if what == "order of dimensions":
        return ds.transpose("lat", ...)
    if what == "before the end":
        return ds.assign_coords(time=ds.time - pd.Timedelta("25h"))
    if what == "order of steps":
        return ds.isel(time=slice(None, None, -1))
    if what == "no coordinate":
        return ds.drop_vars("time")
    raise ValueError(what)


@pytest.mark.parametrize(
    "what",
    ["grid", "size", "missing variable", "extra variable", "order of dimensions"]
    + ["before the end", "order of steps", "no coordinate"],
)
def test_what_does_not_fit_is_refused(path, what):
    growcdf.append(data(), path)
    before = path.read_bytes()
    with pytest.raises(AppendError):
        growcdf.append(change(data("2020-01-02"), what), path)
    assert path.read_bytes() == before


def test_numbers_that_the_file_cannot_store(path):
    first = data(freq="1D")
    integers = {"t2m": {"dtype": "i2", "scale_factor": 0.01}, "time": {"units": "days since 2020-01-01", "dtype": "i8"}}
    growcdf.append(first, path, encoding=integers)
    with pytest.raises(AppendError, match="can't represent"):
        growcdf.append(data("2020-01-05 06:00"), path)
    with pytest.raises(AppendError, match="outside the range"):
        growcdf.append(data("2020-01-05", freq="1D") + 400, path)
    with pytest.raises(AppendError, match="missing values"):
        growcdf.append(data("2020-01-05", freq="1D") * np.nan, path)


def test_fixed_dimension(path):
    data().to_netcdf(path)
    with pytest.raises(AppendError, match="fixed"):
        growcdf.append(data("2020-01-02"), path)


@pytest.mark.skipif(
    tuple(map(int, xr.__version__.split(".")[:2])) < (2026, 12),
    reason="older versions of xarray crash if you use two threads, also without growcdf",
)
def test_reading_in_another_thread(path, tmp_path):
    """Without a lock this crashes Python, instead of failing the test."""
    data(steps=200).to_netcdf(tmp_path / "input.nc")
    stop = threading.Event()
    count = 0

    def keep_reading():
        nonlocal count
        with xr.open_dataset(tmp_path / "input.nc", cache=False) as ds:
            while not stop.is_set():
                ds.t2m[count % 200].load()
                count += 1

    thread = threading.Thread(target=keep_reading)
    thread.start()
    everything = data(steps=300, freq="1h")
    with growcdf.Writer(path) as output:
        for i in range(300):
            output.append(everything.isel(time=[i]))
    stop.set()
    thread.join()
    assert count > 10
    xr.testing.assert_identical(read(path), everything)
