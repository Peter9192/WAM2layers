import numpy as np
import pytest
import xarray as xr

from wam2layers.config import BoundingBox
from wam2layers.tracking import (
    FILE,
    get_input_times,
    open_input,
    read_interval,
    select_domain,
)
from wam2layers.utils.calendar import cftime_from_iso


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
    bbox = BoundingBox(0, -20, 90, 60)
    sub = select_domain(ds, bbox)
    assert np.array_equal(sub.latitude, [60, 30, 0])
    assert np.array_equal(sub.longitude, [0, 30, 60, 90])


def test_columns_on_the_edge(ds):
    """They are in the domain, also if it crosses the antimeridian."""
    here = select_domain(ds, BoundingBox(-60, -20, 60, 60))
    across = select_domain(ds, BoundingBox(120, -20, -120, 60))
    assert np.array_equal(here.longitude, [-60, -30, 0, 30, 60])
    assert np.array_equal(across.longitude, [120, 150, -180, -150, -120])


def test_rolling_subdomain(ds):
    """Check subdomain that does not fit in [-180, 180] or [0, 360]."""
    bbox = BoundingBox(130, -20, 40, 60)
    sub = select_domain(ds, bbox)
    assert np.array_equal(sub.longitude, [150, -180, -150, -120, -90, -60, -30, 0, 30])


def test_part_of_an_interval():
    """If tracking starts in between two times in the input, both parts are the whole."""

    def read(start, end):
        start, end = (
            cftime_from_iso(f"2022-08-31T{time}", "standard") for time in [start, end]
        )
        files = f"tests/test_data/verify_output/preprocessed_data/{FILE}"
        example = xr.open_dataset(
            files.format(time=start),
            decode_times=xr.coders.CFDatetimeCoder(use_cftime=True),
        )
        input_times = get_input_times(example, start, end)
        return read_interval(files, input_times, start, end, None, False)

    whole = read("12:00", "13:00")
    first, second = read("12:00", "12:15"), read("12:15", "13:00")

    quarter = 0.75 * whole["start"] + 0.25 * whole["end"]
    np.testing.assert_allclose(first["end"], quarter, rtol=1e-6)
    np.testing.assert_array_equal(second["start"], first["end"])
    for name in ["eastward", "northward", "downward", "rain", "evaporation"]:
        assert abs(whole[name]).max() > 0
        np.testing.assert_allclose(first[name], whole[name] / 4)
        np.testing.assert_allclose(first[name] + second[name], whole[name])


def test_file_with_one_time():
    """The interval of the input follows from the bounds, if the preprocessing started at 23:00."""
    times = xr.date_range("2022-08-31T22:00", periods=2, freq="1h", use_cftime=True)
    example = xr.Dataset(
        {"time_bnds": (["time", "bnds"], [times])}, {"time": times[1:]}
    )
    assert get_input_times(example, times[0], times[1]) == list(times)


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

    monkeypatch.setattr("wam2layers.tracking.xr.open_dataset", open_dataset)
    monkeypatch.setattr("wam2layers.tracking.clock.sleep", waiting.append)
    time = cftime_from_iso("2022-08-31", "standard")
    assert open_input(f"https://server/{FILE}", time) == "the data"
    assert len(waiting) == 2 and waiting[1] > waiting[0]
