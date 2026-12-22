import threading
import time
from datetime import datetime, timedelta

import cftime
import numpy as np
import pandas as pd
import pytest

from betweentimes import Between, from_files


class Counted:
    """Load a field that is equal to the time, and remember what was loaded."""

    def __init__(self, delay=0.0):
        self.loaded, self.threads, self.delay = [], set(), delay

    def __call__(self, t):
        time.sleep(self.delay)
        self.loaded.append(t)
        self.threads.add(threading.current_thread().name)
        return np.full((2, 3), float(t))


@pytest.mark.parametrize("ahead", [0, 1, 3])
@pytest.mark.parametrize("backward", [False, True])
def test_interpolates_and_loads_everything_once(ahead, backward):
    load = Counted()
    moments = np.linspace(0, 10, 41)[:: -1 if backward else 1]
    with Between(range(11), load, ahead) as field:
        for t in moments:
            np.testing.assert_allclose(field(t), t)
            assert len(field._fields) <= 2 + ahead
    assert sorted(load.loaded) == list(range(11))


def test_loads_the_next_field_in_the_background():
    load = Counted(delay=0.05)
    with Between(range(8), load, ahead=1) as field:
        field(0.5)
        time.sleep(0.15)  # the model is busy
        start = time.perf_counter()
        field(1.5)
        assert time.perf_counter() - start < 0.04
    assert all("betweentimes" in name for name in load.threads)


@pytest.mark.parametrize(
    "start, step",
    [
        (np.datetime64("2020-01-01", "ns"), np.timedelta64(360, "m")),
        (pd.Timestamp("2020-01-01"), pd.Timedelta("6h")),
        (datetime(2020, 1, 1), timedelta(hours=6)),
        (cftime.DatetimeNoLeap(2020, 1, 1), timedelta(hours=6)),
        (0.5, 6),
    ],
)
def test_any_kind_of_time(start, step):
    times = [start, start + step, start + 2 * step]
    fields = {t: i for i, t in enumerate(Between(times, None).times)}
    with Between(times, lambda t: np.array(fields[t])) as field:
        assert field(start + step / 4) == pytest.approx(0.25)
        assert field(start + step * 3 / 2) == pytest.approx(1.5)
        assert field(start + 2 * step) == 2


def test_steps():
    with Between(range(3), Counted(), method="previous") as field:
        assert [field(t)[0, 0] for t in (0, 0.9, 1, 1.1, 2)] == [0, 0, 1, 1, 2]
    with Between(range(3), Counted(), method="next") as field:
        assert [field(t)[0, 0] for t in (0, 0.1, 1, 1.1, 2)] == [0, 1, 1, 2, 2]


def test_random_order():
    with Between(range(20), Counted(), ahead=2) as field:
        for t in np.random.default_rng(0).uniform(0, 19, 100):
            np.testing.assert_allclose(field(t), t)


def test_result_cannot_be_changed_by_accident():
    with Between(range(3), Counted()) as field:
        for t in (1, 1.5):
            with pytest.raises(ValueError, match="read-only"):
                field(t)[0] = 3


def test_outside_the_data():
    with Between(range(3), Counted()) as field, pytest.raises(ValueError, match="not between 0 and 2"):
        field(2.1)
    with pytest.raises(ValueError, match="increase"):
        Between([0, 2, 1], Counted())


@pytest.mark.parametrize("ahead", [0, 1])
def test_error_while_loading_and_then_another_attempt(ahead):
    broken = [True]

    def load(t):
        if broken:
            broken.pop()
            raise OSError("server is down")
        return np.array(float(t))

    with Between([0, 1], load, ahead) as field:
        with pytest.raises(OSError, match="server is down"):
            field(0)
        assert field(0) == 0


@pytest.fixture
def files(tmp_path):
    """Hourly data in a file per day."""
    xr = pytest.importorskip("xarray")
    times = pd.date_range("2020-01-01", periods=72, freq="1h")
    values = np.arange(72.0)[:, None] * [1, 10, 100]
    ds = xr.Dataset({"a": (("time", "x"), values), "b": ("time", -np.arange(72.0))}, {"time": times, "x": [1, 2, 3]})
    for day, part in ds.groupby("time.day"):
        part.to_netcdf(tmp_path / f"day{day}.nc")
    return sorted(tmp_path.glob("*.nc"))


@pytest.mark.parametrize("ahead", [0, 1])
@pytest.mark.parametrize("backward", [False, True])
def test_files(files, backward, ahead):
    moments = pd.date_range("2020-01-01", "2020-01-03 23:00", freq="20min")
    with from_files(files, ["a"], prepare=lambda ds: ds.sel(x=[1, 3]), ahead=ahead) as field:
        for t in moments[::-1] if backward else moments:
            hours = (t - moments[0]) / pd.Timedelta("1h")
            assert list(field(t)) == ["a"]
            np.testing.assert_allclose(field(t).a, [hours, 100 * hours])


def test_same_time_in_two_files(files):
    with pytest.raises(ValueError, match="is in .*day1.nc and in"):
        from_files([*files, files[0]])
