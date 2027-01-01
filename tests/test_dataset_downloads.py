"""Do the scripts of the datasets download the right files? Without contacting a server."""

import sys

import pandas as pd
import pytest
import xarray as xr

from wam2layers.datasets import era5
from wam2layers.downloading import cds_area

BOX = (-2, 44, 14, 56)


class DataStore(list):
    """An imitation of cdsapi, that remembers what we asked. It can stop, as if we lost contact."""

    stop_after = 1000

    def Client(self):
        return self

    def retrieve(self, dataset, request, file):
        date = request.get("date", "2021-07-14")
        times = pd.to_datetime([f"{date}T{hour}" for hour in request["time"]])
        xr.Dataset(coords={"valid_time": times}).to_netcdf(file)
        self.append((dataset, request, file))
        if len(self) == self.stop_after:
            raise ConnectionError


@pytest.fixture
def data_store(monkeypatch):
    store = DataStore()
    monkeypatch.setitem(sys.modules, "cdsapi", store)
    return store


def test_era5(data_store, tmp_path):
    """A file per day and variable, and it continues after an interruption."""
    data_store.stop_after = 5
    period = "2021-07-10", "2021-07-11"
    with pytest.raises(ConnectionError):
        era5.download(*period, BOX, tmp_path)
    assert len(list(tmp_path.glob("*.nc"))) == 4  # the last one is not complete

    era5.download(*period, BOX, tmp_path)
    assert len(data_store) == 5 + 2 * 7 - 4
    names = {file.name for file in tmp_path.glob("*.nc")}
    for name in ["sp", "tp", "e", "tcw", "ml_u", "ml_v", "ml_q"]:
        assert {f"ERA5_2021-07-10_{name}.nc", f"ERA5_2021-07-11_{name}.nc"} <= names
    era5.download(*period, BOX, tmp_path)
    assert len(data_store) == 15  # everything is there

    [dataset, request, _] = data_store[5]
    assert dataset == "reanalysis-era5-complete"
    assert request["param"] == "131" and request["levelist"] == era5.LEVELS
    assert request["area"] == [56, -2, 44, 14]  # north, west, south, east
    assert request["date"] == "2021-07-10" and len(request["time"]) == 24
    assert "era5.download {" in (tmp_path / "history.txt").read_text()


def test_era5_until_the_end(data_store, tmp_path):
    """Only the hours that we ask for. If we need more hours of a day later, it gets a new file."""
    noon, midnight = pd.Timestamp("2021-07-10T12:00"), pd.Timestamp("2021-07-11")
    era5.download(noon, midnight, BOX, tmp_path)
    hours = [(request["date"], len(request["time"])) for _, request, _ in data_store]
    assert hours == 7 * [("2021-07-10", 12)] + 7 * [("2021-07-11", 1)]

    era5.download(noon, "2021-07-11T05:00", BOX, tmp_path)
    assert len(data_store) == 21
    assert data_store[-1][1]["time"][-1] == "05:00"


def test_box_across_antimeridian():
    assert cds_area((170, -10, -170, 10)) == [10, 170, -10, 190]
