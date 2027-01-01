"""Do the scripts of the datasets download the right files? Without contacting a server."""

import io
import sys
import urllib.request

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from test_data.samples import lambert_grid

from wam2layers.datasets import arco_era5, cerra, era5, jra3q, merra2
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


def test_arco_era5(monkeypatch, tmp_path):
    """Only the box, although the data in the cloud goes from 0 to 360 degrees."""
    times = pd.date_range("2021-07-10", periods=5, freq="1h")
    grid = {"latitude": np.arange(90, -91, -2.0), "longitude": np.arange(0, 360, 2.0)}
    coords = {"time": times, "level": [500, 1000]} | grid
    world = xr.DataArray(np.ones((5, 2, 91, 180)), coords) * xr.DataArray(times.hour)
    world = xr.Dataset(dict.fromkeys(arco_era5.NAMES, world)).assign(more=world)
    monkeypatch.setattr(xr, "open_zarr", lambda *args, **kwargs: world)

    arco_era5.download(times[0], times[2], BOX, tmp_path)
    files = sorted(tmp_path.glob("*.nc"))
    assert [file.name[-6:] for file in files] == ["T00.nc", "T01.nc", "T02.nc"]
    data = xr.open_dataset(files[1])
    assert set(data.data_vars) == set(arco_era5.NAMES)
    np.testing.assert_array_equal(data.longitude, np.arange(-2, 15, 2))
    np.testing.assert_array_equal(data.latitude, np.arange(56, 43, -2))

    changed = files[0].stat().st_mtime_ns
    arco_era5.download(times[0], times[3], BOX, tmp_path)
    assert files[0].stat().st_mtime_ns == changed
    assert len(list(tmp_path.glob("*.nc"))) == 4
    assert (tmp_path / "history.txt").read_text().count("arco_era5.download") == 2


def test_arco_era5_model_levels(monkeypatch, tmp_path):
    """The files are like those of era5.download, but with the credit of ARCO-ERA5."""
    times = pd.date_range("2021-07-10", periods=30, freq="1h")
    grid = {"latitude": np.arange(90, -91, -2.0), "longitude": np.arange(0, 360, 2.0)}
    values = {"u": 5, "v": 3, "q": 0.005, "sp": 1e5, "tp": 1e-4, "e": -1e-4, "tcw": 50}
    values |= {"u10": 5, "v10": 3, "d2m": 280}
    level = {"hybrid": np.arange(1, 138, dtype="float32")}
    worlds = {}
    for url, extra in [(arco_era5.URL_MODEL_LEVELS, level), (arco_era5.URL, {})]:
        coords = {"time": times} | extra | grid
        shape = [len(x) for x in coords.values()]
        worlds[url] = xr.Dataset(
            {
                name: (list(coords), np.full(shape, values[short], "float32"))
                for name, short in arco_era5.NAMES.items()
            },
            coords,
        )
    monkeypatch.setattr(xr, "open_zarr", lambda url, **kwargs: worlds[url])

    period = times[0], times[24]
    arco_era5.download_model_levels(*period, BOX, tmp_path)
    assert len(list(tmp_path.glob("*.nc"))) == 2 * 7
    profile = xr.open_dataset(tmp_path / "ERA5_2021-07-10_ml_u.nc")
    assert profile.u.dims == ("valid_time", "model_level", "latitude", "longitude")
    assert list(profile.model_level) == era5.LEVELS

    result = era5.preprocess(*period, BOX, tmp_path)
    np.testing.assert_array_equal(result.longitude, np.arange(-2, 15, 2))
    np.testing.assert_allclose(result.s.sum("layer"), 50, rtol=1e-5)
    np.testing.assert_allclose(result.fx.sum("layer")[1:], 5 * 50, rtol=1e-5)
    assert result.source.startswith("ARCO-ERA5")
    assert "ARCO-ERA5: Carver" in result.references
    assert "arco_era5.download_model_levels" in result.history

    changed = [file.stat().st_mtime_ns for file in tmp_path.glob("*.nc")]
    arco_era5.download_model_levels(*period, BOX, tmp_path)  # everything is there
    assert changed == [file.stat().st_mtime_ns for file in tmp_path.glob("*.nc")]

    worlds[arco_era5.URL]["total_column_water"][25] = np.nan
    with pytest.raises(ValueError, match="missing values of tcw on 2021-07-11"):
        arco_era5.download_model_levels(times[24], times[26], BOX, tmp_path)


def test_download_jra3q(monkeypatch, tmp_path):
    """The server has a catalog, and files with several days. Rain has other times."""
    asked = []
    first, last = "2021070100", "2021071018"

    def open_catalog(url):
        group = url.split("/")[-3]
        paths = [
            f"files/{group}/{group}.{variable}.{first}_{last}.nc"
            for folder, variable in jra3q.VARIABLES.values()
            if folder == group
        ]
        text = "".join(f'<dataset urlPath="{path}" />' for path in paths)
        return io.BytesIO(text.encode())

    def open_dataset(url):
        asked.append(url)
        variable = url.split(".")[-3]
        dims = {"time": pd.date_range("2021-07-01", periods=40, freq="6h")}
        if "fc-gauss" in variable:
            dims = {"time": pd.date_range("2021-07-01", periods=240, freq="1h")}
        if "-hyb-" in variable:
            dims["hybrid_level"] = [1, 2]
        dims |= {"lat": np.arange(90, -91, -3.0), "lon": np.arange(0, 360, 3.0)}
        shape = [len(values) for values in dims.values()]
        half = {
            f"{x}_hybrid_half_level": ("hybrid_half_level", [1, 1, 0]) for x in "ab"
        }
        coords = dims | {"hybrid_half_level": [1, 2, 3]}
        data = xr.Dataset(half, coords)
        return data.assign({variable: (list(dims), np.ones(shape))})

    monkeypatch.setattr(urllib.request, "urlopen", open_catalog)
    monkeypatch.setattr(xr, "open_dataset", open_dataset)
    jra3q.download("2021-07-09", "2021-07-10", BOX, tmp_path)
    monkeypatch.undo()

    assert len(asked) == len(set(asked)) == 6  # one file has both days
    data = xr.open_dataset(tmp_path / "JRA-3Q_2021-07-10.nc")
    assert dict(data.sizes)["time"] == 4 and dict(data.sizes)["hour"] == 24
    np.testing.assert_array_equal(data.longitude, [0, 3, 6, 9, 12])
    np.testing.assert_array_equal(data.latitude, [54, 51, 48, 45])
    jra3q.download(
        "2021-07-09", "2021-07-10", BOX, tmp_path
    )  # doesn't contact a server

    with pytest.raises(FileNotFoundError, match="No spfh.* for 2021-07-11"):
        monkeypatch.setattr(urllib.request, "urlopen", open_catalog)
        jra3q.download("2021-07-11", "2021-07-11", BOX, tmp_path)


def test_download_merra2(monkeypatch, tmp_path):
    """We ask for the rows and columns of the box, in three files for each day."""
    asked = []

    class Server:
        content = b"data"

        def get(self, url, params, timeout):
            asked.append((url, params))
            return self

        def raise_for_status(self):
            pass

        def json(self):
            links = [
                {"href": "https://other"},
                {"href": "https://opendap.nasa/file.nc4"},
            ]
            return {"feed": {"entry": [{"links": links}]}}

    monkeypatch.setattr(merra2.requests, "Session", Server)
    merra2.download("2021-07-14", "2021-07-14", BOX, tmp_path)
    parts = [f"MERRA-2_2021-07-14_{x}.nc" for x in ["averages", "moments", "surface"]]
    assert sorted(file.name for file in tmp_path.glob("*.nc")) == parts
    url, params = asked[1]
    assert url == "https://opendap.nasa/file.nc4.dap.nc4"
    # From 44 to 56 degrees north and -1.875 to 13.75 degrees east
    assert params["dap4.ce"] == (
        "/QV[0:1:7][0:1:71][268:1:292][285:1:310];"
        "/DELP[0:1:7][0:1:71][268:1:292][285:1:310];"
        "/lat[268:1:292];/lon[285:1:310];/time"
    )
    merra2.download("2021-07-14", "2021-07-14", BOX, tmp_path)
    assert len(asked) == 6  # a search and a file, for each part

    with pytest.raises(ValueError, match="antimeridian"):
        merra2.download("2021-07-14", "2021-07-14", (170, 0, -170, 10), tmp_path)


def test_download_cerra(data_store, monkeypatch, tmp_path):
    """We get all of Europe, and keep the box, with the first row in the north."""
    asked = []
    grid = lambert_grid(size=100_000, rows=40, columns=40)
    grid = grid.isel(y=slice(None, None, -1))  # as in the files: from the south
    grid["longitude"] = grid.longitude % 360

    def open_dataset(file, engine, backend_kwargs):
        asked.append(file)
        parts = {"profiles": ["q", "u", "v"], "pressure": ["sp"], "rain": ["tp", "eva"]}
        names = parts[file.stem.split("_")[-1]]
        dims = {"time": pd.date_range("2021-07-14", periods=8, freq="3h")}
        if "q" in names:
            dims["hybrid"] = [100.0, 106.0]
        about = {"GRIB_pv": np.arange(214.0), "GRIB_uvRelativeToGrid": 1}
        ones = np.ones([*(len(x) for x in dims.values()), 40, 40])
        fields = {name: ([*dims, "y", "x"], ones, about) for name in names}
        return xr.Dataset(fields, {**dims, "step": 0}).assign_coords(grid.coords)

    monkeypatch.setattr(xr, "open_dataset", open_dataset)
    cerra.download("2021-07-14", "2021-07-14", BOX, tmp_path)
    cerra.download("2021-07-14", "2021-07-14", BOX, tmp_path)
    monkeypatch.undo()
    assert len(asked) == len(data_store) == 3
    assert {file.name for file in tmp_path.glob("*")} == {
        "CERRA_2021-07-14.nc",
        "history.txt",
    }
    data = xr.open_dataset(tmp_path / "CERRA_2021-07-14.nc")
    assert set(data.q.dims) == {"time", "level", "y", "x"}
    assert set(data.tp.dims) == {"forecast", "y", "x"}
    assert data.latitude[0, 0] > data.latitude[-1, 0] and data.sizes["y"] < 20
    assert data.longitude.min() < 0
    np.testing.assert_array_equal(data.b, np.arange(107, 214))
    request = data_store[2][1]
    assert request["leadtime_hour"] == "3" and request["product_type"] == "forecast"
