"""Run the scripts of the examples from start to end, on a small world that we made up.

Not tested here, because they need too many kinds of files: reproduce_inspire.py, and the
downloads of climate_models.py.
"""

import functools
import runpy
import subprocess
import sys
from pathlib import Path

import cartopy.io.shapereader
import numpy as np
import pandas as pd
import pytest
import shapefile
import shapely
import xarray as xr
from matplotlib import pyplot as plt
from test_data import samples
from test_data.samples import atmosphere

import wam2layers as wam
from wam2layers import download_preprocessed
from wam2layers.preprocessing import close_balance
from wam2layers.utils.grid import get_cell_sizes, select_domain

EXAMPLES = Path(__file__).parents[1]
BASIN = shapely.box(-65, -10, -45, 10)


def make_day(date, domain=None, step=5.0):
    """Return the input of one day, for the whole world on a grid of some degrees."""
    grid = {
        "latitude": np.arange(80, -81, -step),
        "longitude": np.arange(-180, 180, step),
    }
    lat, lon = (xr.DataArray(values, dims=name) for name, values in grid.items())
    # One time more, because we need the transport before the first
    times = pd.date_range(date, periods=4, freq="6h") - pd.Timedelta("6h")
    times = times.append(times[-1:] + pd.Timedelta("6h"))
    air = [atmosphere(pd.Timestamp("2021-07-10"), lat, lon)] * 5
    air = xr.concat(air, "time").assign_coords(grid | {"time": times})
    half = xr.DataArray([0.5, 0.5], {"layer": ["lower", "upper"]}) * 1e5 / 9.80665
    layers = xr.Dataset({"s": air.q, "fx": air.q * air.u, "fy": air.q * air.v}) * half
    layers = layers.assign(precip=air.q * 0 + 6e-5, evap=air.q * 0 + 6e-5)
    wam_input = close_balance(layers.transpose("time", "layer", ...)).isel(
        time=slice(1, None)
    )
    return select_domain(wam_input, domain)


def write_day(
    *, preprocessed_data_folder, preprocess_start_date, tracking_domain, step=5.0, **_
):
    """Make the file that `download_from_config` would get from the server."""
    preprocessed_data_folder.mkdir(exist_ok=True)
    file = f"{preprocess_start_date}_fluxes_storages.nc"
    make_day(preprocess_start_date, tracking_domain, step).to_netcdf(
        preprocessed_data_folder / file
    )


def write_shape(file, shape=BASIN):
    with shapefile.Writer(file, shapeType=shapefile.POLYGON) as shapes:
        shapes.field("name")
        shapes.record("basin")
        shapes.shape(shapely.geometry.mapping(shape))


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Return a function that runs a script in an empty folder, and gives all its variables."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(download_preprocessed, "download_from_config", write_day)
    yield lambda script: runpy.run_path(str(EXAMPLES / script))
    plt.close("all")


def test_amazon(run):
    """All tagged water is somewhere, and a second time gives the same without new downloads."""
    write_shape("amazon.shp")
    first = run("amazon/amazon.py")
    for values in first["table"].values():
        assert values["tagged (mm)"] == pytest.approx(6e-5 * 31 * 86400, rel=0.01)
        places = ["found (%)", "left the domain (%)", "still in the atmosphere (%)"]
        assert sum(values[place] for place in places) == pytest.approx(100, abs=1)
        assert 0 < values["in the Amazon (%)"] < values["found (%)"]
    assert Path("amazon.png").exists()

    download_preprocessed.download_from_config = None  # would give an error
    assert run("amazon/amazon.py")["table"] == first["table"]


def test_tibetan_plateau(run):
    """The plateau is larger than the basin, so more water comes from there."""
    write_shape("yarlung_zangbo.shp", shapely.box(80, 28, 97, 32))
    budget = run("tibetan-plateau/yarlung_zangbo.py")["budget"]
    assert 0 < budget["from the basin itself"] < budget["from the plateau"] < 100
    assert Path("yarlung_zangbo.png").exists()


def test_storm_daniel(run, monkeypatch):
    """With a storm that moves from west to east, and one rectangle as all land."""
    write_shape("land.shp", shapely.box(-20, 0, 60, 35))
    original = cartopy.io.shapereader.natural_earth
    monkeypatch.setattr(
        cartopy.io.shapereader,
        "natural_earth",
        lambda resolution, category, name: (
            "land.shp" if name == "land" else original(resolution, category, name)
        ),
    )
    grid = make_day("2023-09-05", (-100, 0, 80, 75))
    storm = []
    for x in [15, 25]:
        storm.append(wam.load_region((x - 5, 30, x + 5, 40), grid).astype(float))
    times = pd.to_datetime(["2023-09-05", "2023-09-12"])
    xr.concat(storm, pd.Index(times, name="time")).to_netcdf("storm.nc")

    table = run("storm-daniel/storm_daniel.py")["table"]
    assert list(table) == ["Greece", "Libya", "Around the storm"]
    for values in table.values():
        assert 0 < values["from the sea (%)"] <= values["found (%)"] <= 100
    assert Path("storm_daniel.png").exists()


def test_volta(run, monkeypatch):
    """The evaporation of a month is in the output. The region needs small cells."""
    small_cells = functools.partial(write_day, step=2.5)
    monkeypatch.setattr(download_preprocessed, "download_from_config", small_cells)
    variables = run("west-africa/volta.py")
    output, region = variables["output"], variables["tagged_region"]
    area = get_cell_sizes(output)[0]
    expected = 6e-5 * 31 * 86400 * (region * area).sum()
    np.testing.assert_allclose((output.tagged * area).sum(), expected, rtol=0.01)
    budget = variables["budget"]
    assert 0 < budget.pop("found in the region itself") < budget["found"]
    assert sum(budget.values()) == pytest.approx(100, abs=1)


def test_own_workflow(run, monkeypatch):
    """Both ways give the same. The downloads are there already."""
    monkeypatch.setattr(samples, "END", "2021-07-15")
    Path("data").mkdir()
    samples.write_arco_era5("data")
    run("own-workflow/on_the_fly.py")
    script = EXAMPLES / "own-workflow/several_days.py"
    subprocess.run([sys.executable, script], check=True)
    expected, result = (
        wam.read_output(f"{folder}/backtrack_2021-07-10T00-00.nc")
        for folder in ["output", "output_several_days"]
    )
    assert expected.found.sum() > 0
    xr.testing.assert_equal(result, expected)
