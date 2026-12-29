"""Test the scripts that prepare data, and the check that users can do on their own data."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

SCRIPTS = Path("scripts/preprocess")
REFERENCE = Path("tests/test_data/verify_output/preprocessed_data")
sys.path.insert(0, str(SCRIPTS))
from blocks import check_layers, close_balance, points_to_layers


@pytest.mark.parametrize(
    "script, folder, day",
    [
        ("era5_model_levels.py", "era5", "2022-08-31"),
        ("era5_pressure_levels.py", "era5_pl", "2020-01-01"),
    ],
)
def test_same_as_command_line(script, folder, day, tmp_path):
    files = f"tests/test_data/{folder}/ERA5_{{day}}_*.nc"
    arguments = [day, day, "--files", files, "--output", tmp_path]
    subprocess.run([sys.executable, SCRIPTS / script, *arguments], check=True)

    result = xr.load_dataset(tmp_path / f"{day}_fluxes_storages.nc")
    expected = xr.load_dataset(REFERENCE / f"{day}_fluxes_storages.nc")
    for name in ["s", "fx", "fy", "fz", "precip", "evap"]:
        # Rounding is relative to the largest value, because fz is a small difference
        margin = 1e-4 * float(abs(expected[name]).max())
        xr.testing.assert_allclose(result[name], expected[name], rtol=0, atol=margin)

    # An hour, that ends at the time label
    length = result.time_bnds.diff("bnds").squeeze("bnds")
    assert (length == np.timedelta64(1, "h")).all()
    assert (result.time_bnds.isel(bnds=1) == result.time).all()
    assert result.s.cell_methods == "time: point"
    assert result.fx.cell_methods == "time: mean"


@pytest.fixture
def layers():
    """Return layers that follow our conventions."""
    coords = {
        "time": xr.date_range("2020-01-01", periods=2, freq="h"),
        "layer": ["lower", "upper"],
        "latitude": [52.0, 51.0, 50.0],
        "longitude": [4.0, 5.0, 6.0, 7.0],
    }
    values = {"s": 10.0, "fx": 100.0, "fy": -50.0, "precip": 1e-4, "evap": 5e-5}
    ds = xr.Dataset(
        {name: xr.DataArray(v, coords, coords) for name, v in values.items()}
    )
    for name in ["precip", "evap"]:
        ds[name] = ds[name].isel(layer=0, drop=True)
    return ds


@pytest.mark.filterwarnings("error")
def test_check_accepts_good_layers(layers):
    check_layers(layers)


@pytest.mark.parametrize(
    "mistake, message",
    [
        (lambda ds: ds.drop_vars("evap"), "evap .* should exist"),
        (lambda ds: ds.assign(precip=ds.s * 0), "precip .* should exist"),
        (lambda ds: ds.assign(fx=ds.fx.where(ds.longitude > 4)), "fx has 12 missing"),
        (lambda ds: ds.isel(layer=[1, 0]), "'lower' and 'upper', in that order"),
        (lambda ds: ds.isel(latitude=[2, 1, 0]), "latitude should decrease"),
        (lambda ds: ds.isel(longitude=[0, 1, 3]), "longitude should have equal steps"),
    ],
)
def test_check_refuses_wrong_structure(layers, mistake, message):
    with pytest.raises(ValueError, match=message):
        check_layers(mistake(layers))


@pytest.mark.parametrize(
    "mistake, message",
    [
        (lambda ds: ds.assign(evap=-ds.evap), "evap is between"),
        (lambda ds: ds.assign(precip=ds.precip * 3600), "precip is between"),
    ],
)
def test_check_warns_for_unusual_values(layers, mistake, message):
    with pytest.warns(UserWarning, match=message):
        check_layers(mistake(layers))


def test_vertical_flux_closes_balance(layers):
    """Only the lower layer gets evaporation, and rain takes the same from both.

    Nothing else moves or changes. So what rain takes from the upper layer comes from below:
    fz = -rain / 2. In total, the difference between evaporation and rain vanishes.
    """
    layers["fx"], layers["fy"] = layers.fx * 0, layers.fy * 0
    result = close_balance(layers).isel(time=1, latitude=1, longitude=[1, 2])
    rain, evap = 1e-4, 5e-5
    residual = rain - evap
    np.testing.assert_allclose(result.residual, residual)
    np.testing.assert_allclose(result.fz, rain / 2 - evap - residual / 2)


def test_calculate_directly():
    """Dask would keep all input in memory until the end of the day."""
    grid = {"latitude": [52.0, 51.0], "longitude": [4.0, 5.0]}
    levels = {"level": [50000.0, 100000.0], **grid}
    data = xr.Dataset({name: xr.DataArray(1.0, levels, levels) for name in "quv"})
    surface = data.isel(level=1, drop=True).assign(p=xr.DataArray(1e5, grid, grid))
    layers = points_to_layers(data, surface, boundary=0.8 * surface.p)
    assert not layers.chunks
