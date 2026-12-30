"""The scripts give the same results as the reference files.

The old code made these files. A commit that changes the results also updates them.
"""

import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

REFERENCE = Path("tests/test_data/verify_output").absolute()
ERA5 = "ERA5_{year}-{month:02}-{day:02}{levtype}_{variable}.nc"


def run(script, folder, monkeypatch, *arguments):
    """Run a script as if the repository is in another folder, to keep its output there."""
    script = Path("src/wam2layers", script).absolute()
    (folder / "tests").symlink_to(Path("tests").absolute())
    monkeypatch.chdir(folder)
    monkeypatch.setattr(sys, "argv", [str(script), *arguments])
    runpy.run_path(str(script), run_name="__main__")


def compare(file, reference, rounding=1e-5):
    """Compare all variables. Differences are relative to the largest value on the map."""
    result, expected = xr.open_dataset(file), xr.open_dataset(reference)
    for name in expected.data_vars:
        if "bnds" not in name:
            allowed = rounding * abs(expected[name]).max().item()
            np.testing.assert_allclose(
                result[name].squeeze(),
                expected[name].squeeze(),
                0,
                allowed,
                err_msg=name,
            )


def test_backward(tmp_path, monkeypatch):
    run("scripts/tracking.py", tmp_path, monkeypatch, "backward")
    file = "backtrack_2022-08-31T18-00.nc"
    compare(tmp_path / "output" / file, REFERENCE / file)


def test_forward(tmp_path, monkeypatch):
    run("scripts/tracking.py", tmp_path, monkeypatch, "forward")
    file = "forwardtrack_1979-07-01T23-00.nc"
    compare(tmp_path / "output" / file, REFERENCE / file)


def test_model_levels(tmp_path, monkeypatch):
    arguments = ["2022-08-31", "2022-08-31", "--files", f"tests/test_data/era5/{ERA5}"]
    run("scripts/era5_model_levels.py", tmp_path, monkeypatch, *arguments)
    file = "2022-08-31_fluxes_storages.nc"
    compare(tmp_path / "wam_input" / file, REFERENCE / "preprocessed_data" / file)


def test_pressure_levels(tmp_path, monkeypatch):
    files = f"tests/test_data/era5_pl/{ERA5}"
    arguments = ["2020-01-01", "2020-01-01", "--files", files]
    run("scripts/era5_pressure_levels.py", tmp_path, monkeypatch, *arguments)
    file = "2020-01-01_fluxes_storages.nc"
    compare(tmp_path / "wam_input" / file, REFERENCE / "preprocessed_data" / file)


@pytest.mark.parametrize(
    "direction, tagged, source, hours, day, region",
    [
        ("backward", "tagged_precip", "precip", slice(13, 24), "2022-08-31", "rhine"),
        ("forward", "tagged_evap", "evap", slice(1, 13), "1979-07-01", "lake_volta"),
    ],
)
def test_tagged(tmp_path, monkeypatch, direction, tagged, source, hours, day, region):
    """We tag all rain in the tagging period, or all evaporation, and nothing else.

    The first hour of that is the one that ends at 13:00 or at 1:00.
    """
    run("scripts/tracking.py", tmp_path, monkeypatch, direction)
    files = list((tmp_path / "output").glob("*.nc"))
    result = sum(xr.open_dataset(file)[tagged].squeeze(drop=True) for file in files)

    data = xr.open_dataset(REFERENCE / f"preprocessed_data/{day}_fluxes_storages.nc")
    region = xr.open_dataarray(REFERENCE.parent / f"region_{region}.nc").values
    expected = data[source].isel(time=hours).sum("time") * 3600 * region
    np.testing.assert_allclose(result, expected, rtol=1e-5)
