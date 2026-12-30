"""The scripts give the same results as the old code, that made the reference files."""

import runpy
import sys
from pathlib import Path

import numpy as np
import xarray as xr

REFERENCE = Path("tests/test_data/verify_output").absolute()


def run(script, folder, monkeypatch, *arguments):
    """Run a script as if the repository is in another folder, to keep its output there."""
    script = Path("src/wam2layers", script).absolute()
    (folder / "tests").symlink_to(Path("tests").absolute())
    monkeypatch.chdir(folder)
    monkeypatch.setattr(sys, "argv", [str(script), *arguments])
    runpy.run_path(str(script), run_name="__main__")


def compare(file, reference, rounding=5e-5, **more_rounding):
    """Compare all variables. Differences are relative to the largest value on the map.

    The old code used numbers of 32 bits, and we use 64, so the last digits are different.
    """
    result, expected = xr.open_dataset(file), xr.open_dataset(reference)
    for name in expected.data_vars:
        if "bnds" not in name:
            allowed = (
                more_rounding.get(name, rounding) * abs(expected[name]).max().item()
            )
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
    # The losses are tiny here, and depend on the last digits of the input. The old code made its
    # input again from the original data for this test
    compare(tmp_path / "output" / file, REFERENCE / file, losses=0.01)


def test_forward(tmp_path, monkeypatch):
    run("scripts/tracking.py", tmp_path, monkeypatch, "forward")
    file = "forwardtrack_1979-07-01T23-00.nc"
    compare(tmp_path / "output" / file, REFERENCE / file)


def test_model_levels(tmp_path, monkeypatch):
    run("scripts/era5_model_levels.py", tmp_path, monkeypatch)
    file = "2022-08-31_fluxes_storages.nc"
    compare(tmp_path / "output" / file, REFERENCE / "preprocessed_data" / file)


def test_pressure_levels(tmp_path, monkeypatch):
    run("scripts/era5_pressure_levels.py", tmp_path, monkeypatch)
    file = "2020-01-01_fluxes_storages.nc"
    reference = REFERENCE / "preprocessed_data" / file
    compare(tmp_path / "output" / file, reference, rounding=1e-4)
