"""The script for ERA5 gives the same water, transport, rain and evaporation as the old code."""

import numpy as np
import pytest
import xarray as xr

from wam2layers.scripts import era5_model_levels

REFERENCE = "tests/test_data/verify_output/preprocessed_data"
FILE = "2022-08-31_fluxes_storages.nc"


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """Return the output of the script and of the old code, in the same format."""
    folder = tmp_path_factory.mktemp("era5")
    files = (
        "tests/test_data/era5/ERA5_{year}-{month:02}-{day:02}{levtype}_{variable}.nc"
    )
    era5_model_levels.main("2022-08-31", "2022-08-31", files, folder)

    old = xr.open_dataset(f"tests/old/{FILE}")
    layers = old[["precip", "evap"]]
    for name in ["s", "fx", "fy"]:
        both = [old[f"{name}_lower"], old[f"{name}_upper"]]
        layers[name] = xr.concat(both, "layer").transpose("time", ...)
    return xr.open_dataset(folder / FILE), layers


@pytest.mark.parametrize("name", ["s", "fx", "fy", "precip", "evap"])
def test_same_layers(results, name):
    """The only difference: transport is now an average between two times."""
    new, old = results[0][name], results[1][name]
    if name in ["fx", "fy"]:
        old = (old + old.shift(time=1)) / 2
    np.testing.assert_allclose(new, old, rtol=0, atol=1e-5 * float(abs(old).max()))


@pytest.mark.parametrize("name", ["s", "fx", "fy", "fz", "precip", "evap"])
def test_reference(results, name):
    """The reference data for the tests of the tracking is the output of this script."""
    new, reference = results[0][name], xr.open_dataset(f"{REFERENCE}/{FILE}")[name]
    atol = 1e-5 * float(abs(reference).max())
    np.testing.assert_allclose(new, reference, rtol=0, atol=atol)
