import logging

import numpy as np
import pytest
import xarray as xr

from wam2layers.conventions.checks import check_input, find_problems
from wam2layers.conventions.layers import from_two_layers

INPUT_FILE = (
    "tests/test_data/verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc"
)


@pytest.fixture
def ds():
    return from_two_layers(xr.open_dataset(INPUT_FILE).isel(time=0).load())


def test_preprocessed_data_is_fine(ds):
    assert find_problems(ds) == ([], [])


@pytest.mark.parametrize(
    "damage, error",
    [
        (lambda ds: ds.drop_vars("evap"), "missing variables: evap"),
        (lambda ds: ds.sortby("latitude"), "latitude should be decreasing"),
        (lambda ds: ds.isel(longitude=[0, 1, 3]), "longitude should have equal steps"),
        (lambda ds: ds.assign_coords(longitude=ds.longitude + 360), "between -180"),
        (lambda ds: ds.where(ds.latitude < 50), "s has"),
    ],
)
def test_wrong_structure(ds, damage, error, caplog):
    """A wrong structure gives an error, or a warning if that is what you want."""
    with pytest.raises(ValueError, match=error):
        check_input(damage(ds), "test")

    with caplog.at_level(logging.WARNING):
        check_input(damage(ds), "test", strict=False)
    assert error in caplog.text


def test_unusual_values(ds, caplog):
    """All unusual values are reported in one message, without stopping."""
    ds["s"][0, 0, 0] = 120
    ds["precip"][0, 0] = -1
    ds["evap"][0, 0] = -1e-4  # dew should be in precip, so evap is never negative

    with caplog.at_level(logging.WARNING):
        check_input(ds, "test")

    assert len(caplog.records) == 1
    assert "s is 120 kg m-2, more than 100" in caplog.text
    assert "precip is -1 kg m-2 s-1, less than 0" in caplog.text
    assert "evap is -0.0001 kg m-2 s-1, less than 0" in caplog.text
    assert not np.isnan(ds.s).any()


def test_negative_moisture_per_layer(ds):
    """Negative moisture is reported with the number of cells in each layer."""
    ds["s"][1, :2, :3] = -0.01
    _, unusual = find_problems(ds)
    assert unusual == [
        "s is -0.01 kg m-2, less than 0 (cells per layer, from the bottom up: 0, 6)"
    ]
