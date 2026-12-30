from pathlib import Path

import numpy as np
import xarray as xr

from wam2layers.io import FILE, read_input

INPUT_DIR = Path("tests/test_data/verify_output/preprocessed_data")


def test_several_days(tmp_path):
    """The input can come from several files. All times are there once, in order."""
    today = xr.open_dataset(INPUT_DIR / "2022-08-31_fluxes_storages.nc")
    tomorrow = today.assign_coords(time=today.time + np.timedelta64(1, "D"))
    today.to_netcdf(tmp_path / "2022-08-31_fluxes_storages.nc")
    tomorrow.to_netcdf(tmp_path / "2022-09-01_fluxes_storages.nc")

    result = read_input(f"{tmp_path}/{FILE}", "2022-08-31T22:00", "2022-09-01T01:00")
    hours = [f"{time:%d %H:%M}" for time in result.indexes["time"]]
    assert hours == ["31 22:00", "31 23:00", "01 00:00", "01 01:00"]
    np.testing.assert_array_equal(result.s[1], today.s[23])
    np.testing.assert_array_equal(result.s[2], today.s[0])
