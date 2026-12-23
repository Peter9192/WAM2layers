"""The small cases of version 3 (tests/test_data) should give the same numbers."""

import compare_with_v3 as v3
import numpy as np
import pytest
import xarray as xr

import wam2layers as wam

pytestmark = pytest.mark.filterwarnings("ignore:There are only")


@pytest.mark.parametrize("case", [v3.rhine, v3.volta])
def test_tracking(case):
    # Version 3 calculated the area of the cells in single precision, which is up to 3e-5 off
    assert max(case().values()) < 5e-5
    # With the area of version 3 only rounding errors are left
    assert max(case(same_area=True).values()) < 1e-5
    # And without its known bug the difference is much larger, so this test can fail
    assert max(case(like_v3=False).values()) > 1e-3


@pytest.mark.parametrize("folder, day", [("era5", "2022-08-31"), ("era5_pl", "2020-01-01")])
def test_preparing(folder, day):
    data = wam.prepare_era5(v3.HERE / folder)
    reference = xr.open_dataset(v3.OUT / f"preprocessed_data/{day}_fluxes_storages.nc")
    fine = np.ones(data.s_upper.shape, dtype=bool)
    tolerance = 1e-6
    if folder == "era5_pl":
        # Version 3 cut off the decimals of the surface pressure. Usually that hardly matters, but
        # sometimes the surface became equal to a level, and the two were mixed up.
        with xr.open_dataset(v3.HERE / "era5_pl/ERA5_2020-01-01_sp.nc") as ds:
            fine = np.floor(ds.sp.values) % 2500 > 0
        tolerance = 1e-4
        assert 0.99 < fine.mean() < 1
    for name in reference.data_vars:
        if name.endswith("_bnds"):
            continue
        there, here = reference[name].values, data[name].values
        assert np.abs(here - there)[fine].max() < tolerance * np.abs(there).max(), name
