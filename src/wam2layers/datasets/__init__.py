"""Raw data: what WAM2layers needs to know about each dataset.

A dataset module has two functions and a dict:

    fetch(time, location, settings) -> xr.Dataset
        the variables at one time, as they are stored: where and how
    fix(native, settings) -> xr.Dataset
        the variables that integrate takes: what the numbers mean
    ATTRS
        global attributes for the forcing data made from it

The variables that `fix` gives are checked by `validation.validate_input`. Supporting a
new dataset means writing a module with these, and adding it to DATASETS.
"""

from collections.abc import Callable

import xarray as xr

from wam2layers.datasets import arco_era5, cmip6, era5, ukesm
from wam2layers.datasets.validation import validate_input
from wam2layers.utils.calendar import CfDateTime

DATASETS = {"era5": era5, "arco-era5": arco_era5, "cmip6": cmip6, "ukesm": ukesm}

RawData = Callable[[CfDateTime], xr.Dataset]


def raw_data(dataset: str, location: str | None, settings) -> RawData:
    """Return the raw data of a dataset as a function of time, fetched and fixed.

    raw = raw_data("era5", "ERA5_{year}-{month:02d}-{day:02d}{levtype}_{variable}.nc", settings)
    raw(time)  # q, u, v, ps, ... at that time
    """
    module = DATASETS[dataset]

    def at(t: CfDateTime) -> xr.Dataset:
        data = module.fix(module.fetch(t, location, settings), settings).load()
        validate_input(data, settings)
        return data.assign_attrs(module.ATTRS)

    return at
