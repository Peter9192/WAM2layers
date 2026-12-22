"""Atmosphere data: a dataset such as ERA5, on its own levels, at any input time.

Make it with one of these functions, not with AtmosphereData itself:

    atmosphere = open_folder("ERA5/ERA5_{year}-{month:02d}-{day:02d}{levtype}_{variable}.nc", settings)
    atmosphere = open_url("gs://gcp-public-data-arco-era5/...", settings)
    atmosphere = from_config(config)  # where config.raw_data says
    download("10.4121/f9572240-f179-4338-9e1b-82c5598529e2.v1", "example-input-eiffel")

    atmosphere.at(time)  # q, u, v at each level, with the pressure at its top and bottom

Each dataset is a module with two functions and a dict:

    fetch(time, location, settings) -> xr.Dataset
        the variables at one time, as they are stored: where and how
    fix(native, settings) -> xr.Dataset
        the variables that preprocessing takes: what the numbers mean, and anything
        the dataset needs to be right (see checks.py for what fix gives)
    ATTRS
        global attributes for the forcing data made from it

Supporting a new dataset means writing such a module, and adding it to DATASETS. The
functions in utils.py help with what several datasets need, such as the layers of air
around pressure levels.
"""

from pathlib import Path

import xarray as xr

from wam2layers import stores
from wam2layers.atmosphere import arco_era5, cmip6, era5, ukesm
from wam2layers.atmosphere.checks import check
from wam2layers.config import Config, RawDataSettings
from wam2layers.utils.calendar import CfDateTime

DATASETS = {"era5": era5, "arco-era5": arco_era5, "cmip6": cmip6, "ukesm": ukesm}


class AtmosphereData:
    """A dataset, such as ERA5, on its own levels, fetched and fixed when asked for.

    Arguments:
        location: where the files are, such as a file name pattern or a URL
        settings: the settings in raw_data of the config, with the dataset
    """

    def __init__(self, location: str | None, settings: RawDataSettings):
        self.location, self.settings = location, settings
        self.dataset = DATASETS[settings.dataset]

    def at(self, t: CfDateTime) -> xr.Dataset:
        """The data at one of the input times, with the variables that check takes."""
        native = self.dataset.fetch(t, self.location, self.settings)
        data = self.dataset.fix(native, self.settings).load()
        check(data)
        return data.assign_attrs(self.dataset.ATTRS)

    def __repr__(self):
        return f"AtmosphereData({self.settings.dataset} from {self.location})"


def open_folder(location: str | Path, settings: RawDataSettings) -> AtmosphereData:
    """The atmosphere data in a folder, as a file name pattern that the dataset knows."""
    return AtmosphereData(str(location), settings)


def open_url(url: str | None, settings: RawDataSettings) -> AtmosphereData:
    """The atmosphere data on a server; some datasets have a default URL."""
    return AtmosphereData(url, settings)


def from_config(config: Config) -> AtmosphereData:
    """The atmosphere data that raw_data in the config says."""
    return AtmosphereData(config.raw_data.location, config.raw_data)


def download(doi: str, folder: str | Path) -> None:
    """Copy a dataset from 4TU to a new folder, such as an example case."""
    stores.download_from_doi(doi, folder)
