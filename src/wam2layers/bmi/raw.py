"""Preprocessing: a component that integrates raw data, and one that writes the result."""

import logging

import pandas as pd
import xarray as xr

from wam2layers.bmi.component import Clock, Component, duration
from wam2layers.bmi.variables import FLUXES, STATES
from wam2layers.config import Config
from wam2layers.preprocessing.shared import integrate_layers
from wam2layers.preprocessing.utils import add_bounds
from wam2layers.preprocessing.xarray_append import append_to_netcdf
from wam2layers.reference.variables import PREPROCESSED_DATA_ATTRIBUTES
from wam2layers.tracking.io import input_path
from wam2layers.utils.calendar import cftime_from_iso

logger = logging.getLogger(__name__)

AT_END = {key: var for key, var in STATES.items() if key.endswith("_end")}


def _file_name(key: str) -> str:
    """Return the name in the preprocessed files."""
    return key.removesuffix("_end")


class _Preprocessing(Component):
    """Time in both components: each update is for the next moment with raw data.

    The first update is for the start date. So the clock starts one time step before it.
    """

    def setup_time(self, start_date, end_date, calendar, input_frequency):
        self.timestep = pd.Timedelta(input_frequency).total_seconds()
        length = duration(start_date, end_date, calendar, self.timestep)
        self.end_time = length + self.timestep
        self.start_date = cftime_from_iso(start_date, calendar)

    @property
    def date(self):
        return Clock(self.start_date, 1).date(self.time)


class RawData(_Preprocessing):
    """Gives raw data of a certain source, integrated over two layers."""

    name = "WAM2layers raw data"
    outputs = {**AT_END, **FLUXES}

    def setup(self, source, experiment, **period):
        self.setup_time(**period)
        self.source = source
        self.config = Config(**experiment)
        # We only know the grid after processing the first moment. Keep it for `step`.
        self.first = integrate_layers(self.date, source, self.config)
        self.allocate(self.first.longitude, self.first.latitude)

    def step(self):
        logger.info(self.date)
        ds, self.first = self.first, None
        if ds is None:
            ds = integrate_layers(self.date, self.source, self.config)
        for key in self.outputs:
            self.values[key][:] = ds[_file_name(key)]


class PreprocessedFiles(_Preprocessing):
    """Writes one file per day."""

    name = "WAM2layers preprocessed files"
    inputs = {**AT_END, **FLUXES}

    def setup(self, x, y, folder, attributes, **period):
        self.setup_time(**period)
        self.allocate(x, y)
        self.folder = folder
        self.attributes = attributes  # BMI has no way to ask the source for these
        self.current_path = None

    def step(self):
        coords = {
            "latitude": self.y.astype("float32"),
            "longitude": self.x.astype("float32"),
            "time": [self.date],
        }
        dims = ("time", "latitude", "longitude")
        fields = {
            _file_name(key): (dims, values[None].astype("float32"))
            for key, values in self.values.items()
        }
        ds = xr.Dataset(fields, coords=coords)

        path = input_path(self.date, self.folder)
        if path == self.current_path:
            append_to_netcdf(path, ds, expanding_dim="time")
            return

        self.current_path = path
        add_bounds(ds)
        for var, attributes in PREPROCESSED_DATA_ATTRIBUTES.items():
            ds[var].attrs.update(attributes)
        ds.attrs.update(self.attributes)
        encoding: dict = {var: {"zlib": True, "complevel": 8} for var in ds.data_vars}
        encoding["time"] = {"units": "seconds since 1900-01-01"}
        ds.to_netcdf(path, unlimited_dims=["time"], mode="w", encoding=encoding)
