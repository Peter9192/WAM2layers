"""Append xarray datasets to a netCDF file."""

import warnings
from pathlib import Path
from typing import Literal

import cftime
import netCDF4
import numpy as np
import xarray as xr
from xarray.backends.netCDF4_ import NETCDF4_PYTHON_LOCK

# The netCDF library can only do one thing at a time. This is the lock that xarray uses, so
# that files can be read with xarray in another thread while we're writing.
LOCK = NETCDF4_PYTHON_LOCK

# Attributes that say how the numbers in a file must be read
PACKING = "scale_factor", "add_offset", "_FillValue", "missing_value"
TIME = "units", "calendar"


class AppendError(ValueError):
    """The dataset doesn't fit in the file. The file has not been changed."""


def append(
    ds: xr.Dataset,
    path: str | Path,
    dim: str = "time",
    existing: Literal["raise", "skip", "replace"] = "raise",
    encoding: dict | None = None,
) -> None:
    """Add a dataset to the end of a netCDF file, or create the file if it isn't there.

    The file and the dataset must have the same variables on the same grid. Values are stored
    in the same way as those that are already in the file: same units, calendar and packing.

    Args:
        ds: dataset with at least one new step.
        path: the file to add it to.
        dim: dimension to extend. It needs a coordinate, with values that only increase.
        existing: what to do with steps that are in the file already: refuse the dataset,
            skip these steps, or replace them with the new ones. With "skip" or "replace", a
            job that stopped halfway can simply be started again.
        encoding: how to store the variables, as in `Dataset.to_netcdf`. Only used for a new
            file.
    """
    with Writer(path, dim, existing, encoding) as writer:
        writer.append(ds)


class Writer:
    """Append many times to the same file, without opening it again each time.

        with Writer("output.nc") as output:
            for ...:
                output.append(ds)

    Everything is on disk after each call of `append`. See the function `append` for the
    arguments.
    """

    def __init__(self, path, dim="time", existing="raise", encoding=None):
        if existing not in ("raise", "skip", "replace"):
            raise ValueError(f"existing should be raise, skip or replace, not {existing!r}.")
        self.path = Path(path)
        self.dim = dim
        self.existing = existing
        self.encoding = encoding or {}
        self._file = None

    def __enter__(self) -> "Writer":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> None:
        if self._file is not None:
            with LOCK:
                self._file.close()
            self._file = None

    def append(self, ds: xr.Dataset) -> None:
        """Add a dataset to the file."""
        self._check_steps(ds)
        if self._file is None and not self.path.exists():
            self._create(ds)
            return

        ds = ds.load()  # before we take the lock, because reading may need it too
        with LOCK:
            if self._file is None:
                self._file = netCDF4.Dataset(self.path, "a")
                self._file.set_auto_maskandscale(False)
                self._check_file(ds)
            self._check_variables(ds)
            ds, positions = self._find_positions(ds)
            time = self._file[self.dim]
            encoded = {
                name: _encode(ds[name], self._file[name], time)
                for name in ds.variables
                if self.dim in ds[name].dims
            }
            # The coordinate goes last: a step without it doesn't count, and the next
            # attempt writes over it.
            for name in sorted(encoded, key=lambda name: name == self.dim):
                where = [slice(None)] * ds[name].ndim
                where[ds[name].dims.index(self.dim)] = positions
                if len(positions):
                    self._file[name][tuple(where)] = encoded[name]
            self._file.sync()

    def _create(self, ds):
        encoding = {name: dict(options) for name, options in self.encoding.items()}
        if _is_time(ds[self.dim]) and not {"units", "dtype"} & {
            *encoding.get(self.dim, {}),
            *ds[self.dim].encoding,
        }:
            # xarray's choice depends on the first steps. That could be whole days, and then
            # there is no way to store 06:00.
            encoding.setdefault(self.dim, {})["units"] = "seconds since 1970-01-01"
        ds.to_netcdf(self.path, unlimited_dims=[self.dim], encoding=encoding)

    def _check_steps(self, ds):
        if self.dim not in ds.coords or ds[self.dim].dims != (self.dim,):
            raise AppendError(f"The dataset has no coordinate {self.dim!r}.")
        if not ds.indexes[self.dim].is_monotonic_increasing or not ds.indexes[self.dim].is_unique:
            raise AppendError(f"The values of {self.dim!r} should increase.")

    def _check_file(self, ds):
        """Compare what can't change after the first time that we write to the file."""
        if self.dim not in self._file.dimensions:
            raise AppendError(f"{self.path} has no dimension {self.dim!r}.")
        if not self._file.dimensions[self.dim].isunlimited():
            raise AppendError(f"The size of dimension {self.dim!r} in {self.path} is fixed.")

    def _check_variables(self, ds):
        growing = {n for n, v in self._file.variables.items() if self.dim in v.dimensions}
        new = {name for name in ds.variables if self.dim in ds[name].dims}
        if growing != new:
            raise AppendError(
                f"{self.path} and the dataset have different variables along {self.dim!r}: "
                f"only in the file {sorted(growing - new)}, only in the dataset "
                f"{sorted(new - growing)}."
            )
        for name in new:
            stored = self._file[name]
            if stored.dimensions != ds[name].dims:
                raise AppendError(
                    f"Dimensions of {name!r} are {stored.dimensions} in the file and "
                    f"{ds[name].dims} in the dataset."
                )
        for name, size in ds.sizes.items():
            if name != self.dim and len(self._file.dimensions[name]) != size:
                raise AppendError(
                    f"Size of {name!r} is {len(self._file.dimensions[name])} in the file and "
                    f"{size} in the dataset."
                )
        for name, coordinate in ds.coords.items():
            if self.dim in coordinate.dims or name not in self._file.variables:
                continue
            stored = self._file[name]
            if not np.array_equal(stored[...], _encode(coordinate, stored, stored)):
                raise AppendError(f"The values of {name!r} are different from those in the file.")

    def _find_positions(self, ds) -> tuple[xr.Dataset, np.ndarray]:
        """Find out where each step goes, and leave out steps that should be skipped."""
        variable = self._file[self.dim]
        stored = variable[:]
        fill = getattr(variable, "_FillValue", netCDF4.default_fillvals.get(stored.dtype.str[1:]))
        complete = (stored != fill) & (stored == stored)  # the last part is for NaN
        n = len(stored) if complete.all() else int(np.argmin(complete))
        stored = stored[:n]

        new = _encode(ds[self.dim], variable, variable)
        positions = np.searchsorted(stored, new)
        known = np.isin(new, stored)
        if known.any() and self.existing == "raise":
            raise AppendError(
                f"{self.path} already has {self.dim} = {ds[self.dim].values[known][0]}. "
                'Use existing="skip" or existing="replace" if that is fine.'
            )
        if np.any(~known & (positions < n)):
            raise AppendError(
                f"{self.dim} = {ds[self.dim].values[~known][0]} comes before the last step in "
                f"{self.path}. Steps can be added at the end only."
            )
        positions[~known] = n + np.arange(np.sum(~known))
        if self.existing == "skip":
            return ds.isel({self.dim: ~known}), positions[~known]
        return ds, positions


def _is_time(data: xr.DataArray) -> bool:
    if data.dtype == object and data.size:
        return isinstance(data.values.flat[0], cftime.datetime)
    return data.dtype.kind == "M"


def _encode(data: xr.DataArray, stored: netCDF4.Variable, time: netCDF4.Variable) -> np.ndarray:
    """Convert values to the numbers that represent them in the file."""
    name = data.name
    packing = {key: stored.getncattr(key) for key in PACKING if key in stored.ncattrs()}
    if stored.dtype is not str:
        packing["dtype"] = stored.dtype
    if _is_time(data):
        # Bounds don't have units of their own, but use those of the coordinate
        source = stored if "units" in stored.ncattrs() else time
        packing |= {key: source.getncattr(key) for key in TIME if key in source.ncattrs()}
    elif data.dtype.kind == "m":
        packing["units"] = stored.units

    if data.dtype.kind == "f" and np.issubdtype(stored.dtype, np.integer):
        _check_packing(data, stored.dtype, packing)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # what xarray warns about is an error below
        encoded = xr.conventions.encode_cf_variable(
            xr.Variable(data.dims, data.values, None, packing)
        )
    if _is_time(data):
        # If the times don't fit in the units, xarray chooses another unit or type. The file
        # won't change with it, so read the numbers like the file will be read.
        encoded = encoded.astype(stored.dtype)
        encoded.attrs = {key: packing[key] for key in TIME if key in packing}
        decoded = xr.conventions.decode_cf_variable(
            name, encoded, decode_times=xr.coders.CFDatetimeCoder(use_cftime=data.dtype == object)
        )
        if not np.array_equal(decoded.values, data.values):
            raise AppendError(
                f"The file stores {name!r} as {stored.dtype} in {packing['units']!r}, and that "
                f"can't represent all of {data.values.ravel()}."
            )
    return encoded.values


def _check_packing(data: xr.DataArray, dtype: np.dtype, packing: dict) -> None:
    """Refuse values that would silently turn into something else when stored as integers."""
    if "_FillValue" not in packing and "missing_value" not in packing and data.isnull().any():
        raise AppendError(f"{data.name!r} has missing values, but the file can't store those.")
    numbers = (data - packing.get("add_offset", 0)) / packing.get("scale_factor", 1)
    lowest, highest = float(numbers.min()), float(numbers.max())
    limits = np.iinfo(dtype)
    if round(lowest) < limits.min or round(highest) > limits.max:
        raise AppendError(
            f"Values of {data.name!r} are outside the range that the file can store as {dtype}."
        )
