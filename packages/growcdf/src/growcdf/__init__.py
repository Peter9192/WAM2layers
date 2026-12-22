"""Append xarray datasets to a netCDF file, along an unlimited dimension."""

from growcdf.writer import AppendError, Writer, append

__all__ = ["AppendError", "Writer", "append"]
