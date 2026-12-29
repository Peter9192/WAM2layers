"""Preprocessing input data validation."""

import logging
from typing import Literal

import numpy as np
import xarray as xr

from wam2layers.preprocessing import logger
from wam2layers.preprocessing.utils import log_once
from wam2layers.utils.grid import in_one_piece

LevelType = Literal["model_levels", "pressure_levels"]


class ValidationError(Exception): ...


def check_input(data: xr.Dataset, level_type: LevelType) -> xr.Dataset:
    """Stop if something is missing in the input. Return it with the region in one piece."""
    validate_input(data, level_type)
    joined = in_one_piece(data)
    if joined is not data:
        log_once(
            logger,
            "The region is split in two in the input, for example at the antimeridian. "
            "Putting it in one piece to calculate the transport.",
            level=logging.WARNING,
        )
    return joined


def validate_input(data: xr.Dataset, level_type: LevelType) -> None:
    validate_dims(data)
    validate_vars(data, level_type)
    validate_longitude(data)
    check_nans(
        data
    )  # note: needs to load all data in memory... move to pre-output writing


def validate_dims(data: xr.Dataset) -> None:
    expected_dims = ["latitude", "longitude", "level"]
    for dim in expected_dims:
        if dim not in data.dims:
            msg = (
                f"Dimension '{dim}' is missing from the input data.\n"
                f" Dims present in data: {data.dims}."
            )
            raise ValidationError(msg)


def validate_vars(data: xr.Dataset, level_type: LevelType) -> None:
    expected_level_vars = ["q", "u", "v"]
    expected_surface_vars = ["ps", "precip", "evap"]
    if level_type == "pressure_levels":
        expected_surface_vars.extend(["qs", "us", "vs"])
    if level_type == "model_levels":
        expected_level_vars.extend(["dp"])

    # Check if the variables are present
    for var in expected_level_vars + expected_surface_vars:
        if var not in data.data_vars:
            msg = (
                f"Variable '{var}' is missing from the input data.\n"
                f" Variables present in data: {data.data_vars}."
            )
            raise ValidationError(msg)

    # Make sure surface variables have correct dims
    for var in expected_surface_vars:
        if set(data[var].dims) != {"latitude", "longitude"}:
            msg = (
                "Surface variables should only have the dimensions latitude, "
                "longitude.\n"
                f" Var {var} has dimensions: {data[var].dims}."
            )
            raise ValidationError(msg)

    for var in expected_level_vars:
        if set(data[var].dims) != {"level", "latitude", "longitude"}:
            msg = (
                "Pressure/model Level variables should have the dimensions level, "
                "latitude, longitude.\n"
                f" Var {var} has dimensions: {data[var].dims}."
            )
            raise ValidationError(msg)


def validate_longitude(data: xr.Dataset) -> None:
    """A region has one gap at most: the part of the world that isn't in it."""
    longitude = data["longitude"].values
    steps = np.diff(longitude, append=longitude[0] + 360)
    if (steps > 1.5 * steps.min()).sum() > 1:
        msg = (
            "There are missing columns in the input data, so the transport is unknown."
        )
        raise ValidationError(msg)


def check_nans(data: xr.Dataset):
    for var in data.data_vars:
        nans = data[var].isnull()
        if nans.any():
            msg = f"{np.sum(nans)} NaN values found in variable '{var}'"
            raise ValidationError(msg)
