"""General preprocessing routine."""

from typing import Literal

import xarray as xr

from wam2layers.config import Config
from wam2layers.preprocessing import arco, cmip, era5, logger
from wam2layers.preprocessing.input_validation import validate_input
from wam2layers.preprocessing.pressure_levels import (
    extend_pressurelevels,
    interp_dp_midpoints,
    mask_below_surface_data,
)
from wam2layers.utils.calendar import CfDateTime


def get_input_data(
    datetime: CfDateTime,
    config: Config,
    data_source: Literal["ERA5", "CMIP"] = "ERA5",
) -> tuple[xr.Dataset, dict[str, str]]:
    """Retrieve input data from a specified source (e.g. ERA5, CMIP6).

    This will load the xr.Dataset required for the preprocessing routines.
        This dataset has the following coordinates: latitude, longitude, level.
            Note that for pressure level data, the level coordinates should be the air
            pressure (Pa). For model level data these are integers, counting down
            towards the surface.
        It has the following variables:
            q: Specific humidity at pressure levels (kg/kg)
            u: Eastward horizontal wind speed at pressure levels (m/s)
            v: Northward horizontal wind speed at pressure levels (m/s)
            ps: Air pressure at the surface (Pa)
            twc (optional): Total column water content (kg/m2)
        If the data uses model layers, this dataset has the variable:
            dp: Pressure difference over each model layer (Pa).
        If the data uses pressure layers, the dataset will have the following additional
        variables:
            qs: Specific humidity at the surface (kg/kg)
            us: Eastward horizontal wind speed at the surface (m/s)
            vs: Northward horizontal wind speed at the surface (m/s)

    Args:
        datetime: Which day of data should be loaded
        config: WAM2layers configuration
        data_source (optional): Which source to use. Defaults to "ERA5".

    Returns:
        Prepared input data
        Attributes corresponding to the input data source
    """
    if data_source == "ERA5":
        data, input_data_attrs = era5.get_input_data(datetime, config)
    elif data_source == "CMIP":
        data = cmip.get_input_data(datetime, config)
        data.load()
        input_data_attrs = {}
    elif data_source == "ARCO":
        data, input_data_attrs = arco.get_input_data(datetime, config)
    else:
        msg = "Only the ERA5 input data loader has been implemented."
        raise NotImplementedError(msg)

    validate_input(data, config)
    return data, input_data_attrs


def integrate_layers(
    datetime: CfDateTime, data_source: Literal["ERA5", "CMIP", "ARCO"], config: Config
) -> xr.Dataset:
    """Return the moisture and its transport in two layers, for one moment.

    Args:
        datetime: Which moment has to be extracted.
        data_source: The name of the data source
        config: The WAM2layers configuration
    """
    input_data, _ = get_input_data(datetime, config, data_source)
    surface_data = input_data.drop_dims("level")
    level_data = input_data.drop_vars(surface_data.data_vars)

    if config.level_type == "pressure_levels":
        level_data, pb = extend_pressurelevels(level_data, surface_data, config)
        level_data, dp = interp_dp_midpoints(level_data)
        level_data = mask_below_surface_data(level_data, surface_data["ps"])
    else:
        dp = level_data["dp"]

    # Calculate column water vapour
    g = 9.80665  # gravitational acceleration [m/s2]
    cwv = level_data["q"] * dp / g  # (kg/m2)

    if "tcw" in surface_data:
        # Calculate column water instead of column water vapour
        correction = surface_data["tcw"] / cwv.sum(dim="level")
        cw = correction * cwv  # column water (kg/m2)
        if datetime.hour == 0:
            logger.info(
                "Total column water correction:\n"
                "    ratio total column water / computed integrated water vapour\n"
                f"    mean over grid for this timestep {correction.mean().item():.4f}"
            )
    else:  # Fluxes will be calculated based on the column water vapour
        cw = cwv

    # Integrate fluxes and states to upper and lower layer
    if config.level_type == "model_levels":
        lower_layer = dp["level"] > config.level_layer_boundary
        upper_layer = ~lower_layer

    if config.level_type == "pressure_levels":
        upper_layer = level_data["p"] < pb.broadcast_like(level_data["p"])
        lower_layer = ~upper_layer

    # Vertically integrate state over two layers
    s_lower = cw.where(lower_layer).sum(dim="level")
    s_upper = cw.where(upper_layer).sum(dim="level")

    # Determine the fluxes
    fx = level_data["u"] * cw  # eastward atmospheric moisture flux (kg m-1 s-1)
    fy = level_data["v"] * cw  # northward atmospheric moisture flux (kg m-1 s-1)

    # Vertically integrate fluxes over two layers
    fx_lower = fx.where(lower_layer).sum(dim="level")  # kg m-1 s-1
    fy_lower = fy.where(lower_layer).sum(dim="level")  # kg m-1 s-1
    fx_upper = fx.where(upper_layer).sum(dim="level")  # kg m-1 s-1
    fy_upper = fy.where(upper_layer).sum(dim="level")  # kg m-1 s-1

    # Combine everything into one dataset
    ds = xr.Dataset(
        {
            "fx_upper": fx_upper,
            "fy_upper": fy_upper,
            "fx_lower": fx_lower,
            "fy_lower": fy_lower,
            "s_upper": s_upper,
            "s_lower": s_lower,
            "evap": surface_data["evap"],
            "precip": surface_data["precip"],
        }
    ).astype("float32")
    return shift_longitude(ds)


def shift_longitude(ds: xr.Dataset) -> xr.Dataset:
    """Return dataset with longitude shifted to ISO 6709 standard."""
    if (ds["longitude"].to_numpy() > 180).any() or (
        ds["longitude"].to_numpy() < 0
    ).any():
        logger.info("Shifting longitude values to a range of -180 to 180 degrees.")
        ds.coords["longitude"] = (ds.coords["longitude"] + 180) % 360 - 180
        return ds.sortby(ds.longitude)
    return ds
