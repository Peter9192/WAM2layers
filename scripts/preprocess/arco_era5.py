# /// script
# requires-python = ">=3.12"
# dependencies = ["netcdf4", "numpy", "pandas", "xarray", "gcsfs", "zarr"]
# ///
"""Prepare ARCO-ERA5 for WAM2layers: ERA5 in the cloud, on 37 pressure levels.

uv run arco_era5.py 2021-07-01 2021-07-14 --output wam_input
"""

import argparse

import numpy as np
import pandas as pd
import xarray as xr
from blocks import check_layers, close_balance, points_to_layers, write_day

URL = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
NAMES = {
    "u_component_of_wind": "u",
    "v_component_of_wind": "v",
    "specific_humidity": "q",
    "10m_u_component_of_wind": "u10",
    "10m_v_component_of_wind": "v10",
    "surface_pressure": "sp",
    "2m_dewpoint_temperature": "d2m",
    "total_column_water": "tcw",
    "total_precipitation": "tp",
    "evaporation": "e",
}
# The boundary between the layers is at this factor times the surface pressure, plus an offset [Pa]
BOUNDARY_FACTOR, BOUNDARY_OFFSET = 0.72878581, 7438.803223
SECONDS = 3600  # between two times


def read(arco, time):
    """Return one time on the original levels, with our names and units."""
    levels = arco[list(NAMES)].rename(NAMES).sel(time=[time]).load()
    levels["level"] = levels.level.astype("float32") * 100  # hPa to Pa

    # Rain and evaporation are totals over the hour before, in m. Evaporation is negative;
    # positive values are dew, which we add to the rain. Now both are positive, in kg m-2 s-1
    levels["precip"] = 1000 * (levels.tp.clip(min=0) + levels.e.clip(min=0)) / SECONDS
    levels["evap"] = 1000 * -levels.e.clip(max=0) / SECONDS

    # The surface has the dew point [K] instead of the humidity: Teten's formula, as in the IFS
    celsius = levels.d2m - 273.15
    vapour = 611.21 * np.exp(17.502 * celsius / (celsius + 240.96))  # Pa
    ratio = 287.0597 / 461.5250  # gas constants of dry air and water vapour
    levels["q_surface"] = ratio * vapour / (levels.sp - (1 - ratio) * vapour)  # kg kg-1
    return levels


def integrate(levels):
    """Return the water in two layers, and its transport with the wind, at each time."""
    surface = {"u": levels.u10, "v": levels.v10, "q": levels.q_surface, "p": levels.sp}
    boundary = BOUNDARY_FACTOR * levels.sp + BOUNDARY_OFFSET
    layers = points_to_layers(levels[["u", "v", "q"]], xr.Dataset(surface), boundary)

    # Liquid water and ice are not in the humidity. Add them in proportion to the water vapour
    if "tcw" in levels:
        layers = layers * (levels.tcw / layers.s.sum("layer"))
    return layers.assign(precip=levels.precip, evap=levels.evap)


def average_transport(layers):
    """Replace fx and fy by their average between two times.

    The wind is known at the start and end of each interval, so the mean of those is an
    estimate. The first time has no start: NaN. Rain and evaporation are already averages.
    """
    fx = (layers.fx + layers.fx.shift(time=1)) / 2
    fy = (layers.fy + layers.fy.shift(time=1)) / 2
    return layers.assign(fx=fx, fy=fy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", help="first day, such as 2021-07-01")
    parser.add_argument("end", help="last day, such as 2021-07-14")
    parser.add_argument("--url", default=URL)
    parser.add_argument("--output", default="wam_input")
    args = parser.parse_args()

    arco = xr.open_zarr(args.url, chunks=None, storage_options={"token": "anon"})
    hour = pd.Timedelta("1h")
    before = integrate(read(arco, pd.Timestamp(args.start) - hour))

    for day in pd.date_range(args.start, args.end):
        hours = []
        # Hour by hour, because a whole day doesn't fit in memory
        for time in pd.date_range(day, periods=24, freq=hour):
            after = integrate(read(arco, time))
            layers = xr.concat([before, after], "time")
            check_layers(layers)
            layers = average_transport(layers)
            hours.append(close_balance(layers).sel(time=[time]))
            before = after
        write_day(xr.concat(hours, "time"), args.output, title="ARCO-ERA5")
