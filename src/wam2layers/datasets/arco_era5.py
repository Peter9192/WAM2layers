# /// script
# requires-python = ">=3.12"
# dependencies = ["wam2layers[arco]"]
#
# [tool.uv.sources]  # as long as this is not in a release of wam2layers
# wam2layers = { path = "../../..", editable = true }
# ///
"""Prepare ARCO-ERA5 (ERA5 in the cloud, on 37 pressure levels) for WAM2layers.

uv run src/wam2layers/datasets/arco_era5.py 2021-07-01 2021-07-14 \
    --preprocessed-data-folder wam_input
"""

import logging
from pathlib import Path
from typing import Literal

import cyclopts
import numpy as np
import pandas as pd
import xarray as xr

from wam2layers import preprocessing as wamprep
from wam2layers.downloading import log_download, read_downloads, save
from wam2layers.provenance import add_dates, describe_step, join_history
from wam2layers.utils.grid import ensure_longitude_range, select_domain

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
INTERVAL = pd.Timedelta("1h")  # between two times in the data
FILE = "ARCO-ERA5_%Y-%m-%dT%H.nc"
BOUNDARY = 0.72878581, 7438.803223  # between the layers: factor of surface pressure, Pa
CREDIT = {
    "source": "ARCO-ERA5, https://github.com/google-research/arco-era5",
    "references": (
        "ARCO-ERA5: Carver, Robert W, and Merose, Alex. (2023): ARCO-ERA5: An Analysis-Ready "
        "Cloud-Optimized Reanalysis Dataset. 22nd Conf. on AI for Env. Science, Denver, CO, "
        "Amer. Meteo. Soc, 4A.1, "
        "https://ams.confex.com/ams/103ANNUAL/meetingapp.cgi/Paper/415842. "
        "ERA5: https://doi.org/10.1002/qj.3803, {accessed}"
    ),
    "license": (
        "Copernicus licence, https://cds.climate.copernicus.eu/api/v2/terms/static/"
        "licence-to-use-copernicus-products.pdf"
    ),
    "acknowledgement": (
        "The results contain modified Copernicus Climate Change Service information {year}. "
        "Neither the European Commission nor ECMWF is responsible for any use that may be made "
        "of the Copernicus information or data it contains."
    ),
}


def download(start, end, box, folder):
    """Download ERA5 on pressure levels from the cloud of Google, with a file for each hour.

    You don't need an account. Every hour takes about 15 seconds, also for a small box, because
    the files in the cloud have the whole world. Files that are there already are skipped.

    Args:
        start, end: first and last time, such as 2021-07-01 and 2021-07-15
        box: west, south, east and north
        folder: where to put the files
    """
    settings = dict(locals())
    times = pd.date_range(start, end, freq=INTERVAL)
    times = [time for time in times if not Path(folder, f"{time:{FILE}}").exists()]
    if not times:
        return
    log_download(folder, "arco_era5.download", **settings)
    arco = xr.open_zarr(URL, chunks=None, storage_options={"token": "anon"})
    arco = select_domain(ensure_longitude_range(arco[list(NAMES)]), box)
    for time in times:
        save(arco.sel(time=[time]).load(), Path(folder, f"{time:{FILE}}"))


def read(arco, time, levels, clouds=True):
    """Return one time on the original levels, with our names and units."""
    selection = {"level": levels} if levels else {}
    names = {old: new for old, new in NAMES.items() if clouds or new != "tcw"}
    on_levels = arco[list(names)].rename(names).sel(selection).sel(time=[time]).load()
    on_levels["level"] = on_levels.level.astype("float32") * 100  # hPa to Pa

    # Rain and evaporation are totals over the hour before, in m. Evaporation is negative;
    # positive values are dew, which we add to the rain. Now both are positive, in kg m-2 s-1
    seconds = INTERVAL.total_seconds()
    on_levels["precip"] = (
        1000 * (on_levels.tp.clip(min=0) + on_levels.e.clip(min=0)) / seconds
    )
    on_levels["evap"] = 1000 * -on_levels.e.clip(max=0) / seconds

    # The surface has the dew point [K] instead of the humidity: Teten's formula, as in the IFS
    celsius = on_levels.d2m - 273.15
    vapour = 611.21 * np.exp(17.502 * celsius / (celsius + 240.96))  # Pa
    ratio = 287.0597 / 461.5250  # gas constants of dry air and water vapour
    on_levels["q_surface"] = (
        ratio * vapour / (on_levels.sp - (1 - ratio) * vapour)
    )  # kg kg-1
    return on_levels


def integrate(on_levels, boundary):
    """Return the water in two layers, and its transport with the wind, at each time."""
    factor, offset = boundary
    surface = {
        "u": on_levels.u10,
        "v": on_levels.v10,
        "q": on_levels.q_surface,
        "p": on_levels.sp,
    }
    layers = wamprep.points_to_layers(
        on_levels[["u", "v", "q"]], xr.Dataset(surface), factor * on_levels.sp + offset
    )

    if "tcw" in on_levels:
        # Liquid water and ice are not in the humidity. Add them in proportion to the vapour
        layers = layers * (on_levels.tcw / layers.s.sum("layer"))
    return layers.assign(precip=on_levels.precip, evap=on_levels.evap)


def average_transport(layers):
    """Replace fx and fy by their average between two times.

    The wind is known at the start and end of each interval, so the mean of those is an
    estimate. The first time has no start: NaN. Rain and evaporation are already averages.
    """
    fx = (layers.fx + layers.fx.shift(time=1)) / 2
    fy = (layers.fy + layers.fy.shift(time=1)) / 2
    return layers.assign(fx=fx, fy=fy)


def preprocess(start, end, box, folder, *, clouds=True, boundary=BOUNDARY):
    """Return the water in two layers and everything that moves it, as input for the tracking.

    Args:
        start, end: first and last time, such as 2021-07-01 and 2021-07-15T06:00. Only a date
            is the start of that day
        box: west, south, east and north. Or None, for everything in the files
        folder: with the files of `download`
        clouds: also count liquid water and ice
        boundary: between the layers, as a factor of the surface pressure, plus an offset in Pa
    """
    settings = dict(locals())
    hours = []
    for time in pd.date_range(start, end, freq=INTERVAL):
        hour = select_domain(xr.open_dataset(Path(folder, f"{time:{FILE}}")), box)
        hours.append(integrate(read(hour, time, None, clouds), boundary))

    layers = average_transport(xr.concat(hours, "time"))
    wam_input = wamprep.close_balance(layers)
    downloads = read_downloads(folder)
    history = join_history(downloads, describe_step("arco_era5.preprocess", **settings))
    wam_input = wamprep.apply_conventions(
        wam_input,
        title="ARCO-ERA5 data",
        credit=add_dates(CREDIT, downloads),
        history=history,
    )
    wamprep.check_input(wam_input, box)
    return wam_input


def preprocess_arco_era5(
    preprocess_start_date: str,
    preprocess_end_date: str,
    *,
    preprocessed_data_folder: Path,
    levels: list[int] | Literal["All"] = "All",
    pressure_boundary_factor: float = 0.72878581,
    pressure_boundary_offset: float = 7438.803223,
    clouds: bool = True,
    input_frequency: str = "1h",
    parallel_preprocess: bool = False,
    parallel_processes: int | None = None,
):
    """Prepare ERA5 data from the cloud of Google, for the whole globe. No need to download.

    Args:
        preprocess_start_date: First time, such as 2021-07-01.
        preprocess_end_date: Last time, such as 2021-07-14 or 2021-07-14T06:00.
        preprocessed_data_folder: Folder for the results. It is created if it doesn't exist.
        levels: Pressures in hPa. All uses every level.
        pressure_boundary_factor: The boundary between the layers is at this factor times the
            surface pressure, plus the offset.
        pressure_boundary_offset: See the factor, in Pa.
        clouds: Also count liquid water and ice, that are not in the humidity.
        input_frequency: This data is hourly.
        parallel_preprocess: Prepare several days at once.
        parallel_processes: How many days at once. By default, the number of processors.
    """
    settings = dict(locals())
    wamprep.check_period(
        preprocess_start_date, preprocess_end_date, input_frequency, INTERVAL
    )
    if parallel_preprocess:  # call this function for each day, several at once
        return wamprep.run_in_parallel(preprocess_arco_era5, **settings)

    start, end = preprocess_start_date, preprocess_end_date
    levels = None if levels == "All" else levels
    boundary = pressure_boundary_factor, pressure_boundary_offset

    history = describe_step("preprocess_arco_era5", **settings)
    credit = add_dates(CREDIT, downloads=history)  # we read it now
    arco = xr.open_zarr(URL, chunks=None, storage_options={"token": "anon"})
    times = arco.time.sel(time=slice(start, end)).to_index()
    before = integrate(read(arco, times[0] - INTERVAL, levels, clouds), boundary)

    for hours in times.groupby(times.date).values():
        results = []
        for time in hours:  # one by one, because a whole day doesn't fit in memory
            after = integrate(read(arco, time, levels, clouds), boundary)
            layers = average_transport(xr.concat([before, after], "time"))
            results.append(wamprep.close_balance(layers).sel(time=[time]))
            before = after

        wam_input = xr.concat(results, "time")
        wam_input = wamprep.apply_conventions(
            wam_input, title="ARCO-ERA5 data", credit=credit, history=history
        )
        wamprep.check_input(wam_input)
        wamprep.log_balance(wam_input)
        wamprep.write_day(wam_input, preprocessed_data_folder)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cyclopts.run(preprocess_arco_era5)
