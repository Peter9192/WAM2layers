import importlib
import logging
import warnings
from pathlib import Path

import cmocean
import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr

from wam2layers.config import Config
from wam2layers.io import FILE, load_region, open_input, output_path, select_domain
from wam2layers.utils.calendar import round_cftime

logger = logging.getLogger(__name__)


MISSING_CARTOPY_MSG = (
    "Cartopy is not available, plots may look different than expected.\n"
    "To install the optional visualization packages do `pip install wam2layers[viz]`."
)


def package_available(package_name: str) -> bool:
    """Return true if the specified package installed in the python kernel."""
    return importlib.util.find_spec(package_name) is not None


def get_grid(config: Config):
    """Return the latitudes and longitudes in the tracking domain."""
    files = f"{config.preprocessed_data_folder}/{FILE}"
    ds = open_input(files, config.tracking_start_date)
    return select_domain(ds, config.tracking_domain)[["latitude", "longitude"]]


def get_centre(config: Config) -> float:
    """Return the longitude at the centre of the map.

    That is 0, unless the region that we track crosses the antimeridian: then the map would
    be cut in two.
    """
    west, east = get_grid(config)["longitude"].values[[0, -1]]
    return 0 if west < east else (west + east + 360) / 2


def get_projection(centre: float = 0):
    """Get the cartopy 'plate carree' projection if available, else return None"""
    if package_available("cartopy"):
        import cartopy.crs

        return cartopy.crs.PlateCarree(central_longitude=centre)
    else:
        warnings.warn(MISSING_CARTOPY_MSG, UserWarning, stacklevel=1)
        return None


def to_map(data: xr.DataArray, centre: float) -> xr.DataArray:
    """Give longitude relative to the centre of the map, as cartopy needs it."""
    if centre == 0:
        return data
    return data.assign_coords(longitude=(data.longitude - centre + 180) % 360 - 180)


def get_region(config: Config, times) -> xr.DataArray:
    """Load the tagging region. If it moves, select the region at the given times."""
    region = load_region(config.tagging_region, get_grid(config))
    if "time" in region.dims:
        region = region.convert_calendar(times[0].calendar, use_cftime=True)
        region = region.reindex(time=times, method="nearest")
    return region


def polish(ax, region):
    if package_available("cartopy"):
        import cartopy.feature

        ax.add_feature(cartopy.feature.COASTLINE, linewidth=0.8)
        ax.add_feature(cartopy.feature.BORDERS, linestyle="-", linewidth=0.2)
    else:
        warnings.warn(MISSING_CARTOPY_MSG, UserWarning, stacklevel=1)
    ax.set_xlim(region.longitude.min(), region.longitude.max())
    ax.set_ylim(region.latitude.min(), region.latitude.max())


def _plot_input(config: Config, ax):
    """
    Return subplot with input.
    backtrack = precipitation
    forwardtrack = evaporation
    """
    start = config.tagging_start_date
    end = config.tagging_end_date
    first_day = round_cftime(start, "1D", "floor")
    days = xr.date_range(first_day, end, freq="1D", use_cftime=True)
    ds = xr.open_mfdataset(
        [
            f"{config.preprocessed_data_folder}/{FILE}".format(date=str(day)[:10])
            for day in days
        ],
        combine="nested",
        concat_dim="time",
        decode_times=xr.coders.CFDatetimeCoder(use_cftime=True),
    )
    ds = select_domain(ds, config.tracking_domain)
    if config.tracking_direction == "backward":
        subset = ds.precip.sel(time=slice(start, end))
    else:
        subset = ds.evap.sel(time=slice(start, end))

    region = get_region(config, subset.time.values)

    # TODO: check if backtrack files or forwardtrack files were in output
    seconds = pd.Timedelta(config.input_frequency).total_seconds()
    input = (subset * region * seconds).sum("time").compute()

    # Make figure
    centre = get_centre(config)
    input = to_map(input, centre)
    region = to_map(region, centre)
    input.plot(ax=ax, cmap=cmocean.cm.rain, cbar_kwargs=dict(fraction=0.05, shrink=0.5))
    ax.set_title("Cumulative input during tagging [mm]", loc="left")
    polish(ax, region.where(region > 0, drop=True))


def _plot_output(config: Config, ax):
    """
    Return subplot with tracked moisture
    forwardtrack = precipitation
    backtrack = evaporation
    """
    dates = xr.cftime_range(
        start=config.tracking_start_date,
        end=config.tracking_end_date,
        freq=config.output_frequency,
        inclusive="left",
    )

    # Files are named after the last time that was calculated. That is the start of
    # each period for backward tracking, and the end for forward tracking.
    if config.tracking_direction == "forward":
        dates = [*dates[1:], config.tracking_end_date]
    output_files = [
        output_path(config.output_folder, config.tracking_direction, date)
        for date in dates
    ]

    if not all(Path(file).exists() for file in output_files):
        raise FileNotFoundError(f"Could not find all files: {output_files}.")
    elif len(output_files) == 0:
        raise ValueError("Too few output files to visualize.")

    ds = xr.open_mfdataset(output_files, combine="nested", concat_dim="time")
    if config.tracking_direction == "backward":
        out_track = ds.e_track.sum("time")
    else:
        out_track = ds.p_track_lower.sum("time") + ds.p_track_upper.sum("time")

    # Make figure
    centre = get_centre(config)
    out_track = to_map(out_track, centre)
    out_track.plot(
        ax=ax,
        vmin=0,
        robust=True,
        cmap=cmocean.cm.rain,
        cbar_kwargs=dict(fraction=0.05, shrink=0.5),
    )

    ax.set_title("Accumulated tracked moisture [mm]", loc="left")

    # Add outline of the tagging region: if it moves, everywhere it has been
    tagging_times = xr.date_range(
        config.tagging_start_date,
        config.tagging_end_date,
        freq=config.input_frequency,
        use_cftime=True,
    )
    region = to_map(get_region(config, tagging_times), centre)
    if "time" in region.dims:
        region = region.max("time")
    region.plot.contour(ax=ax, levels=[0.5], colors="k")
    polish(ax, region)


def visualize_input_data(config_file):
    """An figure showing the cumulative moisture inputs.

    TODO: make figure creation independent of case.
    """
    config = Config.from_yaml(config_file)

    # Make figure
    fig = plt.figure(figsize=(16, 10))
    ax = fig.add_subplot(111, projection=get_projection(get_centre(config)))

    _plot_input(config, ax)

    # Save
    out_dir = Path(config.output_folder) / "figures"
    out_dir.mkdir(exist_ok=True, parents=True)
    path_to_fig = out_dir / "input_event.png"
    fig.savefig(path_to_fig, dpi=200)
    logger.info(f"Figure of cumulative moisture inputs written to {path_to_fig}.")


def visualize_output_data(config_file):
    """An figure showing the cumulative moisture origins.

    TODO: make figure creation independent of case.
    """
    # Load config and some useful stuf.
    config = Config.from_yaml(config_file)

    # Make figure
    fig = plt.figure(figsize=(16, 10))
    ax = fig.add_subplot(111, projection=get_projection(get_centre(config)))
    _plot_output(config, ax)

    # Save
    out_dir = Path(config.output_folder) / "figures"
    out_dir.mkdir(exist_ok=True, parents=True)
    path_to_fig = out_dir / "cumulative_sources.png"
    fig.savefig(path_to_fig, dpi=200)
    logger.info(f"Figure of cumulative moisture sources written to {path_to_fig}.")


def visualize_both(config_file):
    """Diagnostic figure with four subplots combining input and output data."""
    # Load config and some useful stuf.
    config = Config.from_yaml(config_file)

    # Make figure
    fig, [ax1, ax2] = plt.subplots(
        2,
        1,
        figsize=(16, 10),
        subplot_kw=dict(projection=get_projection(get_centre(config))),
    )

    _plot_input(config, ax1)
    _plot_output(config, ax2)

    # Save
    out_dir = Path(config.output_folder) / "figures"
    out_dir.mkdir(exist_ok=True, parents=True)
    path_to_fig = out_dir / "summary_subplots.png"
    fig.savefig(path_to_fig, dpi=200)
    logger.info(f"Diagnostic figure of input and output data written to {path_to_fig}.")
