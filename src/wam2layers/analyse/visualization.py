import importlib
import logging
import warnings
from pathlib import Path

import cmocean
import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr

from wam2layers import forcing
from wam2layers.config import Config
from wam2layers.conventions.layers import from_two_layers
from wam2layers.output import direction_of, file_name
from wam2layers.track.tagging import load_tagging_region
from wam2layers.utils.calendar import round_cftime

MISSING_CARTOPY_MSG = (
    "Cartopy is not available, plots may look different than expected.\n"
    "To install the optional visualization packages do `pip install wam2layers[viz]`."
)

logger = logging.getLogger(__name__)


def package_available(package_name: str) -> bool:
    """Return true if the specified package installed in the python kernel."""
    return importlib.util.find_spec(package_name) is not None


def get_projection():
    """Get the cartopy 'plate carree' projection if available, else return None"""
    if package_available("cartopy"):
        import cartopy.crs

        return cartopy.crs.PlateCarree()
    else:
        warnings.warn(MISSING_CARTOPY_MSG, UserWarning, stacklevel=1)
        return None


def plot_map(field: xr.DataArray, region: xr.DataArray, ax=None, title="", **kwargs):
    """Plot a field on a map, with the outline of the tagging region.

    For example, the tracked moisture in a running simulation:

        plot_map(sim.output.s_track_restart.sum("layer"), sim.tagging_region)

    Args:
        field: what to plot, with dimensions latitude and longitude
        region: the tagging region; "time" can be an extra dimension
        ax: where to plot; by default, make a new figure
        title: the title above the map
        kwargs: other options for the plot function of xarray, e.g. vmax

    Returns:
        The axes with the map
    """
    if ax is None:
        ax = plt.figure(figsize=(16, 10)).add_subplot(projection=get_projection())

    options = dict(cmap=cmocean.cm.rain, cbar_kwargs=dict(fraction=0.05, shrink=0.5))
    field.plot(ax=ax, **(options | kwargs))
    if "time" in region.dims:
        region = region.max("time")
    region.plot.contour(ax=ax, levels=[0.5], colors="k")

    if package_available("cartopy"):
        import cartopy.feature

        ax.add_feature(cartopy.feature.COASTLINE, linewidth=0.8)
        ax.add_feature(cartopy.feature.BORDERS, linestyle="-", linewidth=0.2)
    ax.set_xlim(field.longitude.min(), field.longitude.max())
    ax.set_ylim(field.latitude.min(), field.latitude.max())
    ax.set_title("")  # xarray adds the time of the tagging region
    ax.set_title(title, loc="left")
    return ax


def open_files(files) -> xr.Dataset:
    """Open files for subsequent times as one dataset."""
    return xr.open_mfdataset(
        files,
        combine="nested",
        concat_dim="time",
        data_vars="minimal",
        coords="minimal",
        compat="override",
        decode_times=xr.coders.CFDatetimeCoder(use_cftime=True),
    )


def get_region(config: Config) -> xr.DataArray:
    t = round_cftime(
        config.tracking_start_date, config.raw_data.input_frequency, "floor"
    )
    first = forcing.from_config(config).at(t)
    return load_tagging_region(config, first.drop_vars("layer", errors="ignore").coords)


def total_input(config: Config) -> xr.DataArray:
    """Return the moisture that gets tagged: rain (backward) or evaporation (forward)."""
    start, end = config.tagging_start_date, config.tagging_end_date
    times = xr.date_range(
        start=start,
        end=end,
        freq=config.raw_data.input_frequency,
        calendar=config.raw_data.calendar,
        use_cftime=True,
    )
    data = forcing.from_config(config)
    name = "precip" if config.tracking_direction == "backward" else "evap"
    seconds = pd.Timedelta(config.raw_data.input_frequency).total_seconds()
    return xr.concat([data.at(t)[name] for t in times], "time").sum("time") * seconds


def total_output(config: Config) -> xr.DataArray:
    """Return the tracked evaporation (backward) or rain (forward) of all output files."""
    # Output is written at multiples of the output frequency, and at the last time that
    # was calculated: the start for backward tracking, and the end for forward tracking.
    start, end = config.tracking_start_date, config.tracking_end_date
    dates = xr.date_range(
        start=round_cftime(start, config.output_frequency, "ceil"),
        end=end,
        freq=config.output_frequency,
        use_cftime=True,
    )
    final = start if config.tracking_direction == "backward" else end
    dates = [date for date in dates if start < date < end] + [final]
    direction = direction_of(config)
    output_files = [config.output_data / file_name(date, direction) for date in dates]
    if not all(Path(file).exists() for file in output_files):
        raise FileNotFoundError(f"Could not find all files: {output_files}.")

    ds = open_files(output_files)
    if config.tracking_direction == "backward":
        return ds.e_track.sum("time").compute()
    return from_two_layers(ds).p_track.sum(["time", "layer"]).compute()


def plot_input(config: Config, ax=None):
    """Plot the moisture that gets tagged, zoomed in on the tagging region."""
    region = get_region(config)
    mask = region.max("time") if "time" in region.dims else region
    title = "Cumulative input during tagging [mm]"
    ax = plot_map(total_input(config) * mask, region, ax, title)
    zoom = mask.where(mask > 0, drop=True)
    ax.set_xlim(zoom.longitude.min(), zoom.longitude.max())
    ax.set_ylim(zoom.latitude.min(), zoom.latitude.max())
    return ax


def plot_output(config: Config, ax=None):
    """Plot the tracked moisture."""
    field, title = total_output(config), "Accumulated tracked moisture [mm]"
    return plot_map(field, get_region(config), ax, title, vmin=0, robust=True)


def save_figure(fig, config: Config, name):
    path = Path(config.output_data) / "figures" / name
    path.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(path, dpi=200)
    logger.info(f"Figure written to {path}.")


def visualize_input_data(config_file):
    """A figure showing the cumulative moisture inputs."""
    config = Config.from_yaml(config_file)
    save_figure(plot_input(config).figure, config, "input_event.png")


def visualize_output_data(config_file):
    """A figure showing the cumulative moisture origins."""
    config = Config.from_yaml(config_file)
    save_figure(plot_output(config).figure, config, "cumulative_sources.png")


def visualize_both(config_file):
    """Diagnostic figure combining input and output data."""
    config = Config.from_yaml(config_file)
    fig, [ax1, ax2] = plt.subplots(
        2, 1, figsize=(16, 10), subplot_kw=dict(projection=get_projection())
    )
    plot_input(config, ax1)
    plot_output(config, ax2)
    save_figure(fig, config, "summary_subplots.png")
