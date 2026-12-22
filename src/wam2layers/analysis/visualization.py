import importlib
import logging
import warnings
from pathlib import Path

import cmocean
import lonbox
import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr

from wam2layers.config import Config
from wam2layers.tracking.io import (
    input_path,
    load_grid,
    load_tagging_region,
    output_path,
)
from wam2layers.tracking.run import output_times
from wam2layers.utils.calendar import round_cftime

logger = logging.getLogger(__name__)


MISSING_CARTOPY_MSG = (
    "Cartopy is not available, plots may look different than expected.\n"
    "To install the optional visualization packages do `pip install wam2layers[viz]`."
)


def package_available(package_name: str) -> bool:
    """Return true if the specified package installed in the python kernel."""
    if importlib.util.find_spec(package_name) is not None:
        return True
    return False


def get_projection():
    """Get the cartopy 'plate carree' projection if available, else return None"""
    if package_available("cartopy"):
        import cartopy.crs

        return cartopy.crs.PlateCarree()
    else:
        warnings.warn(MISSING_CARTOPY_MSG, UserWarning, stacklevel=1)
        return None


def polish(ax, region):
    if package_available("cartopy"):
        import cartopy.feature

        ax.add_feature(cartopy.feature.COASTLINE, linewidth=0.8)
        ax.add_feature(cartopy.feature.BORDERS, linestyle="-", linewidth=0.2)
    else:
        warnings.warn(MISSING_CARTOPY_MSG, UserWarning, stacklevel=1)
    ax.set_xlim(region.longitude.min(), region.longitude.max())
    ax.set_ylim(region.latitude.min(), region.latitude.max())


def _tagging_region(config: Config) -> xr.DataArray:
    """The tagging region, at the start of the tagging period if it changes in time."""
    grid = load_grid(config)
    values = load_tagging_region(config, grid)(config.tagging_start_date)
    return xr.DataArray(values, grid, ("latitude", "longitude"))


def _plot_input(config: Config, ax):
    """Plot the precipitation (backward) or evaporation (forward) that is tagged."""
    region = _tagging_region(config)

    start, end = config.tagging_start_date, config.tagging_end_date
    first_day, last_day = (round_cftime(t, "1D", "floor") for t in (start, end))
    days = xr.date_range(first_day, last_day, freq="1D", use_cftime=True)
    ds = xr.open_mfdataset(
        [input_path(day, config.preprocessed_data_folder) for day in days],
        combine="nested",
        concat_dim="time",
        data_vars="minimal",
        decode_times=xr.coders.CFDatetimeCoder(use_cftime=True),
    )
    if config.tracking_domain is not None:
        ds = lonbox.select(ds, *config.tracking_domain, relabel=False)
    field = ds.precip if config.tracking_direction == "backward" else ds.evap
    seconds = pd.Timedelta(config.input_frequency).total_seconds()
    total = (field.sel(time=slice(start, end)) * region.values * seconds).sum("time")

    total.compute().plot(ax=ax, cmap=cmocean.cm.rain, cbar_kwargs=dict(fraction=0.05, shrink=0.5))
    ax.set_title("Cumulative input during tagging [mm]", loc="left")
    polish(ax, region.where(region > 0, drop=True))


def _plot_output(config: Config, ax):
    """Plot the tracked evaporation (backward) or precipitation (forward)."""
    region = _tagging_region(config)
    output_files = [output_path(t, config) for t in output_times(config)]
    if not all([Path(file).exists() for file in output_files]):
        raise FileNotFoundError(f"Could not find all files: {output_files}.")

    ds = xr.open_mfdataset(
        output_files, combine="nested", concat_dim="time", data_vars="minimal"
    )
    if config.tracking_direction == "backward":
        out_track = ds.e_track.sum("time")
    else:
        out_track = ds.p_track_lower.sum("time") + ds.p_track_upper.sum("time")

    # Make figure
    out_track.plot(
        ax=ax,
        vmin=0,
        robust=True,
        cmap=cmocean.cm.rain,
        cbar_kwargs=dict(fraction=0.05, shrink=0.5),
    )

    ax.set_title("Accumulated tracked moisture [mm]", loc="left")

    # Add source/tagged region outline
    region.plot.contour(ax=ax, levels=[0.5], colors="k")
    polish(ax, region)


def visualize_input_data(config_file):
    """An figure showing the cumulative moisture inputs.

    TODO: make figure creation independent of case.
    """
    config = Config.from_yaml(config_file)

    # Make figure
    fig = plt.figure(figsize=(16, 10))
    ax = fig.add_subplot(111, projection=get_projection())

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
    ax = fig.add_subplot(111, projection=get_projection())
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
        2, 1, figsize=(16, 10), subplot_kw=dict(projection=get_projection())
    )

    _plot_input(config, ax1)
    _plot_output(config, ax2)

    # Save
    out_dir = Path(config.output_folder) / "figures"
    out_dir.mkdir(exist_ok=True, parents=True)
    path_to_fig = out_dir / "summary_subplots.png"
    fig.savefig(path_to_fig, dpi=200)
    logger.info(f"Diagnostic figure of input and output data written to {path_to_fig}.")
