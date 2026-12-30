import importlib
import logging
import warnings
from pathlib import Path

import cmocean
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from wam2layers.config import Config
from wam2layers.io import FILE, load_region, open_input, select_domain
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


def make_maps(grid: xr.Dataset, rows: int = 1, columns: int = 1):
    """Return a figure with empty maps for data on this grid, and a list of these maps."""
    longitude = to_map(grid, find_centre(grid)).longitude.values
    latitude = grid.latitude.values
    # A wide map gets a wide figure
    shape = np.ptp(latitude) / np.ptp(longitude)
    projection = get_projection(find_centre(grid))
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(8 * columns, (6 * shape + 1) * rows),
        layout="constrained",
        squeeze=False,
        subplot_kw={"projection": projection},
    )
    return fig, list(axes.flat)


def find_centre(grid: xr.Dataset | xr.DataArray) -> float:
    """Return the longitude at the centre of the map.

    That is 0, unless the grid crosses the antimeridian: then the map would be cut in two.
    """
    west, east = grid["longitude"].values[[0, -1]]
    return 0 if west < east else (west + east + 360) / 2


def draw_map(
    ax,
    data: xr.DataArray,
    title: str,
    unit: str,
    colors,
    region: xr.DataArray | None = None,
) -> None:
    """Draw data on a map from `make_maps`, with coastlines and borders if cartopy is installed.

    Arguments:
        ax: the map
        data: one value for each grid cell. The color scale starts at 0, and stops at the
            value that 2% of the cells exceed
        title, unit: text above the map, and next to the color scale
        colors: a colormap
        region: draw its outline. It is 1 inside, and 0 outside. If it has a time dimension,
            the outline is around everywhere it has been
    """
    data = to_map(data, find_centre(data))
    data.plot.pcolormesh(
        ax=ax,
        x="longitude",
        y="latitude",
        vmin=0,
        robust=True,
        cmap=colors,
        cbar_kwargs={"label": unit, "shrink": 0.7},
    )
    if region is not None:
        if "time" in region.dims:
            region = region.max("time")
        region = to_map(region, find_centre(region))
        region.plot.contour(
            ax=ax, x="longitude", y="latitude", levels=[0.5], colors="k"
        )
    if package_available("cartopy"):
        import cartopy.feature

        ax.coastlines(linewidth=0.8)
        ax.add_feature(cartopy.feature.BORDERS, linewidth=0.2)
    ax.set_xlim(data.longitude.min(), data.longitude.max())
    ax.set_ylim(data.latitude.min(), data.latitude.max())
    ax.set_title("")  # that of xarray
    ax.set_title(title, loc="left")


def plot_output(output: xr.Dataset, region: xr.DataArray | None = None) -> plt.Figure:
    """Show where we found the tagged water: where it evaporated, or where it rained out.

    Arguments:
        output: from `track`, or from `read_output`
        region: draw the outline of the tagging region. See `load_region`
    """
    found = output.found.sum("layer") if "layer" in output.dims else output.found
    if output.attrs["direction"] == "backward":
        title = "Where the tagged rain evaporated"
    else:
        title = "Where the tagged evaporation rained out"

    fig, [ax] = make_maps(output)
    draw_map(ax, found, title, "mm", cmocean.cm.rain, region)
    return fig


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
