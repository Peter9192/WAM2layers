"""Figures of the input and the output of the tracking.

These take datasets, and know nothing about files or the config. `make_maps` and `draw_map` can
also be used for your own figures.
"""

import importlib
import warnings
from itertools import pairwise
from math import ceil

import cmocean
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from wam2layers.io import select_period
from wam2layers.utils.calendar import CfDateTime
from wam2layers.utils.grid import get_dims, is_projected, turn_to_north

MISSING_CARTOPY_MSG = (
    "Cartopy is not available, plots may look different than expected.\n"
    "To install the optional visualization packages do `pip install wam2layers[viz]`."
)


def package_available(package_name: str) -> bool:
    """Return true if the specified package installed in the python kernel."""
    return importlib.util.find_spec(package_name) is not None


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
    west, east = grid["longitude"].values.flat[[0, -1]]
    return 0 if west < east else (west + east + 360) / 2


def draw_map(
    ax,
    data: xr.DataArray,
    title: str,
    unit: str,
    colors,
    region: xr.DataArray | None = None,
    show_extremes: bool = False,
    highest: float | None = None,
) -> None:
    """Draw data on a map from `make_maps`, with coastlines and borders if cartopy is installed.

    Arguments:
        ax: the map
        data: one value for each grid cell. The color scale starts at 0
        title, unit: text above the map, and next to the color scale
        colors: a colormap
        region: draw its outline. It is 1 inside, and 0 outside. If it has a time dimension,
            the outline is around everywhere it has been
        show_extremes: let the color scale go to the highest value. By default it stops at the
            value that 2% of the cells exceed, so that you can see differences elsewhere
        highest: or let it stop at this value, to give several maps the same scale
    """
    data = to_map(data, find_centre(data))
    data.plot.pcolormesh(
        ax=ax,
        x="longitude",
        y="latitude",
        vmin=0,
        vmax=highest,
        robust=not show_extremes,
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


def plot_output(output: xr.Dataset, region: xr.DataArray | None = None):
    """Show where we found the tagged water: where it evaporated, or where it rained out.

    Arguments:
        output: from `track` or `read_output`
        region: draw the outline of the tagging region. See `load_region`

    Returns:
        the figure and its map (axes of matplotlib), so that you can change them
    """
    found = output.found.sum("layer")
    if output.attrs["direction"] == "backward":
        title = "Where the tagged rain evaporated"
    else:
        title = "Where the tagged evaporation rained out"

    fig, [ax] = make_maps(output)
    draw_map(ax, found, title, "mm", cmocean.cm.rain, region)
    return fig, ax


def average_input(wam_input: xr.Dataset) -> xr.Dataset:
    """Return the average of the input over time: one map for each variable.

    `start`, `end` and `seconds` tell for which period. For a period that doesn't fit in memory,
    call this for each day, and use `combine_averages`.
    """
    times = wam_input.indexes["time"]
    after = wam_input.isel(time=slice(1, None)).drop_vars("time")
    before = wam_input.isel(time=slice(None, -1)).drop_vars("time")

    # Rain, evaporation and transport are for the interval that ends at their time, so those of
    # the first time don't belong to this period. The water is given at each time
    in_interval = after[["precip", "evap", "fx", "fy"]]
    in_interval["s"] = (before.s + after.s) / 2

    seconds = [(b - a).total_seconds() for a, b in pairwise(times)]
    average = in_interval.weighted(xr.DataArray(seconds, dims="time")).mean("time")
    period = {"start": str(times[0]), "end": str(times[-1]), "seconds": sum(seconds)}
    return average.assign_coords(period)


def combine_averages(averages: list[xr.Dataset]) -> xr.Dataset:
    """Return the average over several periods, from the average of each, in order of time."""
    seconds = [average.seconds.item() for average in averages]
    maps = [average.drop_vars(["start", "end", "seconds"]) for average in averages]
    average = xr.concat(maps, "part").weighted(xr.DataArray(seconds, dims="part"))
    return average.mean("part").assign_coords(
        start=averages[0].start, end=averages[-1].end, seconds=sum(seconds)
    )


def plot_input(
    wam_input: xr.Dataset,
    start: str | CfDateTime,
    end: str | CfDateTime,
    region: xr.DataArray | None = None,
):
    """Show the rain, evaporation, water and transport in the input of the tracking.

    You can use this as soon as you have some input, before any tracking.

    Arguments:
        wam_input: from `read_input`, or a preprocessed file
        start, end: show the total or average of this period, such as "2021-07-01T12:00"
        region: draw the outline of the tagging region. See `load_region`

    Returns:
        the figure, and a list of its maps, see `plot_average_input`
    """
    return plot_average_input(
        average_input(select_period(wam_input, start, end)), region
    )


def plot_average_input(average: xr.Dataset, region: xr.DataArray | None = None):
    """Show the same as `plot_input`, for a period that doesn't fit in memory.

    Arguments:
        average: from `average_input` or `combine_averages`. It knows its own period
        region: draw the outline of the tagging region

    Returns:
        the figure, and a list of its maps (axes of matplotlib): rain, evaporation, water and
        transport. So you can change them
    """
    rain = average.precip * average.seconds
    evaporation = average.evap * average.seconds
    water = average.s.sum("layer")
    eastward, northward = average.fx.sum("layer"), average.fy.sum("layer")
    transport = np.hypot(eastward, northward)

    fig, axes = make_maps(average, rows=2, columns=2)
    fig.suptitle(f"Input from {average.start.item()} to {average.end.item()}")
    # We often tag extreme rain, and then it should not all have the same color
    draw_map(axes[0], rain, "Total rain", "mm", cmocean.cm.rain, region, True)
    draw_map(axes[1], evaporation, "Total evaporation", "mm", cmocean.cm.rain, region)
    draw_map(axes[2], water, "Average water", "mm", cmocean.cm.dense, region)
    title, unit = "Average transport of water", "kg m$^{-1}$ s$^{-1}$"
    draw_map(axes[3], transport, title, unit, cmocean.cm.speed, region)
    draw_arrows(axes[3], eastward, northward)
    return fig, axes


def draw_arrows(ax, eastward: xr.DataArray, northward: xr.DataArray) -> None:
    """Draw arrows on a map from `make_maps`: about 20 along the longest side."""
    step = ceil(max(eastward.sizes.values()) / 20)
    dims = get_dims(eastward)
    some = dict.fromkeys(dims, slice(step // 2, None, step))
    if is_projected(eastward):  # then these are along the rows and columns of the grid
        eastward, northward = turn_to_north(eastward, northward)
    u = to_map(eastward, find_centre(eastward)).isel(some)
    v = northward.isel(some)
    u, v = (x.transpose(*dims) for x in [u, v])
    ax.quiver(u.longitude.values, u.latitude.values, u.values, v.values, width=0.002)
