"""Figures of the output of the tracking.

These take datasets, and know nothing about files or the config. `make_maps` and `draw_map` can
also be used for your own figures.
"""

import importlib
import warnings

import cmocean
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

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
    west, east = grid["longitude"].values[[0, -1]]
    return 0 if west < east else (west + east + 360) / 2


def draw_map(
    ax,
    data: xr.DataArray,
    title: str,
    unit: str,
    colors,
    region: xr.DataArray | None = None,
    show_extremes: bool = False,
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
    """
    data = to_map(data, find_centre(data))
    data.plot.pcolormesh(
        ax=ax,
        x="longitude",
        y="latitude",
        vmin=0,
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
