"""Put runs next to each other: in a table, and on maps."""

from math import ceil

import cmocean
import pandas as pd
import xarray as xr

from wam2layers.analysis.visualization import draw_map, make_maps
from wam2layers.tracking import get_budget
from wam2layers.utils.grid import get_cell_sizes


def compare(runs: dict[str, xr.Dataset]) -> pd.DataFrame:
    """Return a table with how much we tagged in each run, and where it went.

    Arguments:
        runs: a name for each output of `track` or `combine`. They can have different grids
    """
    table = {}
    for name, output in runs.items():
        backward = output.attrs["direction"] == "backward"
        kg = output.tagged * get_cell_sizes(output)[0]
        region = output.tagged_region * get_cell_sizes(output)[0]
        budget = get_budget(output)
        table[name] = {
            f"tagged {'rain' if backward else 'evaporation'} (mm)": float(
                kg.sum() / region.sum()  # the mean over the region
            ),
            "found (%)": budget["found"],
            "left the domain (%)": budget["left_domain"],
            "still in the atmosphere (%)": budget["in_atmosphere"],
        }
    return pd.DataFrame.from_dict(table, orient="index").round(2)


def plot_comparison(runs: dict[str, xr.Dataset]):
    """Show where we found the tagged water in each run, with the same colors.

    Every map has the grid of its own run. The color scale stops at a value that at most 2% of
    the cells exceed, in all runs.

    Arguments:
        runs: a name for each output of `track` or `combine`. They can have different grids

    Returns:
        the figure, and a list of its maps (axes of matplotlib), so that you can change them
    """
    found = {name: output.found.sum("layer") for name, output in runs.items()}
    highest = max(float(maps.quantile(0.98)) for maps in found.values())

    columns = min(len(runs), 3)
    grid = next(iter(runs.values()))
    fig, axes = make_maps(grid, rows=ceil(len(runs) / columns), columns=columns)
    for ax, (name, output) in zip(axes, runs.items(), strict=False):
        colors, region = cmocean.cm.rain, output.tagged_region
        draw_map(ax, found[name], name, "mm", colors, region, highest=highest)
    for ax in axes[len(runs) :]:
        ax.remove()
    return fig, axes[: len(runs)]
