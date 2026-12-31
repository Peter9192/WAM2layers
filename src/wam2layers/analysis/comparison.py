"""Put runs next to each other: in a table, and on maps."""

import logging
import textwrap
from math import ceil

import cmocean
import pandas as pd
import xarray as xr

from wam2layers.analysis.visualization import draw_map, make_maps
from wam2layers.provenance import CREDIT, read_steps
from wam2layers.tracking import get_budget
from wam2layers.utils.grid import get_cell_sizes

logger = logging.getLogger(__name__)

# Settings that can differ without a warning. These follow from the data, or from its grid
MAY_DIFFER = {"folder", "levels", "level_type", "level_layer_boundary", "timestep"}


def compare(runs: dict[str, xr.Dataset]) -> pd.DataFrame:
    """Return a table with how much we tagged in each run, and where it went.

    It warns if settings are different, because then not all differences come from the data.

    Arguments:
        runs: a name for each output of `track` or `combine`. They can have different grids
    """
    warn_for_differences(runs)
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


def warn_for_differences(runs: dict[str, xr.Dataset]) -> None:
    """Warn if the runs were made with different settings, as far as their history tells."""
    settings = {}
    for run, output in runs.items():
        for step, values in read_steps(output).items():
            for name in (
                values.keys() - MAY_DIFFER
            ):  # era5.preprocess is also preprocess
                setting = settings.setdefault(f"{step.split('.')[-1]}: {name}", {})
                setting[run] = values[name]
    for name, values in settings.items():
        if len({str(value) for value in values.values()}) > 1:
            logger.warning(f"These runs have a different setting for {name}: {values}")


def plot_comparison(runs: dict[str, xr.Dataset]):
    """Show where we found the tagged water in each run, with the same colors.

    Every map has the grid of its own run. The credit for the data is below the maps. The color scale stops at a value that at most 2% of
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
    fig.supxlabel(describe_credit(runs), fontsize=5, x=0.01, ha="left")
    return fig, axes[: len(runs)]


def describe_credit(runs: dict[str, xr.Dataset]) -> str:
    """Return what the licences of the data in all runs ask to show with a figure."""
    lines = []
    for name, output in runs.items():
        credit = [output.attrs[key] for key in CREDIT if output.attrs.get(key)]
        lines += textwrap.wrap(f"{name}: {'. '.join(credit)}", 250)
    return "\n".join(lines)
