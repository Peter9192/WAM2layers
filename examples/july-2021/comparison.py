"""Put runs next to each other: in a table, and on maps.

Each run is the output of `wam.track`, with the region where we tagged as an extra variable:
`output.assign(tagged_region=region)`. They can have different grids.
"""

import logging
from math import ceil

import cmocean
import pandas as pd

from wam2layers.analysis.visualization import draw_map, make_maps
from wam2layers.provenance import CREDIT, read_steps
from wam2layers.tracking import get_budget
from wam2layers.utils.grid import get_cell_sizes

logger = logging.getLogger(__name__)

# Settings that can differ without a warning. These follow from the data, or from its grid
MAY_DIFFER = {"folder", "levels", "level_type", "timestep", "hours_at_once"}


def compare(runs):
    """Return a table with how much we tagged in each run, and where it went.

    It warns if settings are different, because then not all differences come from the data.
    """
    warn_for_differences(runs)
    table = {}
    for name, output in runs.items():
        area = get_cell_sizes(output)[0]
        budget = get_budget(output)
        table[name] = {
            # The mean over the region
            "tagged (mm)": float(
                (output.tagged * area).sum() / (output.tagged_region * area).sum()
            ),
            "found (%)": budget["found"],
            "left the domain (%)": budget["left_domain"],
            "still in the atmosphere (%)": budget["in_atmosphere"],
        }
    return pd.DataFrame.from_dict(table, orient="index").round(2)


def warn_for_differences(runs):
    """Warn if the runs were made with different settings, as far as their history tells."""
    settings = {}
    for run, output in runs.items():
        for step, values in read_steps(output).items():
            # We compare era5.preprocess with jra3q.preprocess
            step = step.split(".")[-1]
            for name in values.keys() - MAY_DIFFER:
                settings.setdefault(f"{step}: {name}", {})[run] = values[name]
    for name, values in settings.items():
        if len({str(value) for value in values.values()}) > 1:
            logger.warning(f"These runs have a different setting for {name}: {values}")


def plot_comparison(runs):
    """Show where we found the tagged water in each run, and return the figure and its maps.

    Every map has the grid of its own run. They share a color scale, that stops at a value that at
    most 2% of the cells exceed, in all runs.
    """
    found = {name: output.found.sum("layer") for name, output in runs.items()}
    highest = max(float(maps.quantile(0.98)) for maps in found.values())

    columns = min(len(runs), 3)
    grid = next(iter(runs.values()))
    fig, axes = make_maps(grid, rows=ceil(len(runs) / columns), columns=columns)
    for ax, (name, output) in zip(axes, runs.items(), strict=False):
        draw_map(ax, found[name], name, "mm", cmocean.cm.rain, output.tagged_region)
        colors = ax.collections[0]
        colors.colorbar.remove()
        colors.set_clim(0, highest)
    for ax in axes[len(runs) :]:
        ax.remove()
    axes = axes[: len(runs)]
    fig.colorbar(colors, ax=axes, label="mm", shrink=0.7, extend="max")
    return fig, axes


def describe_credit(runs):
    """Return what the licences of the data in all runs ask to show with a figure."""
    lines = []
    for name, output in runs.items():
        credit = [output.attrs[key] for key in CREDIT if output.attrs.get(key)]
        lines.append(f"{name}: {'. '.join(credit)}")
    return "\n".join(lines)
