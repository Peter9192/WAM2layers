"""Show what we tagged and where we found it, from the output files alone.

uv run scripts/tracking/plot.py wam_output sources.png
"""

import sys
from pathlib import Path

import cartopy.crs
import cmocean
import matplotlib.pyplot as plt
import xarray as xr


def total(folder, names):
    """Return the total of some variables, over all files and times that have them."""
    result = 0
    for file in sorted(Path(folder).glob("*track_*.nc")):
        with xr.open_dataset(file) as ds:
            result += sum(ds[name].sum("time").load() for name in names if name in ds)
    return result


def draw_map(ax, amount, title):
    """Draw one map, with coastlines."""
    colorbar = {"shrink": 0.6, "label": "mm"}
    amount.plot(ax=ax, cmap=cmocean.cm.rain, robust=True, vmin=0, cbar_kwargs=colorbar)
    ax.coastlines(linewidth=0.8)
    ax.set_title(title)


def main(folder, figure):
    """Draw both maps, with the outline of the tagged area in the second."""
    tagged = total(folder, ["tagged_precip", "tagged_evap"])
    found = total(folder, ["e_track", "p_track_lower", "p_track_upper"])

    projection = {"projection": cartopy.crs.PlateCarree()}
    fig, axes = plt.subplots(2, 1, figsize=(10, 10), subplot_kw=projection)
    draw_map(axes[0], tagged.where(tagged > 0, drop=True), "Water that we tagged")
    draw_map(axes[1], found, "Where we found it")
    outline = (tagged > 0).astype(int)
    outline.plot.contour(ax=axes[1], levels=[0.5], colors="k", add_labels=False)
    fig.savefig(figure, dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main(*sys.argv[1:])
