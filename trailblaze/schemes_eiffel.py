"""Make the figure of the Eiffel example with two schemes, for the docs page.

Track Eiffel twice, with advection_scheme upwind and mc, then:

uv run python trailblaze/schemes_eiffel.py <upwind output> <mc output> <region file>
"""

import sys

import matplotlib.pyplot as plt
import xarray as xr

from wam2layers.analysis.visualization import get_projection, plot_map


def total(folder):
    """Return the tracked evaporation of the whole experiment, around Europe."""
    files = f"{folder}/backtrack_*.nc"
    e_track = xr.open_mfdataset(files, combine="nested", concat_dim="time").e_track
    europe = dict(longitude=slice(-20, 30), latitude=slice(62, 34))
    return e_track.sum("time").sel(europe).assign_attrs(units="mm", long_name="")


upwind, mc = total(sys.argv[1]).compute(), total(sys.argv[2]).compute()
region = xr.open_dataarray(sys.argv[3]).reindex_like(upwind, method="nearest")
difference = mc - upwind
limit = float(abs(difference).quantile(0.995))
print(f"total: upwind {float(upwind.sum()):.0f}, mc {float(mc.sum()):.0f}")
print(f"elsewhere: {0.5 * float(abs(mc / mc.sum() - upwind / upwind.sum()).sum()):.1%}")

fig, axes = plt.subplots(
    1, 3, figsize=(15, 4.5), subplot_kw=dict(projection=get_projection())
)
vmax = float(upwind.quantile(0.995))
for ax, field, title in [(axes[0], upwind, "upwind"), (axes[1], mc, "mc")]:
    plot_map(field.rename("tracked evaporation"), region, ax, title, vmin=0, vmax=vmax)
plot_map(
    difference.rename("difference"),
    region,
    axes[2],
    "mc minus upwind",
    cmap="RdBu_r",
    vmin=-limit,
    vmax=limit,
)
fig.savefig("docs/_static/schemes_eiffel.png", dpi=120, bbox_inches="tight")
