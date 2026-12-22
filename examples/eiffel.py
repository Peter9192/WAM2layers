"""Where did the rain of the flood in the Eifel, in July 2021, evaporate?

First get the example data from https://doi.org/10.4121/f9572240-f179-4338-9e1b-82c5598529e2 in
the folder raw_data. Then make the forcing, and run this experiment:

    uv run forcing/era5_model_levels.py 2021-07-01 2021-07-15 raw_data forcing_data
    uv run examples/eiffel.py

To make your own experiment, copy this file and change it.
"""

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import xarray as xr

from wam2layers import save, track

forcing = xr.open_mfdataset("forcing_data/*.nc").sel(time=slice("2021-07-01", "2021-07-15T00:00"))
region = xr.open_dataarray("raw_data/region-eiffel.nc")

for output in track(
    forcing,
    region,
    "backward",
    timestep=480,
    tagging_period=("2021-07-13", "2021-07-15T00:00"),
):
    save(output, "output/eiffel")

results = xr.open_mfdataset("output/eiffel/tracked_*.nc")
axes = plt.figure(figsize=(12, 5)).add_subplot(projection=ccrs.PlateCarree())
results.e_track.sum("time").plot(
    ax=axes, cmap="YlGnBu", robust=True, cbar_kwargs={"label": "Tracked evaporation [mm]"}
)
region.plot.contour(ax=axes, levels=[0.5], colors="black")
axes.coastlines(linewidth=0.8)
axes.set_title("Origin of the rain in the Eifel, 13 and 14 July 2021")
plt.savefig("output/eiffel/origin.png", dpi=150)
