"""Where did the rain of 31 August 2022 around the Rhine evaporate?

    uv run examples/rhine.py

This takes a few seconds, because it is only one day and a small domain. Most of the moisture
comes from further away. See eiffel.py for a complete experiment.
"""

import sys

import matplotlib.pyplot as plt
import xarray as xr

from wam2layers import save, track

# First make the forcing: the water in two layers, and the fluxes. For your own experiments,
# you run this script from the command line.
sys.path.append("forcing")
import era5_model_levels as era5

del era5.SURFACE_VARIABLES["tcw"]  # not in this test data
era5.make_forcing("2022-08-31", "2022-08-31", "tests/test_data/era5", "output/rhine")

# Then track the rain that fell since noon back in time
forcing = xr.open_dataset("output/rhine/2022-08-31_fluxes_storages.nc")
region = xr.open_dataarray("tests/test_data/region_rhine.nc")
results = []
for output in track(
    forcing,
    region,
    "backward",
    timestep=600,
    tagging_period=("2022-08-31T12:00", "2022-08-31T23:00"),
    output_frequency="6h",
):
    save(output, "output/rhine")
    results.append(output)

# And make a figure
evaporated = xr.concat(results, "time").e_track.sum("time")
evaporated.plot(cmap="YlGnBu", robust=True, cbar_kwargs={"label": "Tracked evaporation [mm]"})
region.plot.contour(levels=[0.5], colors="black")
plt.title("Origin of the rain around the Rhine")
plt.savefig("output/rhine/origin.png", dpi=150)
print("See output/rhine/origin.png")
