"""Where did the rain on the Rhine come from, and does the answer survive another method?"""
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import wam2layers as wam
from wam2layers.wings import parcels  # wing: random walkers, no code shared with moves.py

DATA = "tests/test_data/"


def six_hours(water, net, seconds):
    """My own mixing rule: neighbouring layers exchange their water in six hours (kg per step)."""
    return np.minimum(water, np.roll(water, -1, axis=0)) * seconds / (6 * 3600)


# 1. Theory. Steady wind from the coast, and as much rain as evaporation (4 mm/day).
rate, water, wind = 4 / 86400, 25.0, 10.0  # kg m-2 s-1, kg m-2, m s-1
ideal = wam.made_up(hours=480, longitude=np.arange(30) * 0.9, water=water, east=wind, rain=rate, evaporation=rate, every=6)
x = (np.arange(30) + 0.5) * 0.9 * 111194.93  # m from the coast
theory = 1 - np.exp(-rate * x / (water * wind))
inland = wam.track(ideal, evaporation=1, longest_step=3600).in_air.sum("layer").values.squeeze() / water
print(f"theory: {abs(inland - theory).max():.3f} off")
assert abs(inland - theory).max() < 0.02, "a well-mixed column must follow the theory"

# 2. Real weather, on all its levels. The method decides about layers, not the data.
air = wam.open_atmosphere(DATA + "era5/*.nc", wam.recipes.era5)
runs = {  # name: (forcing, mixing)
    "one column": (wam.to_layers(air, 1), 0),
    "two layers, mixing 3": (wam.to_layers(air, 2), 3),
    "two layers, my mixing": (wam.to_layers(air, 2), six_hours),
    "eight layers": (wam.to_layers(air, 8), 3),
}
some = runs["one column"][0]
late = wam.region(DATA + "region_rhine.nc", some) * wam.during(some, "2022-08-31T12")
southeast = wam.region([5, 45, 10, 50], some)

origins = {}
for name, (forcing, mixing) in runs.items():
    flow = wam.Flow(forcing, mixing=mixing, keep=True)  # one set of moves, used in both directions
    origins[name] = flow.track(rain=late)
    kg = wam.budget(origins[name])
    fell = float((forcing.rain * late * origins[name].area).sum() * 3600)
    assert np.isclose(kg.found + kg.edge + kg.in_air + kg.unexplained, fell, rtol=1e-9), f"{name}: water without a name"
    assert abs(kg.unexplained) > 0.01 * fell, f"{name}: ERA5 doesn't close, so where is that water?"  # its sign is a result

    there = flow.track(evaporation=southeast, every="1h")  # kg that evaporates there and becomes this rain, going forward
    there = float((there.found * late * there.area).sum())
    here = float((origins[name].found * southeast * origins[name].area).sum())  # and going backward
    assert here > 0 and abs(there / here - 1) < 1e-9, f"{name}: the two directions disagree"

ours, usual = (origins[name].found for name in ("two layers, my mixing", "two layers, mixing 3"))
assert abs(ours - usual).sum() > 1e-6 * usual.sum(), "my mixing rule was ignored"

# A second method, which has a sampling error instead of an exact transpose.
origins["parcels"] = parcels.track(air, rain=late, number=200_000, seed=1)
kg = wam.budget(origins["parcels"])
assert abs((kg.found + kg.edge + kg.in_air + kg.unexplained) / kg.tagged - 1) < 1e-9

# 3. The result: the spread between methods, not one map.
places = ["found", "edge", "in_air", "unexplained"]
table = xr.concat([wam.budget(o) for o in origins.values()], "method").assign_coords(method=list(origins))
table = (table[places] / table.tagged).to_dataframe()[places]
print(table.round(3), "\nspread between methods:", (table.max() - table.min()).round(3), sep="\n")
fig, axes = plt.subplots(1, len(origins) + 1, figsize=(24, 4), layout="constrained")
for ax, (name, origin) in zip(axes, origins.items()):
    origin.found.plot(ax=ax, vmax=usual.max(), add_colorbar=False)
    ax.set_title(name)
table.plot.barh(stacked=True, ax=axes[-1], title="origin of the rain")
fig.savefig("origins.png")
