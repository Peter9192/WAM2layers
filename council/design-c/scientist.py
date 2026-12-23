"""Where did the rain on the Rhine come from, and does the answer survive another method?"""
import matplotlib.pyplot as plt
import numpy as np
import wam2layers as wam

DATA = "tests/test_data/"


def six_hours(layers):
    """My own mixing rule: neighbouring layers exchange their water in six hours (kg per step)."""
    return np.minimum(layers.water[:-1], layers.water[1:]) * layers.seconds / (6 * 3600)


methods = {
    "one column": wam.Layers(1),
    "two layers, kvf 3": wam.Layers(2, mixing=wam.kvf(3)),
    "two layers, my mixing": wam.Layers(2, mixing=six_hours),
    "eight layers": wam.Layers(8, mixing=wam.kvf(3)),
    "parcels": wam.Parcels(200_000, seed=1),
}

# 1. Theory. Steady wind from the coast, and as much rain as evaporation (4 mm/day).
evaporation, water, wind = 4 / 86400, 25.0, 10.0  # kg m-2 s-1, kg m-2, m s-1
x = (np.arange(30) + 0.5) * 100e3  # m from the coast
ideal = wam.made_up(x=x, hours=480, water=water, east=water * wind, rain=evaporation, evaporation=evaporation)
theory = 1 - np.exp(-evaporation * x / (water * wind))
run = wam.follow(wam.evaporation(), ideal, methods["one column"])
inland = run.in_air.sum("layer").values.squeeze() / water  # its share of the air, and so of the rain
assert np.abs(inland - theory).max() < 0.02, "a well-mixed column must follow the theory"

# 2. Real weather, on all its levels. The method decides about layers, not the data.
weather = wam.open_weather(DATA + "era5/*.nc", wam.recipes.era5)
rain = wam.rain(DATA + "region_rhine.nc", slice("2022-08-31T12", "2022-08-31T23"))
southeast = wam.evaporation([5, 45, 10, 50])  # west, south, east, north; all day

origins = {}
for name, method in methods.items():
    link = method.link(weather)  # one link between evaporation and rain, used in both directions
    origins[name] = link.follow(rain)
    kg = wam.budget(origins[name])
    total = kg.found + kg.edge + kg.in_air + kg.unexplained
    assert np.isclose(total, weather.kilograms(rain), rtol=1e-9), f"{name}: water without a name"
    assert kg.unexplained > 0, f"{name}: ERA5 doesn't close, so where is that water?"

    there = link.shared(southeast, rain)  # kg that evaporates there and becomes this rain, going forward
    here = link.shared(rain, southeast)  # and going backward
    margin = 4 * np.hypot(there.sampling_error, here.sampling_error) + 1e-9 * here.kg  # error is 0 for layers
    assert here.kg > 0 and abs(there.kg - here.kg) < margin, f"{name}: the two directions disagree"

ours, usual = (origins[name].found for name in ("two layers, my mixing", "two layers, kvf 3"))
assert np.abs(ours - usual).sum() > 1e-6 * usual.sum(), "my mixing rule was ignored"

# 3. The result: the spread between methods, not one map.
table = wam.compare(origins)  # share of the rain: a row per method, a column per origin
print(table.round(3), "\nspread between methods:", (table.max() - table.min()).round(3), sep="\n")
fig, axes = plt.subplots(1, len(methods) + 1, figsize=(24, 4), layout="constrained")
for ax, (name, origin) in zip(axes, origins.items()):
    origin.found.plot(ax=ax, vmax=usual.max(), add_colorbar=False)
    ax.set_title(name)
table.plot.barh(stacked=True, ax=axes[-1], title="origin of the rain")
fig.savefig("origins.png")
