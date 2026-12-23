"""Where did the rain on the Rhine come from, and does the answer survive another method?"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import wam2layers as wam

DATA = "tests/test_data/"


def six_hours(water, down):
    """My own mixing rule: neighbouring layers exchange their water in six hours (kg m-2 s-1)."""
    return np.minimum(water[:-1], water[1:]) / (6 * 3600)


# A method is a number of layers and a mixing rule.
methods = {
    "one column": dict(layers=1),
    "two layers, kvf 3": dict(layers=2, mixing=3),
    "two layers, my mixing": dict(layers=2, mixing=six_hours),
    "eight layers": dict(layers=8, mixing=3),
}

# 1. Theory. Steady wind from the coast, and as much rain as evaporation (4 mm/day).
rate, water, wind = 4 / 86400, 25.0, 10.0
x = np.arange(30) * 100e3 / wam.model.RADIUS / np.pi * 180  # cells of 100 km along the equator
ideal = wam.made_up(water=water, east=wind * water, rain=rate, evaporation=rate, days=20,
                    latitude=np.array([0.5, 0.0, -0.5]), longitude=x)
last = wam.track(ideal, evaporation=1.0, total=True, longest_step=3600).air.isel(layer=0, latitude=1) / water
theory = 1 - np.exp(-rate * (np.arange(30) + 0.5) * 100e3 / (water * wind))
print(f"largest difference with the theory: {float(abs(last - theory).max()):.4f}")
assert abs(last - theory).max() < 0.02, "a well-mixed column must follow the theory"

# 2. Real weather, on all its levels. Merging levels is a choice of the method, not of the data.
weather = wam.era5(DATA + "era5")
rhine = wam.region(DATA + "region_rhine.nc", weather) * (weather.time.dt.hour >= 12)
southeast = ((weather.latitude < 50) & (weather.longitude > 5)) * 1.0
maps, shares = {}, {}
for name, method in methods.items():
    method = dict(method)
    flow = wam.Flow(wam.fewer_layers(weather, method.pop("layers")), keep=99, reach=300e3, **method)
    back, there = flow.track(rain=rhine), flow.track(evaporation=southeast)
    kg = {k: float(wam.kg(back[k])) for k in ("evaporation", "edge", "air", "unexplained")}
    total = float(wam.kg(back.tagged))
    assert np.isclose(sum(kg.values()), total, rtol=1e-9), f"{name}: water without a name"
    assert kg["unexplained"] > 0, f"{name}: ERA5 doesn't close, so where is that water?"
    here, forth = float(wam.kg(back.evaporation * southeast)), float(wam.kg(there.rain * rhine))
    assert here > 0 and np.isclose(here, forth, rtol=1e-9), f"{name}: the two directions disagree"
    maps[name], shares[name] = back.evaporation.sum("time"), {k: v / total for k, v in kg.items()}

ours, usual = maps["two layers, my mixing"], maps["two layers, kvf 3"]
assert abs(ours - usual).sum() > 1e-6 * usual.sum(), "my mixing rule was ignored"

# 3. The result: the spread between methods, not one map. (Parcels: a second model, in a wing.)
table = pd.DataFrame(shares).T
print(table.round(3), "\nspread between methods:", (table.max() - table.min()).round(3), sep="\n")
fig, axes = plt.subplots(1, len(methods) + 1, figsize=(24, 4), layout="constrained")
for ax, (name, field) in zip(axes, maps.items()):
    field.plot(ax=ax, vmax=float(usual.max()), add_colorbar=False)
    ax.set_title(name)
table.plot.barh(stacked=True, ax=axes[-1], title="origin of the rain")
fig.savefig("origins.png")
