"""Where did the rain on the Rhine come from, and does the answer survive another method?"""
import matplotlib.pyplot as plt
import numpy as np
import wam2layers as wam
import xarray as xr
from wam_wings import parcels
from wam_wings.recipes import era5

DATA = "tests/test_data/"


def six_hours(layers):
    """My own mixing rule: neighbouring layers exchange their water in six hours (kg/s per cell)."""
    return np.minimum(layers.water[:-1], layers.water[1:]) / (6 * 3600)


methods = {
    "one column": (1, dict(mixing=0)),
    "two layers, kvf 3": (2, dict(mixing=3)),
    "two layers, my mixing": (2, dict(mixing=six_hours)),
    "eight layers": (8, dict(mixing=3)),
}


def link(name, levels):
    """The method decides about layers, not the data."""
    if name == "parcels":
        return parcels.Parcels(levels, 200_000, seed=1)
    layers, settings = methods[name]
    return wam.prepare(wam.to_layers(levels, layers), **settings)


def total(field):
    return float((field * field.area).sum())


# 1. Theory. Steady wind from the coast, and as much rain as evaporation (4 mm/day).
evaporation, water, wind = 4 / 86400, 25.0, 10.0  # kg m-2 s-1, kg m-2, m s-1
x = (np.arange(30) + 0.5) * 100e3  # m from the coast
ideal = wam.steady_air(x=x, water=water, wind=wind, rain=evaporation, evaporation=evaporation, days=20)
theory = 1 - np.exp(-evaporation * x / (water * wind))
result = wam.track(ideal, evaporation=1.0, every="1D").isel(time=-1)
inland = (result.rain / (evaporation * 86400)).squeeze()
assert np.abs(inland - theory).max() < 0.02, "a well-mixed column must follow the theory"

# 2. Real weather, on all its levels. The method decides about layers, not the data.
weather = era5.read(DATA + "era5/*.nc")  # still on all its levels
rhine = xr.open_dataarray(DATA + "region_rhine.nc").fillna(0) * (weather.time.dt.hour >= 12)
southeast = ((weather.latitude < 50) & (weather.longitude > 5)) * 1.0

origins = {}
for name in [*methods, "parcels"]:
    flow = link(name, weather)  # one link between evaporation and rain, used in both directions
    back = origins[name] = flow.backward(rain=rhine)
    found = sum(total(back[place]) for place in ["evaporation", "edge", "air", "unexplained"])
    assert np.isclose(found, total(back.tagged), rtol=1e-9), f"{name}: water without a name"
    assert total(back.unexplained) > 0, f"{name}: ERA5 doesn't close, so where is that water?"

    fate = flow.forward(evaporation=southeast, within=rhine > 0)
    there, here = total(fate.rain * rhine.max("time")), total(back.evaporation * southeast)
    # parcels carry their own sampling error; for layers there is none
    error = np.hypot(fate.attrs.get("sampling_error_kg", 0), back.attrs.get("sampling_error_kg", 0))
    assert here > 0 and abs(there - here) < 4 * error + 1e-9 * here, f"{name}: the two directions disagree"

ours, usual = (origins[name].evaporation for name in ("two layers, my mixing", "two layers, kvf 3"))
assert np.abs(ours - usual).sum() > 1e-6 * usual.sum(), "my mixing rule was ignored"

# 3. The result: the spread between methods, not one map.
table = wam.budget(origins)  # share of the rain: a row per method, a column per origin
print(table.round(3), "\nspread between methods:", (table.max() - table.min()).round(3), sep="\n")
fig, axes = plt.subplots(1, len(origins) + 1, figsize=(24, 4), layout="constrained")
for ax, (name, origin) in zip(axes, origins.items()):
    origin.evaporation.plot(ax=ax, vmax=usual.max(), add_colorbar=False)
    ax.set_title(name)
table.plot.barh(stacked=True, ax=axes[-1], title="origin of the rain")
fig.savefig("origins.png")
