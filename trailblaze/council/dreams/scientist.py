"""Where did the rain on the Rhine come from, and does the answer survive another method?"""
import matplotlib.pyplot as plt
import numpy as np
import moisture as mo  # the package lost its name

DATA = "tests/test_data/"


def six_hours(layers):
    """My own mixing rule: neighbouring layers exchange their water in six hours (kg m-2 s-1)."""
    return np.minimum(layers.water[:-1], layers.water[1:]) / (6 * 3600)


methods = {
    "one column": mo.Layers(1),
    "two layers, kvf 3": mo.Layers(2, mixing=mo.kvf(3)),
    "two layers, my mixing": mo.Layers(2, mixing=six_hours),
    "eight layers": mo.Layers(8, mixing=mo.kvf(3)),
    "parcels": mo.Parcels(200_000, seed=1),
}

# 1. Theory. Steady wind from the coast, and as much rain as evaporation (4 mm/day).
evaporation, water, wind = 4 / 86400, 25.0, 10.0  # kg m-2 s-1, kg m-2, m s-1
x = (np.arange(30) + 0.5) * 100e3  # m from the coast
ideal = mo.Weather.steady(x=x, water=water, wind=wind, rain=evaporation, evaporation=evaporation, days=20)
theory = 1 - np.exp(-evaporation * x / (water * wind))
inland = methods["one column"].link(ideal).forward(ideal.evaporation).rain_share.isel(time=-1)
assert np.abs(inland - theory).max() < 0.02, "a well-mixed column must follow the theory"

# 2. Real weather, on all its levels. The method decides about layers, not the data.
weather = mo.Weather.era5(DATA + "era5")
rhine = mo.region(DATA + "region_rhine.nc")
rain = weather.rain.where(rhine, 0).sel(time=slice("2022-08-31T12", "2022-08-31T23"))
southeast = weather.evaporation.where((weather.latitude < 50) & (weather.longitude > 5), 0)

origins = {}
for name, method in methods.items():
    link = method.link(weather)  # one link between evaporation and rain, used in both directions
    back = origins[name] = link.backward(rain)
    total = back.evaporation.sum() + back.edge.sum() + back.already_in_air.sum() + back.unexplained.sum()
    assert np.isclose(total, mo.kilograms(rain), rtol=1e-9), f"{name}: water without a name"
    assert back.unexplained.sum() > 0, f"{name}: ERA5 doesn't close, so where is that water?"

    there = link.forward(southeast).rain_in(rain)  # kg from the southeast in this rain
    here = back.evaporation_in(southeast)
    margin = 4 * np.hypot(there.sampling_error, here.sampling_error) + 1e-9 * here.kg  # error is 0 for layers
    assert here.kg > 0 and abs(there.kg - here.kg) < margin, f"{name}: the two directions disagree"

ours, usual = (origins[name].evaporation for name in ("two layers, my mixing", "two layers, kvf 3"))
assert np.abs(ours - usual).sum() > 1e-6 * usual.sum(), "my mixing rule was ignored"

# 3. The result: the spread between methods, not one map.
table = mo.compare(origins)  # share of the rain: a row per method, a column per origin
print(table.round(3), "\nspread between methods:", (table.max() - table.min()).round(3), sep="\n")
fig, axes = plt.subplots(1, len(methods) + 1, figsize=(24, 4), layout="constrained")
for ax, (name, origin) in zip(axes, origins.items()):
    origin.evaporation.plot(ax=ax, vmax=usual.max(), add_colorbar=False)
    ax.set_title(name)
table.plot.barh(stacked=True, ax=axes[-1], title="origin of the rain")
fig.savefig("origins.png")
