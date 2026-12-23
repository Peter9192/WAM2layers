"""One tool, any air: a model that the package never heard of, described in a few lines."""
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import wam2layers as wam
from wam_wings import recipes, regions
from wam_wings.recipes import era5

DATA = "tests/test_data"  # run from the root of the repository

# Somebody else's climate model. Really ERA5 in disguise, so we know the right answer:
# other names, units, signs and calendar, south on top, longitude from 360 to 370.
day = xr.open_mfdataset(f"{DATA}/era5_pl/*.nc").load()
foreign = xr.Dataset({
    "hus": (day.q * 1000).assign_attrs(units="g/kg"), "ua": day.u, "va": day.v,
    "huss": recipes.humidity(day.d2m, day.sp).assign_attrs(units="kg/kg"), "uas": day.u10, "vas": day.v10,
    "ps": (day.sp / 100).assign_attrs(units="hPa"), "prw": day.tcw,
    "pr": (day.tp * 24000).assign_attrs(units="mm/day"),
    "hfls": (-day.e * 1000 * 2.45e6 / 3600).assign_attrs(units="W/m2"),
}).assign_coords(longitude=day.longitude + 360).isel(latitude=slice(None, None, -1))
foreign = foreign.rename(latitude="lat", longitude="lon", level="plev").convert_calendar("noleap")

# The recipe: which variable is what. Units, order, longitudes and calendar are read from the data.
recipe = recipes.Recipe(
    levels="pressure", q="hus", u="ua", v="va", rain="pr", surface_pressure="ps", total_water="prw",
    evaporation=lambda data: data.hfls / 2.45e6, surface=dict(q="huss", u="uas", v="vas"),
)

# Any air: levels go through a recipe and to_layers, stored layers are opened as they are.
air = wam.to_layers(era5.read(f"{DATA}/era5_pl/*.nc"), 2)
same_air = wam.to_layers(recipe.read(foreign), 2)
stored = wam.open_air(f"{DATA}/verify_output/preprocessed_data/1979-07-01_fluxes_storages.nc")

# Questions: a tag per name, stacked into one array. Rain is followed back, evaporation forward.
places = {"Rhine": f"{DATA}/shape/Rhine.shp", "box": [2, 47, 8, 53], "west": [2, 47, 5, 53], "east": [5, 47, 8, 53]}


def rain(air):
    """All tags at once: one pass over the data."""
    return regions.tags(places, air) * (air.time.dt.hour >= 12)


volta = regions.tags({"Volta": f"{DATA}/region_lake_volta.nc"}, stored) * (stored.time.dt.hour < 12)
known = wam.track(air, rain=rain(air)).rename(evaporation="found")
same = wam.track(same_air, rain=rain(same_air)).rename(evaporation="found")
africa = wam.track(stored, evaporation=volta).rename(rain="found")

fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
for ax, result, tag in zip(axes, [known, same, africa], ["Rhine", "Rhine", "Volta"]):
    result.found.sel(tag=tag).plot(ax=ax)
fig.savefig("toolmaker.png")

# Checks that can fail. `found` is a map per tag in kg/m2.
assert known.found.sel(tag="Rhine").sum() > 0
np.testing.assert_allclose(same.found, known.found, atol=1e-4 * float(known.found.max()))
box, west, east = (known.found.sel(tag=t) for t in ["box", "west", "east"])
np.testing.assert_allclose(west + east, box, atol=1e-3 * float(box.max()))
for result in (known, same, africa):  # all tagged water is somewhere
    kg = (result * result.area).sum(["layer", "latitude", "longitude"])
    np.testing.assert_allclose(kg.found + kg.air + kg.edge + kg.unexplained, kg.tagged, rtol=1e-3)
try:  # a wrong unit must stop with the name of the variable, not give a map
    recipe.read(foreign.assign(hus=foreign.hus.assign_attrs(units="kg/kg")))
except wam.DataError as error:
    assert "hus" in str(error)
else:
    raise AssertionError("humidity 1000 times too large was accepted")
print("Same air, same answer. Tagged rain in million m3:", ((same.tagged * same.area).sum(["latitude", "longitude"]) / 1e9).round(2).values)
