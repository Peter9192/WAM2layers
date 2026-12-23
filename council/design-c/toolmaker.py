"""One tool, any air: a model that the package never heard of, described in a few lines."""
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import wam2layers as wam

DATA = "tests/test_data"  # run from the root of the repository

# Somebody else's climate model. Really ERA5 in disguise, so we know the right answer:
# other names, units, signs and calendar, south on top, longitude from 360 to 370.
day = xr.open_mfdataset(f"{DATA}/era5_pl/*.nc").load()
foreign = xr.Dataset({
    "hus": (day.q * 1000).assign_attrs(units="g/kg"), "ua": day.u, "va": day.v,
    "huss": wam.humidity(day.d2m, day.sp).assign_attrs(units="kg/kg"), "uas": day.u10, "vas": day.v10,
    "ps": (day.sp / 100).assign_attrs(units="hPa"), "prw": day.tcw,
    "pr": (day.tp * 24000).assign_attrs(units="mm/day"),
    "hfls": (-day.e * 1000 * 2.45e6 / 3600).assign_attrs(units="W/m2"),
}).assign_coords(longitude=day.longitude + 360).isel(latitude=slice(None, None, -1))
foreign = foreign.rename(latitude="lat", longitude="lon", level="plev").convert_calendar("noleap")

# The recipe: which variable is what. Units (also W/m2), order, longitudes and calendar are read from the data.
recipe = wam.Recipe(
    q="hus", u="ua", v="va", rain="pr", surface_pressure="ps", total_water="prw",
    evaporation="hfls", surface=dict(q="huss", u="uas", v="vas"),
)

# Questions: what to tag, where and when. Rain is followed back in time, evaporation forward.
noon = slice("2020-01-01T12", "2020-01-01T23")
rain = {"Rhine": wam.rain(f"{DATA}/shape/Rhine.shp", noon), "box": wam.rain([2, 47, 8, 53], noon),
        "west": wam.rain([2, 47, 5, 53], noon), "east": wam.rain([5, 47, 8, 53], noon)}
lake = {"Volta": wam.evaporation(f"{DATA}/region_lake_volta.nc", slice("1979-07-01T00", "1979-07-01T12"))}

known = wam.follow(rain, wam.open_weather(f"{DATA}/era5_pl/*.nc", wam.recipes.era5))
same = wam.follow(rain, wam.open_weather(foreign, recipe))
africa = wam.follow(lake, wam.open_weather(f"{DATA}/verify_output/preprocessed_data/1979*.nc", wam.recipes.version3))  # already in layers

fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
for ax, result, tag in zip(axes, [known, same, africa], ["Rhine", "Rhine", "Volta"]):
    result.found.sel(tag=tag).plot(ax=ax)
fig.savefig("toolmaker.png")

# Checks that can fail. `found` is a map per tag in kg/m2, `budget` gives totals per tag.
assert known.found.sel(tag="Rhine").sum() > 0
turned = wam.link(wam.open_weather(foreign.assign(va=-foreign.va), recipe)).unexplained  # part of all water
assert turned > 3 * wam.link(wam.open_weather(foreign, recipe)).unexplained, "a wind that is turned around is invisible"
np.testing.assert_allclose(same.found, known.found, atol=1e-4 * float(known.found.max()))
box, west, east = (known.found.sel(tag=t) for t in ["box", "west", "east"])
np.testing.assert_allclose(west + east, box, atol=1e-3 * float(box.max()))
for kg in map(wam.budget, (known, same, africa)):  # all tagged water is somewhere
    np.testing.assert_allclose(kg.found + kg.in_air + kg.edge + kg.unexplained, kg.tagged, rtol=1e-3)
try:  # a wrong unit must stop with the name of the variable, not give a map
    wam.open_weather(foreign.assign(hus=foreign.hus.assign_attrs(units="kg/kg")), recipe)
except wam.DataError as error:
    assert "hus" in str(error)
else:
    raise AssertionError("humidity 1000 times too large was accepted")
print("Same air, same answer. Tagged rain in million m3:", (wam.budget(same).tagged / 1e9).round(2).values)
