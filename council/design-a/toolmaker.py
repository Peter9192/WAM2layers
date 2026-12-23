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

# The recipe: which variable is what. Units, order, longitudes and calendar are read from the data.
recipe = wam.Recipe(
    levels="pressure", q="hus", u="ua", v="va", rain="pr", surface_pressure="ps", total_water="prw",
    evaporation=lambda data: data.hfls / 2.45e6, surface=dict(q="huss", u="uas", v="vas"),
)

# Questions: what to tag, where and when. Every tag is a tracer in the same pass.
def tags(weather, regions, *hours):
    where = xr.concat([wam.region(r, weather) for r in regions.values()], xr.Variable("tag", list(regions)))
    return where * weather.time.dt.hour.isin(range(*hours))

rhine = {"Rhine": f"{DATA}/shape/Rhine.shp", "box": [2, 47, 8, 53],
         "west": [2, 47, 5, 53], "east": [5, 47, 8, 53]}
known = wam.fewer_layers(wam.era5(f"{DATA}/era5_pl"), 2)
same = wam.fewer_layers(recipe(foreign), 2)
known, same = (wam.track(air, rain=tags(air, rhine, 12, 24)) for air in (known, same))
air = wam.read(f"{DATA}/verify_output/preprocessed_data/1979-07-01_fluxes_storages.nc")  # already in layers
africa = wam.track(air, evaporation=tags(air, {"Volta": f"{DATA}/region_lake_volta.nc"}, 0, 12))

fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
for ax, result, tag in zip(axes, [known.evaporation, same.evaporation, africa.rain], ["Rhine", "Rhine", "Volta"]):
    result.sum("time").sel(tag=tag).plot(ax=ax)
fig.savefig("toolmaker.png")

# Checks that can fail.
found, again = known.evaporation.sum("time"), same.evaporation.sum("time")
assert found.sel(tag="Rhine").sum() > 0
np.testing.assert_allclose(again, found, atol=1e-4 * float(found.max()))
box, west, east = (found.sel(tag=t) for t in ["box", "west", "east"])
np.testing.assert_allclose(west + east, box, atol=1e-3 * float(box.max()))
for result, name in ((known, "evaporation"), (same, "evaporation"), (africa, "rain")):  # all water is somewhere
    kg = {k: wam.kg(result[k], [d for d in result[k].dims if d != "tag"]) for k in (name, "edge", "air", "unexplained", "tagged")}
    np.testing.assert_allclose(sum(kg.values()), 2 * kg["tagged"], rtol=1e-9)
try:  # a wrong unit must stop with the name of the variable, not give a map
    recipe(foreign.assign(hus=foreign.hus.assign_attrs(units="kg/kg")))
except wam.DataError as error:
    assert "hus" in str(error)
else:
    raise AssertionError("humidity 1000 times too large was accepted")
print("Same air, same answer.")
