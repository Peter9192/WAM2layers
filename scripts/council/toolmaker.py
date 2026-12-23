"""One tool, any air: a model that the package never heard of, described in a few lines."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import wam2layers as wam

DATA = "tests/test_data"  # run from the root of the repository

# Somebody else's climate model. Really ERA5 in disguise, so we know the right answer:
# other names, units, signs and calendar, south on top, longitude from 360 to 370.
day = xr.merge([xr.open_dataset(f) for f in sorted(Path(DATA).glob("era5_pl/*.nc"))]).load()
foreign = xr.Dataset({
    "hus": (day.q * 1000).assign_attrs(units="g/kg"), "ua": day.u, "va": day.v,
    "huss": wam.humidity(day.d2m, day.sp).assign_attrs(units="kg/kg"), "uas": day.u10, "vas": day.v10,
    "ps": (day.sp / 100).assign_attrs(units="hPa"), "prw": day.tcw,
    "pr": (day.tp * 24000).assign_attrs(units="mm/day"),
    "hfls": (-day.e * 1000 * 2.45e6 / 3600).assign_attrs(units="W/m2"),
}).assign_coords(longitude=day.longitude + 360).isel(latitude=slice(None, None, -1))  # fmt: skip
foreign = foreign.rename(latitude="lat", longitude="lon", level="plev").convert_calendar("noleap")

# The recipe: which variable is what. Units, order, longitudes and calendar are read from the data.
recipe = wam.Recipe(
    q="hus", u="ua", v="va", rain="pr", surface_pressure="ps", total_water="prw",
    evaporation="hfls", surface=dict(q="huss", u="uas", v="vas"),
)  # fmt: skip


def questions(forcing):  # a dictionary of tags: one pass over the data, one answer per name
    boxes = {"Rhine": f"{DATA}/shape/Rhine.shp", "box": [2, 47, 8, 53], "west": [2, 47, 4.9, 53], "east": [5, 47, 8, 53]}
    return {name: wam.region(where, forcing) * wam.during(forcing, "2020-01-01T12") for name, where in boxes.items()}


ours = wam.to_layers(wam.open_atmosphere(f"{DATA}/era5_pl/*.nc", wam.recipes.era5), 2)
theirs = wam.to_layers(wam.open_atmosphere(foreign, recipe), 2)
known, same = wam.track(ours, rain=questions(ours)), wam.track(theirs, rain=questions(theirs))
layered = wam.open_forcing(f"{DATA}/verify_output/preprocessed_data/1979-07-01_fluxes_storages.nc")  # already in layers
africa = wam.track(layered, evaporation={"Volta": wam.region(f"{DATA}/region_lake_volta.nc", layered)})

fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
for ax, output, tag in zip(axes, [known, same, africa], ["Rhine", "Rhine", "Volta"]):
    output.found.sel(tag=tag).plot(ax=ax)
fig.savefig("toolmaker.png")

# Checks that can fail. `found` is a map per tag in kg/m2, `budget` gives totals per tag.
assert known.found.sel(tag="Rhine").sum() > 0
np.testing.assert_allclose(same.found, known.found, atol=1e-4 * float(known.found.max()))
box, west, east = (known.found.sel(tag=t) for t in ["box", "west", "east"])
np.testing.assert_allclose(west + east, box, atol=1e-3 * float(box.max()))
for output in (known, same, africa):  # all tagged water is somewhere
    kg = wam.budget(output)
    np.testing.assert_allclose(kg.found + kg.in_air + kg.edge + kg.unexplained, kg.tagged, rtol=1e-9)
turned = wam.to_layers(wam.open_atmosphere(foreign.assign(va=-foreign.va), recipe), 2)
doubt, usual = wam.Flow(turned).unexplained_weather(), wam.Flow(theirs).unexplained_weather()
assert doubt > 3 * usual, "a wind that is turned around is invisible"
try:  # a wrong unit must stop with the name of the variable, not give a map
    wam.open_atmosphere(foreign.assign(hus=foreign.hus.assign_attrs(units="kg/kg")), recipe)
except wam.DataError as error:
    assert "hus" in str(error)
else:
    raise AssertionError("humidity 1000 times too large was accepted")
print("Same air, same answer. Tagged rain in million m3:", (wam.budget(same).tagged / 1e9).round(2).values)
