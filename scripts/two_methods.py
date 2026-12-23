"""Where did the rain of July 2021 in the Eifel come from? Two methods, and several assumptions.

    python scripts/two_methods.py FOLDER_WITH_RAW_ERA5 OUT [--most 1]

FOLDER has the ERA5 files of the Eiffel example and its region-eiffel.nc. Each run is kept in OUT, so
it can stop and go on: `--most 1` does one run at a time. In all it takes about half an hour, and
4 GB on disk. At the end it draws OUT/two_methods.png and writes OUT/two_methods.md.
"""

import argparse
import time
import warnings
from pathlib import Path

import netCDF4
import numpy as np
import xarray as xr

import wam2layers as wam
from wam2layers.wings import parcels

NUMBER = 300_000
START, STOP, RAIN_FROM = "2021-07-01T00", "2021-07-15T00", "2021-07-13T00"
RUNS = {  # name: (method, layers, mixing)
    f"{method} {layers} {mixing}": (method, layers, mixing)
    for layers, mixing in [(2, 3), (2, 0), (2, 10), (1, 0), (8, 3), (8, 0), (2, "air"), (8, "air")]
    for method in ("cells", "parcels")
    if not (method == "cells" and mixing == "air")
}
RUNS["cells/2 2 3"] = ("cells/2", 2, 3)  # each cell cut in 2 x 2


class Finer(wam.Flow):
    """The same weather in cells that are cut in `cut` x `cut`, so that only the smearing changes.

    Water is divided evenly, and the wind changes linearly between the sides of the old cell, as
    it does for a parcel.
    """

    def __init__(self, forcing, cut=2, **settings):
        self.whole, self.cut = wam.Flow(forcing, **settings), cut
        super().__init__(finer(forcing, cut), **settings)

    def _at(self, i):
        water, east, south = self.whole._at(i)
        cut = self.cut
        water = water / self.whole.area
        for axis in (1, 2):
            water = np.repeat(water, cut, axis)
        east = np.repeat(between_sides(east, cut, 2), cut, 1) / cut
        south = np.repeat(between_sides(south, cut, 1), cut, 2) / cut
        return water * self.area, east, south


def finer(field, cut):
    """The same values on the finer grid."""
    where, new = {}, {}
    for name in ("latitude", "longitude"):
        middle = field[name].values.astype(float)
        step = (middle[-1] - middle[0]) / (len(middle) - 1)
        inside = (np.arange(cut) + 0.5) / cut - 0.5
        where[name] = np.repeat(np.arange(len(middle)), cut)
        new[name] = (middle[:, None] + step * inside).ravel()
    return field.isel(where).assign_coords(new)


def between_sides(flux, cut, axis):
    flux = np.moveaxis(flux, axis, -1)
    place = np.arange((flux.shape[-1] - 1) * cut + 1) / cut
    side = np.minimum(place.astype(int), flux.shape[-1] - 2)
    part = place - side
    return np.moveaxis(flux[..., side] * (1 - part) + flux[..., side + 1] * part, -1, axis)


def make_layers(raw, layers, file):
    """Raw ERA5 to layers, day by day, in one file. With the air, for `mixing="air"`."""
    days = np.arange(START[:10], "2021-07-16", dtype="datetime64[D]")
    part = file.with_suffix(".part")
    part.unlink(missing_ok=True)
    for k, day in enumerate(days):
        atmosphere = wam.open_atmosphere(sorted(raw.glob(f"ERA5_{day}_*.nc")), wam.recipes.era5)
        data = parcels.layered(atmosphere, layers).drop_vars("ps", errors="ignore")
        data["time"].encoding.update(units=f"hours since {days[0]}", dtype="float64")
        if k == 0:
            data.to_netcdf(part, unlimited_dims="time")
            continue
        hours = (data.time.values - np.datetime64(days[0])) / np.timedelta64(1, "h")
        with netCDF4.Dataset(part, "a") as old:
            n = len(old["time"])
            old["time"][n:] = hours
            for name in data.data_vars:
                old[name][n : n + len(hours)] = data[name].values
    part.rename(file)


def run(name, raw, out):
    method, layers, mixing = RUNS[name]
    file = out / f"layers_{layers}.nc"
    if not file.exists():
        make_layers(raw, layers, file)
        print("made", file, flush=True)
    data = xr.open_dataset(file).sel(time=slice(START, STOP))
    tag = wam.region(raw / "region-eiffel.nc", data) * wam.during(data, RAIN_FROM)
    if method == "parcels":
        return parcels.track(data, rain=tag, number=NUMBER, mixing=mixing)
    data = data[["water", "east", "north", "rain", "evaporation"]].load()
    if method == "cells":
        return wam.track(data, rain=tag, mixing=mixing)
    cut = int(method.split("/")[1])
    output = Finer(data, cut, mixing=mixing).track(rain=finer(tag, cut))
    kg = output.drop_vars("area") * output.area
    kg = kg.assign_coords(latitude=np.arange(len(kg.latitude)) // cut)
    kg = kg.groupby("latitude").sum()
    kg = kg.assign_coords(longitude=np.arange(len(kg.longitude)) // cut).groupby("longitude").sum()
    kg = kg.assign_coords(latitude=data.latitude.values, longitude=data.longitude.values)
    area = xr.DataArray(wam.Flow(data).area * np.ones(kg.sizes["longitude"]), kg.tagged.coords)
    return (kg / area).assign_coords(area=area).assign_attrs(output.attrs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--most", type=int, default=len(RUNS))
    given = parser.parse_args()
    given.out.mkdir(exist_ok=True)
    warnings.filterwarnings("ignore", message=".*unexplained")
    todo = [n for n in RUNS if not (given.out / f"{n.replace('/', '_')}.nc").exists()]
    for name in todo[: given.most]:
        begin = time.perf_counter()
        output = run(name, given.raw, given.out)
        output.to_netcdf(given.out / f"{name.replace('/', '_')}.nc")
        kg = wam.budget(output)
        shares = {n: f"{float(kg[n] / kg.tagged):.2%}" for n in ("found", "edge", "in_air", "unexplained")}
        print(name, shares, f"{time.perf_counter() - begin:.0f} s", flush=True)
