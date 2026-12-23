"""Runs for the catalogue, with every step recorded.

    python scripts/council_runs.py [folder with the layers of Eiffel, and its region]

The small days take some seconds. Eiffel needs 1.5 GB and a minute or two per run.
"""

import sys
from pathlib import Path

import numpy as np

from wam2layers.wings import library
from wam2layers.wings.library import recorded as wam

DATA = Path("tests/test_data")
STORED = DATA / "verify_output/preprocessed_data"
ERA5 = dict(source="ERA5, doi:10.24381/cds.143582cf", licence="Copernicus")
PRESSURE = dict(source="ERA5, doi:10.24381/cds.bd0915c6 and cds.adbb2d47")
OURS = dict(source="made from ERA5 by WAM2layers 3.3.1", licence="Copernicus")


def swap_a_tenth(water, net, seconds):
    """A tenth of the water in the thinnest of two layers changes places each hour."""
    kg = np.zeros_like(water)
    kg[:-1] = 0.1 * seconds / 3600 * np.minimum(water[1:], water[:-1])
    return kg


def rhine():
    levels = wam.open_atmosphere(
        library.register(DATA / "era5", **ERA5), wam.recipes.era5
    )
    shape = library.register(DATA / "shape/Rhine.shp", source="test data of WAM2layers")
    for layers in (2, 1, 8):
        forcing = wam.to_layers(levels, layers=layers)
        rain = wam.region(shape, forcing) * wam.during(forcing, "2022-08-31T12")
        yield wam.track(forcing, rain=rain)
        if layers == 2:
            for mixing in (0, 10, swap_a_tenth):
                yield wam.track(forcing, rain=rain, mixing=mixing)
            yield wam.track(forcing, rain=rain, longest_step=300)
    levels = library.register(DATA / "era5_pl", **(ERA5 | PRESSURE))
    forcing = wam.to_layers(wam.open_atmosphere(levels, wam.recipes.era5))
    rain = wam.region(shape, forcing) * wam.during(forcing, "2020-01-01T12")
    yield wam.track(forcing, rain=rain)


def lake_volta():
    forcing = wam.open_forcing(
        library.register(STORED / "1979-07-01_fluxes_storages.nc", **OURS)
    )
    lake = library.register(
        DATA / "region_lake_volta.nc", source="test data of WAM2layers"
    )
    where = wam.region(lake, forcing) * wam.during(forcing, stop="1979-07-01T12")
    yield wam.track(forcing, evaporation=where)


def eiffel(folder):
    forcing = wam.open_forcing(library.register(folder / "preprocessed_data", **OURS))
    region = library.register(
        folder / "region-eiffel.nc", source="example case Eiffel of WAM2layers"
    )
    rain = wam.region(region, forcing) * wam.during(forcing, "2021-07-13")
    for mixing in (3, 0):
        yield wam.track(forcing, rain=rain, mixing=mixing, longest_step=480)


if __name__ == "__main__":
    runs = (
        eiffel(Path(sys.argv[1]))
        if sys.argv[1:]
        else (r for f in (rhine, lake_volta) for r in f())
    )
    for run in runs:
        run.keep()
        print(
            run.id,
            library.title(run.story()),
            {k: f"{v:.1%}" for k, v in run.about["budget"].items()},
        )
        run._data = None
