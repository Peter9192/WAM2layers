"""Where did the rain of typhoon Merbok come from? The same question to two reanalyses.

Merbok left the subtropics on 13 September 2022, crossed the date line, and flooded the coast of Alaska.
Run from the root of the repository. The first time it reads the weather (some hundreds of MB from
public servers, a few minutes) and keeps the layers in ./weather; after that it takes seconds.
"""

import sys
from pathlib import Path

import xarray as xr

import wam2layers as wam
from wam2layers.wings import questions
from wam2layers.wings.sources import arco, layers, ncep

BOX = [110, 0, 250, 78]  # west, south, east, north; across the date line
START, STOP = "2022-09-06", "2022-09-18"
SOURCES = {"ERA5 (1.5 degrees)": arco, "NCEP/NCAR (2.5 degrees)": ncep}


def kept(name, make):
    """From ./weather, or made and put there."""
    file = Path("weather") / f"{name}.nc"
    if not file.exists():
        file.parent.mkdir(exist_ok=True)
        make().to_netcdf(file)
    return xr.load_dataset(file)


weather = {name: kept(source.__name__.split(".")[-1], lambda: layers(source, START, STOP, BOX)) for name, source in SOURCES.items()}
pressure = kept("pressure", lambda: arco.sea_level_pressure("2022-09-13T18", "2022-09-18T00", BOX).to_dataset()).pressure
land = kept("land", lambda: arco.land(BOX).to_dataset(name="land")).land

storm = questions.storm(pressure, start=(27, 162))
print(storm.to_pandas().iloc[::4].round(1))
answers = questions.ask(weather, lambda forcing: questions.around(storm, forcing, km=700))
print(questions.compare(answers).round(3).T)
figure = questions.draw(answers, storm, land, "Where the rain within 700 km of typhoon Merbok evaporated, 13 to 18 September 2022")
figure.savefig(sys.argv[1] if len(sys.argv) > 1 else "storm.png", dpi=130)
