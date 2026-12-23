"""WAM2layers: where does rain come from, and where does evaporated water go?

    atmosphere = open_atmosphere("ERA5_2021-07-01_*.nc", recipes.era5)
    forcing = to_layers(atmosphere)
    rain = region("Rhine.shp", forcing) * during(forcing, "2021-07-01T12")
    origin = track(forcing, rain=rain)

Atmosphere, forcing and output are plain xarray datasets. All physics is in moves.py.
"""

from . import recipes
from .atmosphere import DataError, Recipe, humidity, open_atmosphere
from .exam import MISTAKES, exam
from .flow import Flow, budget, misplaced, track
from .forcing import made_up, open_forcing, to_layers
from .moves import PROCESSES, Moves, changes, make_moves
from .regions import during, region

__version__ = "4.0.0.dev0"
__all__ = [
    "MISTAKES", "PROCESSES", "DataError", "Flow", "Moves", "Recipe", "budget",
    "changes", "during", "exam", "humidity", "made_up", "make_moves", "misplaced",
    "open_atmosphere", "open_forcing", "recipes", "region", "to_layers", "track",
]  # fmt: skip
