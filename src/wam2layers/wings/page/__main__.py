"""Write the story: python -m wam2layers.wings.page [--large folder] [--save story.html]"""

import argparse
import webbrowser
from pathlib import Path

from ... import Flow, during, open_forcing, region
from ..film import record
from . import flood, story

DAY = "tests/test_data/verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc"
RHINE = "tests/test_data/region_rhine.nc"

parser = argparse.ArgumentParser(description="Write a page that shows how tracking works.")
parser.add_argument("--save", default="story.html")
parser.add_argument("--large", help="folder of the Eiffel case, for the flood of July 2021")
parser.add_argument("--open", action="store_true", help="open it in a browser")
options = parser.parse_args()

forcing = open_forcing(DAY)
rain = region(RHINE, forcing) * during(forcing, "2022-08-31T12")
films = {f"mixing {k}": record(Flow(forcing, mixing=k, keep=True), rain=rain) for k in (0, 3, 10)}
drops = films["mixing 3"].drops(300, seed=4)
large = None
if options.large:
    folder = Path(options.large)
    weather = open_forcing(str(folder / "preprocessed_data/*.nc"))
    where = region(next(folder.glob("region*.nc")), weather)
    large = flood(Flow(weather, longest_step=480), where * during(weather, "2021-07-13"))
page = story(films, drops, large, options.save)
print(f"{page.path}: {page.size / 1e6:.1f} MB")
if options.open:
    webbrowser.open(page.url)
