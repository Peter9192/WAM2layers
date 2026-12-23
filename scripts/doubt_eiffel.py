"""How sure are we about the origin of the Eiffel flood (13 and 14 July 2021)?

    python scripts/doubt_eiffel.py layers <folder with raw ERA5> <work folder>    # 3 min
    python scripts/doubt_eiffel.py ask <raw folder> <work folder> [seconds]       # 40 min
    python scripts/doubt_eiffel.py figure <raw folder> <work folder>

`layers` adds up the raw data into 2, 4 and 8 layers. `ask` keeps every run in the work
folder and stops after the given time, so call it again until it is ready. All runs are on
the full grid of 0.25 degrees.
"""

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import xarray as xr

import wam2layers as wam
from wam2layers.wings import doubt

DAYS = [f"2021-07-{day:02d}" for day in range(1, 16)]


# Borders as parts of the surface pressure, thin where the water is. Eight equal layers put 0.2% of
# the water in the upper two, where the wind asks for up to 128 steps per hour.
FOUR = (0.9, 0.8, 0.6)
EIGHT = (0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.45)


def make_layers(raw, work):
    numbers = (2, FOUR, EIGHT)
    days = {n: [] for n in numbers}
    for day in DAYS:
        air = wam.open_atmosphere(f"{raw}/ERA5_{day}_*.nc", wam.recipes.era5)
        for n in numbers:
            days[n].append(wam.to_layers(air, n).astype("float32").compute())
        print(day, flush=True)
    for n in numbers:
        xr.concat(days.pop(n), "time").to_netcdf(file(work, n))


def file(work, n):
    return work / f"layers_{n if isinstance(n, int) else len(n) + 1}.nc"


def opened(work, n):
    return lambda: wam.open_forcing(file(work, n)).sel(
        time=slice(None, "2021-07-15T00")
    )


def flood(raw, forcing):
    region = wam.region(f"{raw}/region-eiffel.nc", forcing)
    return region * wam.during(forcing, "2021-07-13")


COMPLETE = 1e6  # more than enough to mix a column completely in every step
ASSUMED = doubt.Assumptions(
    mixing=doubt.Assume(3, (0, COMPLETE),
        "3: trial and error, on cells of 1.5 degrees (van der Ent et al. 2014). Ends: physics allows "
        "nothing outside no draughts and complete mixing"),
    layers=doubt.Assume(2, (2, FOUR), "2: habit. 4: what a computer can do in time"),
    unexplained=doubt.Assume("net", ("net", "spread"), "both are in use: version 4 and version 3"),
    longest_step=doubt.Assume(480, (240, 900), "480 s: the example config. Ends: about half and double"),
    cells=doubt.Assume(1, (1, 2), "half cells show how much the grid smears"),
    noise=doubt.Assume(0, (0, 1), "as large as the water per hour that ERA5 doesn't explain itself"),
)  # fmt: skip


def ask(raw, work, seconds=np.inf):
    start = time.perf_counter()
    last = [start]

    def say(text):
        now = time.perf_counter()
        print(f"{now - last[0]:4.0f} s  {text}", flush=True)
        last[0] = now
        if now - start > seconds:
            sys.exit(3)  # all runs so far are on disk

    forcing = opened(work, 2)()
    rain = flood(raw, forcing)
    data = {n: opened(work, n) for n in (2, FOUR, EIGHT)}
    answer = doubt.ask(data, rain=rain, assume=ASSUMED, folder=work / "runs", say=say)
    return answer


def land():
    """1 on land [latitude, longitude]; from Natural Earth (public domain), at 0.25 degrees."""
    file = np.load(Path(__file__).with_name("data") / "land_eiffel.npz")
    size = len(file["lat"]), len(file["lon"])
    return np.unpackbits(file["land"])[: size[0] * size[1]].reshape(size).astype(float)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    task, raw, work = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if task == "layers":
        make_layers(raw, work)
    else:
        answer = ask(
            raw,
            work,
            float(sys.argv[4]) if task == "ask" and len(sys.argv) > 4 else np.inf,
        )
        print(answer, "\n\nEvaporated from land:", answer.share(land()))
        if task == "figure":
            title = "Where did the rain of 13 and 14 July 2021 on the Eiffel come from?"
            figure = answer.figure(land=land(), title=title)
            figure.savefig(work / "eiffel_with_doubt.png", dpi=150)
