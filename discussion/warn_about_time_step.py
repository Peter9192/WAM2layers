"""Which number warns best that the time step is too long?

`main` counts the grid cells where the wind is reduced. The alternative here: which part of the
movement of *tracked* water was taken away. Compared with what really goes wrong: the part of the
tracked evaporation that ends up in another place than with steps of 60 s.

    python discussion/warn_about_time_step.py <reference-eiffel> <file with a day of global forcing>
"""

import contextlib
import io
import sys

import numpy as np
import xarray as xr

import wam2layers as model

original_limit, original_upwind = model.stability_limit, model.upwind
seen = {}


def stability_limit(fx, fy, storage, timestep):
    limit = original_limit(fx, fy, storage, timestep)
    seen["limit"], seen["wind"] = limit, np.abs(fx) + np.abs(fy)
    seen["cells"].append((limit < 1).mean())
    return limit


def upwind(flux, share, axis):
    if axis == 2:
        moving = seen["wind"] * share
        seen["wanted"] += moving.sum()
        seen["withheld"] += (moving * (1 - seen["limit"])).sum()
    return original_upwind(flux, share, axis)


model.stability_limit, model.upwind = stability_limit, upwind


def run(forcing, region, timestep, **options):
    seen.update(cells=[], wanted=0, withheld=0)
    with contextlib.redirect_stdout(io.StringIO()):
        outputs = list(model.track(forcing, region, "backward", timestep, **options))
    area = model.describe_grid(forcing)[2]
    found = sum(o.e_track.values[0].astype(float) for o in outputs) * area
    tagged = sum((o.tagged_precip.values[0] * area).sum() for o in outputs)
    cells = 100 * np.mean(seen["cells"])
    return found, 100 * found.sum() / tagged, cells, 100 * seen["withheld"] / seen["wanted"]


def compare(name, forcing, region, steps, **options):
    truth, *_ = run(forcing, region, 60, **options)
    for timestep in steps:
        found, percent, cells, withheld = run(forcing, region, timestep, **options)
        elsewhere = 50 * np.abs(found / found.sum() - truth / truth.sum()).sum()
        print(
            f"{name:22} {timestep:5} s | found {percent:5.1f}% | cells limited {cells:5.1f}% |"
            f" tracked movement withheld {withheld:6.2f}% | elsewhere {elsewhere:5.1f}%",
            flush=True,
        )


def box(forcing, west, south, east, north):
    inside = (forcing.latitude >= south) & (forcing.latitude <= north)
    return (inside & (forcing.longitude >= west) & (forcing.longitude <= east)).astype(float)


eiffel, day = sys.argv[1:]
globe = xr.open_dataset(day)
for name, (west, south, east, north), (w, s, e, n) in [
    ("Rhine, one day", (-60, 25, 40, 75), (4, 47, 9, 52)),
    ("Amazon, one day", (-90, -30, -20, 20), (-65, -10, -55, 0)),
    ("Arctic, one day", (-60, 55, 60, 89), (-10, 78, 20, 84)),
]:
    part = globe.sel(longitude=slice(west, east), latitude=slice(north, south)).load()
    compare(name, part, box(part, w, s, e, n), [1200, 600, 240])

forcing = xr.open_mfdataset(f"{eiffel}/preprocessed_data/*.nc")
forcing = forcing.sel(time=slice("2021-07-01", "2021-07-15T00:00"))
region = xr.open_dataarray(f"{eiffel}/region-eiffel.nc")
tagging = {"tagging_period": ("2021-07-13T00:00", "2021-07-15T00:00")}
compare("Eiffel, two weeks", forcing, region, [1200, 600, 480, 240], **tagging)
