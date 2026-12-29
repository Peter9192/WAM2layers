"""Find out where the rain of one region evaporated: all steps of the tracking in one script.

This is an exercise, to see what the tracking really does and which functions make sense. It
doesn't use anything from WAM2layers, except for the preprocessed files.

uv run scripts/tracking/flat.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# Settings
INPUT = "wam_input/{day:%Y-%m-%d}_fluxes_storages.nc"
OUTPUT = Path("wam_output")
START, END = pd.Timestamp("2021-07-05"), pd.Timestamp("2021-07-08")
TAG_FROM, TAG_UNTIL = pd.Timestamp("2021-07-07"), pd.Timestamp("2021-07-08")
REGION = "region-eiffel.nc"
INTERVAL = pd.Timedelta("1h")  # of the input
TIMESTEP = 480  # seconds, at most
MIXING = 3  # extra vertical exchange, as a factor of the net vertical flux

# The grid: the size of each cell in m and m2
with xr.open_dataset(INPUT.format(day=START)) as example:
    latitude, longitude = example.latitude.values, example.longitude.values
dlat, dlon = latitude[0] - latitude[1], longitude[1] - longitude[0]
dy = 111089.56 * dlat
dx = 111089.56 * dlon * np.cos(np.deg2rad(latitude)) * np.cos(np.deg2rad(dlat / 2))
north = np.sin(np.deg2rad(np.minimum(latitude + dlat / 2, 90)))
south = np.sin(np.deg2rad(np.maximum(latitude - dlat / 2, -90)))
area = 6.371e6**2 * np.deg2rad(dlon) * (north - south)
dx, area = dx[:, None], area[:, None]

region = xr.open_dataarray(REGION).values
edge = np.ones(region.shape, bool)
edge[1:-1, 1:-1] = False

# All water is in kg per grid cell. The arrays are [layer, latitude, longitude]
tag = np.zeros((2, *region.shape))
tagged, found, lost, gained = (np.zeros(region.shape) for _ in range(4))

# Go back in time, from one interval of the input to the one before
for end in pd.date_range(START + INTERVAL, END, freq=INTERVAL)[::-1]:
    start = end - INTERVAL
    seconds = INTERVAL.total_seconds()

    # The water at the start and end, and all that moves in between
    with xr.open_dataset(INPUT.format(day=start)) as data:
        water_at_start = data.s.sel(time=start).values * area
    with xr.open_dataset(INPUT.format(day=end)) as data:
        data = data.drop_vars("time_bnds").sel(time=end).load()
    water_at_end = data.s.values * area
    eastward = data.fx.values * dy * seconds
    northward = data.fy.values * dx * seconds
    # The vertical flux is unknown at the edges, where we remove the tag anyway
    downward = np.nan_to_num(data.fz.values) * area * seconds
    rain = data.precip.values * area * seconds
    evaporation = data.evap.values * area * seconds

    n_steps = int(np.ceil(seconds / TIMESTEP))
    for step in range(n_steps):
        # We go back in time, so we begin with the water at the end
        water = water_at_end + step / n_steps * (water_at_start - water_at_end)
        next_water = water_at_end + (step + 1) / n_steps * (
            water_at_start - water_at_end
        )

        # At most half of the water in a cell can move to its neighbours
        fx, fy = -eastward / n_steps, -northward / n_steps
        limit = water / 2
        factor = limit / np.maximum(abs(fx) + abs(fy), limit)
        fx, fy = fx * factor, fy * factor

        # The exchange between the layers can at most empty the smallest one
        limit = ((water + next_water) / 2).min(axis=0) / (MIXING + 1)
        fz = np.clip(-downward / n_steps, -limit, limit)

        # Everything that moves takes a part of the tag along
        fraction = np.minimum(tag / water, 1)

        # Through the sides, in between the grid cells: from the west or east ...
        fx = (fx[:, :, :-1] + fx[:, :, 1:]) / 2
        moves = fx * np.where(fx > 0, fraction[:, :, :-1], fraction[:, :, 1:])
        tag[:, :, 1:] += moves
        tag[:, :, :-1] -= moves
        # ... and from the south or north. The first row is in the north
        fy = (fy[:, :-1] + fy[:, 1:]) / 2
        moves = fy * np.where(fy > 0, fraction[:, 1:], fraction[:, :-1])
        tag[:, :-1] += moves
        tag[:, 1:] -= moves

        # From the upper to the lower layer, and extra mixing in both directions
        lower, upper = fraction
        moves = np.where(fz > 0, fz * upper, fz * lower)
        moves += MIXING * abs(fz) * (upper - lower)
        tag[0] += moves
        tag[1] -= moves

        # Back in time, evaporation takes water out of the lower layer
        evaporates = evaporation / n_steps * fraction[0]
        tag[0] -= evaporates
        found += evaporates

        # And rain adds water to both layers. This is what we tag
        time = end - (step + 0.5) / n_steps * INTERVAL
        if TAG_FROM <= time <= TAG_UNTIL:
            tag += region * rain / n_steps * water / water.sum(axis=0)
            tagged += region * rain / n_steps

        # What reaches the edge leaves the domain
        lost += np.where(edge, tag.sum(axis=0), 0)
        tag[:, edge] = 0

        # The tag has to fit in the water: move the rest to the other layer. If it doesn't fit
        # there either, it is lost
        too_much = np.maximum(tag - next_water, 0)
        tag += too_much[::-1] - too_much
        gained += np.maximum(-tag, 0).sum(axis=0)
        tag = np.maximum(tag, 0)
        lost += np.maximum(tag - next_water, 0).sum(axis=0)
        tag = np.minimum(tag, next_water)

    # Write a file for each day, in mm
    if start == start.floor("1D"):
        fields = {
            "tagged_precip": tagged,
            "e_track": found,
            "losses": lost,
            "gains": gained,
            "s_track_lower_restart": tag[0],
            "s_track_upper_restart": tag[1],
        }
        grid = {"latitude": latitude, "longitude": longitude}
        output = xr.Dataset(
            {k: (list(grid), v / area) for k, v in fields.items()}, grid
        )
        OUTPUT.mkdir(exist_ok=True)
        output.expand_dims(time=[start]).to_netcdf(
            OUTPUT / f"backtrack_{start:%Y-%m-%dT%H-%M}.nc"
        )
        total = tagged.sum()
        print(f"{start}: found {found.sum():.3g} kg, tagged {total:.3g} kg")
        for accumulated in [tagged, found, lost, gained]:
            accumulated[:] = 0
