"""B. What is in the vertical flux, and how much exchange can we see? The basis of kvf.

uv run assumptions/b_vertical_flux.py eifel-short          # or africa

In the model, the vertical flux is what closes the water balance of both layers. ERA5 also has the
vertical wind, so there is a second estimate: the humidity at the boundary, times how fast the air
moves through it. The boundary itself moves and slopes as well, because it follows the surface.
"""

import sys

import numpy as np
import pandas as pd
import xarray as xr
from common import (
    CASES,
    GRAVITY,
    USUAL_BOUNDARY,
    find_boundary,
    make_coarser,
    read_hour,
    read_intervals,
)

from wam2layers.utils.grid import get_cell_sizes, select_domain

case_name = sys.argv[1]
case = CASES[case_name]


def at_boundary(field, data, pressure):
    """Return a profile at some pressure: a straight line between the middle of two levels."""
    centre = ((data.top + data.bottom) / 2).sel(level=field.level).values
    target = pressure.values[:, None]
    k = np.clip((centre < target).sum(axis=1, keepdims=True), 1, centre.shape[1] - 1)
    p0, p1, x0, x1 = (
        np.take_along_axis(x, j, 1)[:, 0]
        for x in [centre, field.values]
        for j in [k - 1, k]
    )
    return x0 + (pressure.values - p0) / (p1 - p0) * (x1 - x0)


def flux_from_wind(hour):
    """Return the water that the vertical wind moves down through the boundary [kg m-2 s-1]."""
    data = read_hour(case_name, hour).isel(time=[0])
    w = xr.open_dataarray(case["folder"] / "ERA5_w.nc").sel(valid_time=[hour])
    w = select_domain(w, case["box"]).rename(valid_time="time", model_level="level")
    pressure = find_boundary(data, USUAL_BOUNDARY)
    q, u, v = (at_boundary(data[x].sel(level=w.level), data, pressure) for x in "quv")
    sinking = at_boundary(w, data, pressure)  # Pa/s, positive downward
    _, dy, dx = get_cell_sizes(data)
    slope_y, slope_x = np.gradient(pressure.values[0])
    following = u * slope_x / dx - v * slope_y / dy  # rows go from north to south
    return pressure, q, sinking - following


noisy, rows, both = [], [], []
start, end = pd.Timestamp("2021-07-13T02"), pd.Timestamp("2021-07-13T12")
for previous, hour, _, inputs in read_intervals(case_name, {"usual": {}}):
    before, after = sorted([previous, hour])
    wam_input = inputs["usual"].isel(time=1)
    fz = wam_input.fz[1:-1, 1:-1] * 3600  # mm per hour, positive downward
    row = {"hour": after.hour, "mean |fz|": float(abs(fz).mean())}
    for cells in [2, 4, 12]:  # in blocks of 0.5, 1 and 3 degrees, errors partly cancel
        block = make_coarser(fz, cells)
        row[f"|fz| of blocks of {cells / 4}°"] = float(abs(block).mean())
    rows.append(row)
    noisy.append(fz.values)
    if start <= before and after <= end:
        p0, q0, w0 = flux_from_wind(before)
        p1, q1, w1 = flux_from_wind(after)
        moving = (p1.values - p0.values) / 3600
        down = ((q0 + q1) / 2 * ((w0 + w1) / 2 - moving) / GRAVITY)[
            0, 1:-1, 1:-1
        ] * 3600
        both.append((after, fz.values, down))

table = pd.DataFrame(rows)
print("Mean size of the vertical flux [mm per hour], for each hour of the day")
print(table.groupby("hour").mean().round(3).to_string())
print("All hours:", table.drop(columns="hour").mean().round(3).to_dict())
fluxes = np.stack(noisy[:: 1 if not case["backward"] else -1])
days = fluxes[: len(fluxes) // 3 * 3].reshape(-1, 3, *fluxes.shape[1:]).mean(axis=1)
print("After averaging 3 hours:", round(float(abs(days).mean()), 3))

print("\nCompared with the vertical wind of ERA5, one night")
lines = []
for hour, fz, down in sorted(both, key=lambda x: x[0]):
    lines.append(
        {
            "hour": hour.hour,
            "|fz|": abs(fz).mean(),
            "|wind|": abs(down).mean(),
            "correlation": np.corrcoef(fz.ravel(), down.ravel())[0, 1],
            "|difference|": abs(fz - down).mean(),
        }
    )
print(pd.DataFrame(lines).round(3).to_string(index=False))

# If water goes up in one part of a block and down in another, that is an exchange that a model with cells of the
# size of that block doesn't see. In the model, kvf times the net flux moves extra in both directions.
# So this is the kvf that would replace the exchange by the winds that we do see
print("\nExchange that larger cells don't see, as a factor of their net flux")
lines = []
for cells in [2, 4, 6, 12]:
    line = {"cells (°)": cells / 4}
    for name, k in [("from fz", 1), ("from the wind", 2)]:
        net = extra = 0
        for item in both:
            field = xr.DataArray(item[k], dims=["latitude", "longitude"])
            up, down = (
                make_coarser(x, cells) for x in [-field.clip(max=0), field.clip(min=0)]
            )
            net += float(abs(down - up).mean())
            extra += float(np.minimum(up, down).mean())
        line[name] = extra / net
    lines.append(line)
print(pd.DataFrame(lines).round(2).to_string(index=False))
