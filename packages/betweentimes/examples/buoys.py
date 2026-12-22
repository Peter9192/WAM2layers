"""Buoys drift in the sea for two days. Can we find back where they started?

The current is known every three hours, in a file per day. The buoys move in steps of 5 minutes.
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from betweentimes import from_files

HOUR = pd.Timedelta("1h")


def write_currents(folder):
    """A tide that turns twice a day, on top of an eddy of 100 km."""
    km = np.arange(0.0, 101, 5)
    y, x = np.meshgrid(km / 100 * np.pi, km / 100 * np.pi, indexing="ij")
    for day in pd.date_range("2024-06-01", periods=3):
        times = pd.date_range(day, periods=8, freq="3h")
        tide = np.sin(2 * np.pi * ((times - pd.Timestamp("2024-06-01")) / HOUR).values / 12.4)
        u = -2 * np.sin(x) * np.cos(y) + 1.5 * tide[:, None, None]  # [km/h]
        v = 2 * np.cos(x) * np.sin(y) + 0.5 * tide[:, None, None]
        dims = "time", "y", "x"
        ds = xr.Dataset({"u": (dims, u), "v": (dims, v)}, {"time": times, "y": km, "x": km})
        ds.to_netcdf(folder / f"currents_{day:%Y%m%d}.nc")


def drift(current, x, y, start, end):
    """Move the buoys from start to end, which can be earlier than start."""
    dt = pd.Timedelta("5min") * (1 if end > start else -1)
    t = start
    while t != end:
        for part in 0.5, 1.0:  # first half a step, to find the current in the middle of it
            now = current(t if part == 0.5 else t + dt / 2)
            at = {"x": xr.DataArray(x if part == 0.5 else xm), "y": xr.DataArray(y if part == 0.5 else ym)}
            here = now.interp(at)
            xm = x + here.u.values * part * (dt / HOUR)
            ym = y + here.v.values * part * (dt / HOUR)
        x, y, t = xm, ym, t + dt
    return x, y


with tempfile.TemporaryDirectory() as folder:
    write_currents(Path(folder))
    files = sorted(Path(folder).glob("*.nc"))
    start, end = pd.Timestamp("2024-06-01 01:00"), pd.Timestamp("2024-06-03 01:00")
    x0, y0 = np.array([30.0, 50, 70]), np.array([50.0, 30, 60])

    for method in "linear", "previous":
        with from_files(files, method=method) as current:
            x1, y1 = drift(current, x0, y0, start, end)
            x2, y2 = drift(current, x1, y1, end, start)
        print(f"Current between the times in the files: {method}")
        for i in range(3):
            print(
                f"  buoy {i}: from ({x0[i]:.1f}, {y0[i]:.1f}) to ({x1[i]:5.1f}, {y1[i]:5.1f}) km, "
                f"and back to ({x2[i]:.1f}, {y2[i]:.1f})"
            )
