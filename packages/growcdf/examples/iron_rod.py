"""Simulate how an iron rod cools down. Halfway the computer stops; just start it again."""

import tempfile
from pathlib import Path

import numpy as np
import xarray as xr

import growcdf

DIFFUSIVITY = 2.3e-5  # of iron [m2/s]
x = np.linspace(0, 0.5, 51)  # [m]


def simulate(path, minutes, stop_after=None):
    """Write the temperature every minute. Continues if the file is there already."""
    if path.exists():
        with xr.open_dataset(path) as last:
            minute, temperature = last.minute[-1].item(), last.temperature[-1].values
        print(f"  continue at minute {minute}, where the middle is {temperature[25]:.1f} degrees")
    else:
        minute, temperature = 0, np.where(abs(x - 0.25) < 0.1, 500.0, 20.0)

    with growcdf.Writer(path, dim="minute") as output:
        while minute < minutes:
            for _ in range(60):
                bend = np.diff(temperature, 2) / (x[1] - x[0]) ** 2
                temperature[1:-1] += DIFFUSIVITY * bend
            minute += 1
            coords = {"minute": [minute], "x": x}
            output.append(xr.Dataset({"temperature": (("minute", "x"), [temperature])}, coords))
            if minute == stop_after:
                raise KeyboardInterrupt


with tempfile.TemporaryDirectory() as folder:
    at_once, in_parts = Path(folder, "at_once.nc"), Path(folder, "in_parts.nc")
    print("Without interruption")
    simulate(at_once, 60)
    print("With an interruption")
    try:
        simulate(in_parts, 60, stop_after=25)
    except KeyboardInterrupt:
        print("  stopped!")
    simulate(in_parts, 60)
    with xr.open_dataset(at_once) as a, xr.open_dataset(in_parts) as b:
        print(f"  {b.sizes['minute']} minutes in the file; the same result: {a.identical(b)}")

    with xr.open_dataset(at_once) as ds:
        again = ds.isel(minute=[30]).load()
    try:
        growcdf.append(again, at_once, dim="minute")
    except growcdf.AppendError as error:
        print(f"Adding a minute twice: {error}".replace(folder + "/", ""))
