"""Get two weeks of July 1998 over West Africa: ERA5 in two layers on 0.5°, from 4TU.

uv run assumptions/get_volta_1998.py ../data-stress/volta-1998.nc

The original data of this example, on 22 levels and 0.25°, couldn't be downloaded on 1 January 2027: the
server of 4TU lists the files, but answers "Permission denied". This is the global input that the
makers of WAM2layers prepared from ERA5: https://doi.org/10.4121/00f7fa45-899e-4573-ae23-234f6c5193d0
"""

import sys
import time as clock

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers.io import add_transport, in_box

FOLDER = "https://opendap.4tu.nl/thredds/dodsC/data2/djht/00f7fa45-899e-4573-ae23-234f6c5193d0/1"
BOX = [-30, 0, 40, 40]


def read(url, attempts=10):
    """Return the part in the box. The server often fails, so try again after some time."""
    for attempt in range(attempts):
        try:
            # It fails most on the times, so we don't ask for them: these files are hourly
            data = xr.open_dataset(
                url, decode_times=False, drop_variables=["time", "number"], cache=False
            )
            rows, columns = (np.flatnonzero(x) for x in in_box(data, BOX))
            return data.isel(
                latitude=slice(rows[0], rows[-1] + 1),
                longitude=slice(columns[0], columns[-1] + 1),
            ).load()
        except (RuntimeError, OSError, IndexError) as error:
            print(f"trying again: {error}", flush=True)
            clock.sleep(2**attempt)
    raise RuntimeError(f"Can't read {url}")


days = []
for day in pd.date_range("1998-07-01", "1998-07-15"):
    data = read(f"{FOLDER}/{day:%Y-%m-%d}_fluxes_storages.nc")
    days.append(data.assign_coords(time=pd.date_range(day, periods=24, freq="h")))
    print(day, flush=True)

# These are files of an older version, without the vertical flux
wam_input = add_transport(xr.concat(days, "time"))
wam_input = wam_input.assign_coords(layer=["lower", "upper"])
wam_input.drop_vars("time_bnds").astype("float32").to_netcdf(sys.argv[1])
