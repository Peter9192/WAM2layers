"""Download MERRA-2 data on model levels, and prepare it for WAM2layers.

MERRA-2 is the reanalysis of NASA. Its server gives us only the part that we need, but you need an
account: https://urs.earthdata.nasa.gov. Approve the application "NASA GESDISC DATA ARCHIVE" in
your profile there, and put your name and password in the file ~/.netrc:

    machine urs.earthdata.nasa.gov login <name> password <password>

What we need to know about it:
- Every 3 hours there are values at that time, and averages over the time between. We take the
  water from the first, and the transport from the averages. In July 2021 over Europe, the water
  balance closes a quarter better that way than with the mean wind of the start and end.
- Rain and evaporation are averages over an hour, in kg m-2 s-1. Negative evaporation is dew.
- There are two types of rain. We use that of the model, that belongs to its humidity and wind.
  The other one, PRECTOTCORR, is corrected with observations.
- The levels follow the terrain, from the top of the atmosphere at 1 Pa to the surface.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xarray as xr

from wam2layers import preprocessing as wamprep
from wam2layers.downloading import log_download, read_downloads
from wam2layers.provenance import add_dates, describe_step, join_history
from wam2layers.utils.grid import select_domain

CATALOG = "https://cmr.earthdata.nasa.gov/search/granules.json"
FILE = "MERRA-2_{day:%Y-%m-%d}_{part}.nc"
INTERVAL = pd.Timedelta("3h")  # between two times in the data
BOUNDARY = 0.72878581, 7438.803223  # between the layers: factor of surface pressure, Pa
LATITUDE, LONGITUDE = np.linspace(-90, 90, 361), np.arange(-180, 180, 0.625)
PARTS = {  # the collection at NASA, its variables, and their times and levels
    "moments": ("M2I3NVASM", ["QV", "DELP"], "[0:1:7][0:1:71]"),
    "averages": ("M2T3NVASM", ["QV", "DELP", "U", "V"], "[0:1:7][0:1:71]"),
    "surface": ("M2T1NXFLX", ["PRECTOT", "EVAP"], "[0:1:23]"),
}
NAMES = {"QV": "q", "U": "u", "V": "v", "DELP": "thickness"}
NAMES |= {"lat": "latitude", "lon": "longitude", "lev": "level"}
CREDIT = {
    "source": "MERRA-2, https://gmao.gsfc.nasa.gov/gmao-products/merra-2",
    "references": (
        "MERRA-2: https://doi.org/10.1175/JCLI-D-16-0758.1 (paper), and the data of the Global "
        "Modeling and Assimilation Office (GMAO), at the Goddard Earth Sciences Data and "
        "Information Services Center (GES DISC), Greenbelt, MD, USA, {accessed}: "
        "https://doi.org/10.5067/WWQSXQ8IVFW8 (inst3_3d_asm_Nv), "
        "https://doi.org/10.5067/SUOQESM06LPK (tavg3_3d_asm_Nv) and "
        "https://doi.org/10.5067/7MCPBJ41Y0K6 (tavg1_2d_flx_Nx)"
    ),
    "license": "CC BY 4.0, https://creativecommons.org/licenses/by/4.0/",
}


def download(start, end, box, folder):
    """Download what we need of MERRA-2 for a box, with three files for each day.

    You need an account, see the top of this file. A day takes about a minute. Files that are
    there already are skipped.

    Args:
        start, end: such as 2021-07-01 and 2021-07-15. We download whole days
        box: west, south, east and north. It can't cross the antimeridian yet
        folder: where to put the files
    """
    settings = dict(locals())
    west, south, east, north = box
    if west > east:
        raise ValueError(f"We can't download a box across the antimeridian yet: {box}")
    files = {
        Path(folder, FILE.format(day=day, part=part)): (day, *details)
        for day in pd.date_range(start[:10], end[:10])
        for part, details in PARTS.items()
    }
    missing = {file: x for file, x in files.items() if not file.exists()}
    if not missing:
        return
    log_download(folder, "merra2.download", **settings)

    # The server wants the numbers of the rows and columns: [first:step:last]
    rows = np.flatnonzero((south <= LATITUDE) & (north >= LATITUDE))
    columns = np.flatnonzero((west <= LONGITUDE) & (east >= LONGITUDE))
    rows, columns = (f"[{x[0]}:1:{x[-1]}]" for x in (rows, columns))
    server = requests.Session()  # it reads ~/.netrc, and remembers that we logged in
    for file, (day, collection, variables, times) in missing.items():
        parts = [f"/{name}{times}{rows}{columns}" for name in variables]
        parts += [f"/lat{rows}", f"/lon{columns}", "/time"]
        url = find_file(server, collection, day) + ".dap.nc4"
        answer = server.get(url, params={"dap4.ce": ";".join(parts)}, timeout=600)
        answer.raise_for_status()
        partial_file = Path(f"{file}.part")
        partial_file.write_bytes(answer.content)
        partial_file.rename(file)


def find_file(server, collection, day):
    """Return the address of the file with one day of a collection."""
    period = f"{day:%Y-%m-%d}T01:00:00Z,{day:%Y-%m-%d}T02:00:00Z"
    search = {"short_name": collection, "version": "5.12.4", "temporal": period}
    answer = server.get(CATALOG, params=search, timeout=60)
    answer.raise_for_status()
    [file] = answer.json()["feed"]["entry"]
    [url] = [
        x["href"] for x in file["links"] if x["href"].startswith("https://opendap")
    ]
    return url


def read(folder, day, part, box=None):
    """Return a day of one of the PARTS, with our names."""
    data = xr.open_dataset(Path(folder, FILE.format(day=day, part=part)))
    names = [*data.variables, *data.dims]
    data = data.rename({old: new for old, new in NAMES.items() if old in names})
    return select_domain(data.sortby("latitude", ascending=False), box).load()


def integrate(on_levels, boundary):
    """Return the water in two layers, and its transport with the wind if we have that."""
    bottom = 1 + on_levels.thickness.cumsum("level")  # the top is at 1 Pa
    top = bottom - on_levels.thickness
    surface_pressure = bottom.isel(level=-1)
    factor, offset = boundary
    if "u" not in on_levels:
        on_levels = on_levels.assign(u=0, v=0)
    return wamprep.levels_to_layers(
        on_levels, top, bottom, factor * surface_pressure + offset
    )


def preprocess(start, end, box, folder, *, boundary=BOUNDARY):
    """Return the water in two layers and everything that moves it, as input for the tracking.

    There is no liquid water and ice in it, only water vapour.

    Args:
        start, end: first and last time, such as 2021-07-01 and 2021-07-15T06:00
        box: west, south, east and north. Or None, for everything in the files
        folder: with the files of `download`
        boundary: between the layers, as a factor of the surface pressure, plus an offset in Pa
    """
    settings = dict(locals())
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    moments, averages, surface = [], [], []
    for day in pd.date_range(start.floor("D"), end):
        moments.append(integrate(read(folder, day, "moments", box), boundary))
        averages.append(integrate(read(folder, day, "averages", box), boundary))
        surface.append(read(folder, day, "surface", box))
    layers = xr.concat(moments, "time").sel(time=slice(start, end))

    # Averages have the time in the middle, and we need the end of each interval. The transport
    # and rain before the first time are not in the period, so they are NaN
    transport = xr.concat(averages, "time")
    transport["time"] = transport.time + INTERVAL / 2
    transport = transport.sel(time=transport.time > start).reindex(time=layers.time)
    hours = xr.concat(surface, "time").sel(time=slice(start, end))
    hours = hours.resample(time=INTERVAL, label="right").mean()
    hours = hours.reindex(time=layers.time)
    layers = layers.assign(
        fx=transport.fx,
        fy=transport.fy,
        # Negative evaporation is dew, which we add to the rain
        precip=hours.PRECTOT - hours.EVAP.clip(max=0),
        evap=hours.EVAP.clip(min=0),
    )
    wam_input = wamprep.close_balance(layers)

    downloads = read_downloads(folder)
    wam_input = wamprep.apply_conventions(
        wam_input,
        title="MERRA-2 data on model levels",
        credit=add_dates(CREDIT, downloads),
        history=join_history(downloads, describe_step("merra2.preprocess", **settings)),
    )
    wamprep.check_input(wam_input, box)
    return wam_input
