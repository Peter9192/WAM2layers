"""Download the original data, for the scripts of the datasets.

Files that are there already are skipped, so you can stop and continue later. They get another
name until they are complete.
"""

import logging
from pathlib import Path

import numpy as np
import xarray as xr

from wam2layers.provenance import describe_step
from wam2layers.utils.grid import Box, ensure_longitude_range, in_box

logger = logging.getLogger(__name__)


def save(data: xr.Dataset, file: str | Path) -> None:
    """Write data that we read from a server, with some compression."""
    partial_file = Path(f"{file}.part")
    encoding = {name: {"zlib": True, "complevel": 1} for name in data.data_vars}
    data.drop_encoding().to_netcdf(partial_file, encoding=encoding)
    partial_file.rename(file)
    logger.info(f"Downloaded {file}")


def read_box(data: xr.Dataset | xr.DataArray, box: Box) -> xr.Dataset | xr.DataArray:
    """Return the part of data on a server that is in a box (west, south, east, north).

    Longitudes can go from 0 to 360, and then the box can be in two pieces. We ask for blocks
    instead of loose columns, because each of those would be a request to the server.
    """
    rows, columns = (np.flatnonzero(inside) for inside in in_box(data, box))
    latitude = slice(rows[0], rows[-1] + 1)
    pieces = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
    blocks = [
        data.isel(latitude=latitude, longitude=slice(x[0], x[-1] + 1)).load()
        for x in pieces
    ]
    return ensure_longitude_range(xr.concat(blocks, "longitude"))


def retrieve_from_cds(
    requests: dict[str, tuple[str, dict]], folder: str | Path, step: str, /, **settings
) -> None:
    """Download files from the Climate Data Store (CDS), except those that are there already.

    You need an account and a key: https://cds.climate.copernicus.eu/how-to-api. We ask for one
    file at a time, because the CDS can suspend accounts that ask for many at once.

    Arguments:
        requests: for each file, the name of the dataset and what we want from it
        folder, step, settings: for the history, see `log_download`
    """
    import cdsapi  # only needed for downloading

    missing = {file: r for file, r in requests.items() if not Path(file).exists()}
    if not missing:
        return
    log_download(folder, step, **settings)
    for file, (dataset, request) in missing.items():
        cdsapi.Client().retrieve(dataset, request, f"{file}.part")
        Path(f"{file}.part").rename(file)
        logger.info(f"Downloaded {file}")


def cds_area(box: Box) -> list[float]:
    """Return a box (west, south, east, north) in the order of the Climate Data Store."""
    west, south, east, north = box
    if east < west:  # across the antimeridian
        east += 360
    return [north, west, south, east]


def log_download(folder: str | Path, step: str, /, **settings) -> None:
    """Write in the folder that we downloaded something, for the history of the results."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    with open(Path(folder) / "history.txt", "a", encoding="utf-8") as file:
        file.write(describe_step(step, **settings) + "\n")


def read_downloads(folder: str | Path) -> str:
    """Return the history of the downloads in a folder, or nothing if we don't know it."""
    file = Path(folder) / "history.txt"
    return file.read_text(encoding="utf-8").strip() if file.exists() else ""
