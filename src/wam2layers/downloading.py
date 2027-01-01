"""Download the original data, for the scripts of the datasets.

Files that are there already are skipped, so you can stop and continue later. They get another
name until they are complete.
"""

import logging
from pathlib import Path

import pandas as pd
import xarray as xr

from wam2layers.provenance import describe_step
from wam2layers.utils.grid import Box

logger = logging.getLogger(__name__)


def save(data: xr.Dataset, file: str | Path) -> None:
    """Write data that we read from a server, with some compression."""
    partial_file = Path(f"{file}.part")
    encoding = {name: {"zlib": True, "complevel": 1} for name in data.data_vars}
    data.drop_encoding().to_netcdf(partial_file, encoding=encoding)
    partial_file.rename(file)
    logger.info(f"Downloaded {file}")


def has_times(file: Path, times: pd.DatetimeIndex) -> bool:
    """Return whether a file exists, and has all these times. It can be from a shorter period."""
    if not file.exists():
        return False
    with xr.open_dataset(file) as data:
        in_file = data["valid_time" if "valid_time" in data.coords else "time"]
        return bool(times.isin(in_file.values).all())


def retrieve_from_cds(requests: dict[Path, tuple[str, dict]]) -> None:
    """Download files from the Climate Data Store (CDS). Files with the same name are replaced.

    You need an account and a key: https://cds.climate.copernicus.eu/how-to-api. We ask for one
    file at a time, because the CDS can suspend accounts that ask for many at once.

    Arguments:
        requests: for each file, the name of the dataset and what we want from it
    """
    import cdsapi  # only needed for downloading

    for file, (dataset, request) in requests.items():
        cdsapi.Client().retrieve(dataset, request, f"{file}.part")
        Path(f"{file}.part").replace(file)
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
