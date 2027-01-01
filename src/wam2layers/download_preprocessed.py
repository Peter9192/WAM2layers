"""Download preprocessed WAM2layers input data

This module provides functionality to download pre-processed data from 4TU based
on a WAM2layers config file. It will read the input date range, and extent of
the tracking domain, and download only the necessary data.

It can be invoked through

    wam2layers download-from-config example-config.yaml

where you replace "example-config.yaml" with your own configuration.
"""

import logging
import subprocess
from datetime import timedelta
from pathlib import Path
from typing import Literal

import xarray as xr

from wam2layers.utils.calendar import cftime_from_iso
from wam2layers.utils.grid import Box, select_domain

logger = logging.getLogger(__name__)

ENDPOINT_HTTP = "https://opendap.4tu.nl/thredds/fileServer/data2/djht/00f7fa45-899e-4573-ae23-234f6c5193d0/1"
ENDPOINT_DAP4 = "dap4://opendap.4tu.nl/thredds/dap4/data2/djht/00f7fa45-899e-4573-ae23-234f6c5193d0/1"


def get_filename(date):
    return f"{date.strftime('%Y-%m-%d')}_fluxes_storages.nc"


def download_http(date, output_dir, bbox: tuple | None = None):
    """Download a file using curl.

    This downloads the entire domain, then crops the domain.
    """
    filename = get_filename(date)
    url = f"{ENDPOINT_HTTP}/{filename}"
    output_file = output_dir / filename
    # If we stop halfway, there is no broken file that looks complete
    partial_file = output_dir / f"{filename}.part"

    # With --fail, curl gives an error instead of saving the error page of the server
    cmd = ["curl", "--fail", "-L", "-o", str(partial_file), url]
    subprocess.run(cmd, check=True)

    if bbox is not None:
        print("Cropping tracking domain...", end=" ", flush=True)
        with xr.open_dataset(partial_file) as ds_full:
            # This automatically closes the file after reading the data
            ds_cropped = select_domain(ds_full, bbox).load()

        # Overwrite the original file
        ds_cropped.to_netcdf(partial_file)
        print("Done")
    partial_file.rename(output_file)


def download_dap4(date, output_dir, bbox: tuple | None = None):
    """Download a file using opendap workaround.

    This can subset the domain on the server, resulting in smaller data
    transfers, but the protocol is less stable.
    """
    filename = get_filename(date)
    url = f"{ENDPOINT_DAP4}/{filename}"
    output_file = output_dir / filename

    ds = xr.open_dataset(url, engine="pydap", decode_times=False)

    # Sanitize attributes
    for attr in list(ds.attrs):
        if attr.startswith("_dap4") or attr == "_NCProperties":
            del ds.attrs[attr]

    if bbox:
        ds = select_domain(ds, bbox)

    ds.to_netcdf(output_file)


def download_from_config(
    *,
    preprocessed_data_folder: Path,
    preprocess_start_date: str,
    preprocess_end_date: str,
    tracking_domain: Box | None = None,
    protocol: Literal["http", "dap4"] = "http",
    crop: bool = True,
):
    """Download preprocessed data (Bakels et al., 2025) from 4TU, for the period in your config file.

    Args:
        preprocessed_data_folder: Folder for the files. It is created if it doesn't exist.
        preprocess_start_date: First day.
        preprocess_end_date: Last day.
        tracking_domain: Only keep this box: west, south, east and north, in degrees.
        protocol: http is simpler, but downloads the full file and crops it afterwards. dap4 can
            crop on the server, but is unstable: the files can have wrong values. It also needs the
            package pydap.
        crop: Whether to crop to the tracking domain, or keep the global extent.
    """
    start_date = cftime_from_iso(preprocess_start_date, "standard")
    end_date = cftime_from_iso(preprocess_end_date, "standard")

    output_dir = preprocessed_data_folder
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading WAM2layers data to {output_dir}")

    bbox = tracking_domain if crop else None
    print(f"Tracking domain: {bbox}")

    if protocol == "dap4":
        # The first part of a variable is right, but later ones can have other values. On 1 January
        # 2027, 85% of the rain on 7 September 2023 was different from the same file with http
        logger.warning(
            "dap4 is unstable. It might not work, or give files with wrong values. Check them, for "
            "example with wam2layers visualize input, or use http"
        )

    current_date = start_date
    while current_date <= end_date:
        print(f"Downloading data for {current_date}")

        if protocol == "http":
            download_http(current_date, output_dir, bbox)
        else:  # protocol == "dap4"
            download_dap4(current_date, output_dir, bbox)

        current_date += timedelta(days=1)
