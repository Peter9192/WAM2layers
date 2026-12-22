# /// script
# dependencies = ["pandas"]
# ///
"""Download forcing for WAM2layers that is ready to use, made from ERA5 for 1941 to 2024.

    python forcing/preprocessed_era5.py 2021-07-01 2021-07-15 forcing_data

This has a resolution of 0.5 degrees, and covers the globe from 80 degrees north to 70 degrees
south: about 120 MB per day. If you use it, please cite Bakels et al. (2025),
https://doi.org/10.4121/00f7fa45-899e-4573-ae23-234f6c5193d0
"""

import sys
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

URL = "https://opendap.4tu.nl/thredds/fileServer/data2/djht/00f7fa45-899e-4573-ae23-234f6c5193d0/1"


def download(first_day, last_day, forcing_folder):
    Path(forcing_folder).mkdir(parents=True, exist_ok=True)
    for day in pd.date_range(first_day, last_day):
        file = f"{day:%Y-%m-%d}_fluxes_storages.nc"
        if not Path(forcing_folder, file).exists():
            print(file, flush=True)
            # Rename when it is complete, so that you can always run this again
            unfinished, _ = urlretrieve(f"{URL}/{file}", Path(forcing_folder, "unfinished"))
            Path(unfinished).rename(Path(forcing_folder, file))


if __name__ == "__main__":
    download(*sys.argv[1:])
