"""Make the maps of moisture sources for the INSPIRE cases on the examples page.

The WAM2layers output of INSPIRE (Benedict et al., 2026) is in one zip of 1.7 GB on 4TU
(doi:10.4121/0fb9c4e7-5596-4fec-9390-6da856bc3ba5). This reads only the files it needs
from it, with HTTP range requests (about 1 GB, a few minutes), sums the sources over
all days, and saves a map per case next to this script.

uv run --extra viz python docs/examples/inspire_maps.py [folder for the sums]
"""

import io
import sys
import tempfile
import zipfile
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import requests
import xarray as xr

URL = (
    "https://data.4tu.nl/file/0fb9c4e7-5596-4fec-9390-6da856bc3ba5/"
    "2eb7c961-07ed-4abf-8c8b-b65229fef139"
)
HERE = Path(__file__).parent

# The extent of each map, [west, east, south, north], and the INSPIRE sink box
CASES = {
    "Pakistan": ([20, 120, -40, 50], [67, 24, 71, 30]),
    "Australia": ([100, 200, -60, 10], [149, -32, 158, -22]),
    "Scotland": ([-80, 30, 10, 75], [-8, 52, -1, 60]),
}


class HttpFile(io.RawIOBase):
    """A file on a web server, read in parts with range requests."""

    def __init__(self, url):
        self.url, self.pos, self.session = url, 0, requests.Session()
        head = self.session.head(url, allow_redirects=True)
        self.size = int(head.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, buffer):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buffer), self.size) - 1
        headers = {"Range": f"bytes={self.pos}-{end}"}
        for attempt in range(5):  # the server sometimes sends less, or other bytes
            response = self.session.get(self.url, headers=headers)
            content = response.content
            if response.status_code == 206 and len(content) == end - self.pos + 1:
                break
        else:
            raise OSError(f"Could not read bytes {self.pos}-{end} of {self.url}")
        buffer[: len(content)] = content
        self.pos += len(content)
        return len(content)


def summed_sources(archive: zipfile.ZipFile, case: str) -> xr.Dataset:
    """Sum e_track and tagged_precip over all output files of a case, in mm."""
    folder = f"Data4TU/{case}/results WAM2layers/"
    names = sorted(n for n in archive.namelist() if n.startswith(folder + "backtrack_"))
    total = None
    with tempfile.TemporaryDirectory() as tmp:
        for i, name in enumerate(names):
            print(f"{case}: {i + 1}/{len(names)}", flush=True)
            path = Path(tmp) / "day.nc"
            for attempt in range(3):  # the checksum in the zip tells if it went wrong
                try:
                    path.write_bytes(archive.read(name))
                    break
                except zipfile.BadZipFile:
                    print(f"{name} was damaged on the way, reading it again")
            else:
                raise OSError(f"Could not read {name}")
            with xr.open_dataset(path) as ds:
                day = ds[["e_track", "tagged_precip"]].sum("time").load()
            total = day if total is None else total + day
    return total


def plot(sums: xr.Dataset, case: str):
    extent, (west, south, east, north) = CASES[case]
    lon = sums.longitude
    sums = sums.assign_coords(longitude=lon % 360).sortby("longitude")
    sources = sums.e_track.where(sums.e_track > 0)
    area = np.cos(np.deg2rad(sums.latitude))  # cells get smaller towards the poles
    found = (sums.e_track * area).sum() / (sums.tagged_precip * area).sum()
    share = 100 * float(found)
    projection = ccrs.PlateCarree(central_longitude=np.mean(extent[:2]))
    fig, ax = plt.subplots(figsize=(7, 5), subplot_kw={"projection": projection})
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    vmax = float(sources.quantile(0.999))
    mesh = sources.plot.pcolormesh(
        ax=ax,
        transform=ccrs.PlateCarree(),
        cmap="Blues",
        vmin=0,
        vmax=vmax,
        add_colorbar=False,
    )
    ax.add_feature(cfeature.COASTLINE, linewidth=0.6)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3)
    ax.plot(
        [west, east, east, west, west],
        [south, south, north, north, south],
        color="red",
        transform=ccrs.PlateCarree(),
    )
    fig.colorbar(mesh, ax=ax, shrink=0.7, label="moisture source (mm)")
    ax.set_title(f"{case}: sources of the rain in the red box ({share:.0f}% found)")
    fig.savefig(HERE / f"inspire_{case.lower()}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    archive = zipfile.ZipFile(io.BufferedReader(HttpFile(URL), buffer_size=1 << 20))
    for case in CASES:
        path = folder / f"inspire_{case.lower()}_sums.nc"
        if not path.exists():
            summed_sources(archive, case).to_netcdf(path)
        plot(xr.open_dataset(path), case)
