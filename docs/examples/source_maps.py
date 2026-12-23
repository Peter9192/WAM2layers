"""Make the maps of moisture sources on the examples page, from published output.

- INSPIRE (Benedict et al., 2026): the WAM2layers output is in one zip of 1.7 GB on 4TU
  (doi:10.4121/0fb9c4e7-5596-4fec-9390-6da856bc3ba5). Only the files of the tracking
  are read from it, with HTTP range requests (about 1 GB, a few minutes).
- July 2021 (Fohrmann et al., 2026): the tracking on ICON-DREAM, in a zip of 10.6 GB
  on Zenodo (doi:10.5281/zenodo.19818501), of which 26 MB is read.
- Tibetan Plateau (Li et al., 2024): maps of the sources on Zenodo
  (doi:10.5281/zenodo.12780143), 0.2 MB each.

The sums are kept in a folder, so that the maps can be made again without the
downloads. The maps are saved next to this script.

uv run --extra viz python docs/examples/source_maps.py [folder for the sums]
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

HERE = Path(__file__).parent
INSPIRE = (
    "https://data.4tu.nl/file/0fb9c4e7-5596-4fec-9390-6da856bc3ba5/"
    "2eb7c961-07ed-4abf-8c8b-b65229fef139"
)
FOHRMANN = "https://zenodo.org/records/19818502/files/july21_sm_storyline.zip"
LI = "https://zenodo.org/records/12780143/files/"

# Output in a zip: the folder of the tracking output, the extent of the map
# [west, east, south, north], and the tagging box (None: outline the tagged rain)
FROM_ZIPS = {
    "inspire_pakistan": (
        INSPIRE,
        "Data4TU/Pakistan/results WAM2layers/",
        [20, 120, -40, 50],
        [67, 24, 71, 30],
    ),
    "inspire_australia": (
        INSPIRE,
        "Data4TU/Australia/results WAM2layers/",
        [100, 200, -60, 10],
        [149, -32, 158, -22],
    ),
    "inspire_scotland": (
        INSPIRE,
        "Data4TU/Scotland/results WAM2layers/",
        [-80, 30, 10, 75],
        [-8, 52, -1, 60],
    ),
    "july2021_icon_dream": (
        FOHRMANN,
        "july21_sm_storyline/icon-dream/tracking/",
        [-80, 60, 25, 65],
        None,
    ),
}

# Maps of the sources, at 0.25 degrees and hourly, on a 1 degree grid
LI_BASINS = {"YB": "Yarlung Zangbo basin", "UTB": "upper Tarim basin"}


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


def summed_sources(url: str, folder: str) -> xr.Dataset:
    """Sum e_track and tagged_precip over all output files in a folder of a zip, in mm."""
    archive = zipfile.ZipFile(io.BufferedReader(HttpFile(url), buffer_size=1 << 20))
    names = sorted(n for n in archive.namelist() if n.startswith(folder + "backtrack_"))
    total = None
    with tempfile.TemporaryDirectory() as tmp:
        for i, name in enumerate(names):
            print(f"{folder}: {i + 1}/{len(names)}", flush=True)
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


def source_map(ax, sources, extent, tagged=None, box=None):
    """Draw the sources on a map, with the tagging box or the outline of the rain."""
    sources = sources.assign_coords(longitude=sources.longitude % 360)
    sources = sources.sortby("longitude")
    sources = sources.where(sources > 0)
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    mesh = sources.plot.pcolormesh(
        ax=ax,
        transform=ccrs.PlateCarree(),
        cmap="Blues",
        vmin=0,
        vmax=float(sources.quantile(0.999)),
        add_colorbar=False,
    )
    ax.add_feature(cfeature.COASTLINE, linewidth=0.6)
    ax.add_feature(cfeature.BORDERS, linewidth=0.3)
    if box is not None:
        west, south, east, north = box
        ax.plot(
            [west, east, east, west, west],
            [south, south, north, north, south],
            color="red",
            transform=ccrs.PlateCarree(),
        )
    elif tagged is not None:
        (tagged > 0).astype(float).plot.contour(
            ax=ax, levels=[0.5], colors="red", transform=ccrs.PlateCarree()
        )
    return mesh


def figure_size(extent, width=7):
    """A figure as wide as the page, as high as the map needs, with room for the bar."""
    west, east, south, north = extent
    return width, width * (north - south) / (east - west) + 1.2


def projection(extent):
    return {"projection": ccrs.PlateCarree(central_longitude=np.mean(extent[:2]))}


def colorbar(fig, ax, mesh):
    fig.colorbar(
        mesh,
        ax=ax,
        orientation="horizontal",
        shrink=0.6,
        pad=0.04,
        label="moisture source (mm)",
    )


def plot_tracking(sums: xr.Dataset, name: str):
    """A map of the sources of one tracking run, and how much of the rain was found."""
    _, _, extent, box = FROM_ZIPS[name]
    area = np.cos(np.deg2rad(sums.latitude))  # cells get smaller towards the poles
    found = (sums.e_track * area).sum() / (sums.tagged_precip * area).sum()
    fig, ax = plt.subplots(figsize=figure_size(extent), subplot_kw=projection(extent))
    mesh = source_map(ax, sums.e_track, extent, sums.tagged_precip, box)
    colorbar(fig, ax, mesh)
    ax.set_title(f"Sources of the rain in red ({100 * float(found):.0f}% found)")
    fig.savefig(HERE / f"{name}.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def plot_li(folder: Path):
    """The sources of the rain in July 2022 in two basins on the Tibetan Plateau."""
    extent = [50, 110, 15, 50]
    width, height = figure_size(extent, width=4.5)
    fig, axes = plt.subplots(
        1, 2, figsize=(2 * width, height), subplot_kw=projection(extent)
    )
    for ax, (basin, title) in zip(axes, LI_BASINS.items()):
        filename = f"wam2_source_contribution_mm_{basin}_025_t1.nc"
        path = folder / filename
        if not path.exists():
            path.write_bytes(requests.get(LI + filename, timeout=60).content)
        sources = xr.open_dataset(path).moisture_contribution_mm
        mesh = source_map(ax, sources, extent)
        colorbar(fig, ax, mesh)
        ax.set_title(f"Sources of the rain in the\n{title}")
    fig.savefig(HERE / "tibetan_plateau.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    for name, (url, tracking, _, _) in FROM_ZIPS.items():
        path = folder / f"{name}_sums.nc"
        if not path.exists():
            summed_sources(url, tracking).to_netcdf(path)
        plot_tracking(xr.open_dataset(path), name)
    plot_li(folder)
