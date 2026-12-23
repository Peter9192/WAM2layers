"""What to tag: where (`region`) and when (`during`). Multiply them for a tag."""

import struct
from pathlib import Path

import numpy as np
import xarray as xr

FINE = 10  # a cell on the border of a shape is judged by 10 x 10 points


def region(where, grid):
    """The part of each cell in the region, 0 to 1, on the grid of any dataset.

    where: a box [west, south, east, north] that takes the cells with their centre in it
    (west > east crosses the date line), a shapefile, or a mask on the same grid (a
    netCDF file or an array).
    """
    lat, lon = grid.latitude, grid.longitude
    if isinstance(where, (list, tuple)):
        west, south, east, north = where
        width = east - west if east - west >= 360 else (east - west) % 360
        inside = (lat >= south) & (lat <= north) & ((lon - west) % 360 <= width)
        mask = inside.astype(float)
    elif str(where).endswith(".shp"):
        mask = part_inside(outlines(where), lat, lon)
    else:
        if not isinstance(where, xr.DataArray):
            with xr.open_dataarray(where) as file:
                where = file.load()
        mask = where.fillna(0).astype(float).sortby(["latitude", "longitude"])
        try:
            near = dict(method="nearest", tolerance=1e-3)
            mask = mask.sel(latitude=lat, longitude=lon, **near)
        except KeyError as error:
            raise ValueError(
                "The region should have the same grid as the data"
            ) from error
        mask = mask.assign_coords(latitude=lat, longitude=lon)
    if not mask.any():
        raise ValueError("The region has no cells in this grid")
    return mask.transpose(..., "latitude", "longitude").rename("region")


def outlines(path):
    """All rings of the polygons in a shapefile, as arrays of x and y.

    Written from the ESRI Shapefile Technical Description (1998), so that a region
    doesn't need geopandas and its large libraries.
    """
    projection = Path(path).with_suffix(".prj")
    if projection.exists() and projection.read_text().startswith("PROJCS"):
        raise ValueError(
            f"{path} isn't in degrees; convert it to longitude and latitude"
        )
    data, at, rings = Path(path).read_bytes(), 100, []
    while at < len(data):
        size = struct.unpack(">i", data[at + 4 : at + 8])[0] * 2
        kind = struct.unpack("<i", data[at + 8 : at + 12])[0]
        if kind not in (
            0,
            5,
            15,
            25,
        ):  # nothing, or polygons (with heights or measures)
            raise ValueError(f"{path} has other shapes than polygons")
        if kind:
            parts, points = struct.unpack("<2i", data[at + 44 : at + 52])
            first = np.frombuffer(data, "<i4", parts, at + 52)
            xy = np.frombuffer(data, "<f8", 2 * points, at + 52 + 4 * parts)
            rings += np.split(xy.reshape(-1, 2), first[1:])
        at += 8 + size
    return rings


def part_inside(rings, latitude, longitude):
    """The part of each cell inside the rings; a ring within a ring is a hole.

    A point is inside if a line to the east crosses the rings an odd number of times.
    """
    offsets = (np.arange(FINE) + 0.5) / FINE - 0.5
    lat, lon = (
        (x.values[:, None] + offsets * abs(np.gradient(x.values))[:, None]).ravel()
        for x in (latitude, longitude)
    )
    x0, y0, x1, y1 = np.concatenate([np.c_[r[:-1], r[1:]] for r in rings]).T
    inside = np.zeros((len(lat), len(lon)))
    for j, y in enumerate(lat):
        hit = (y0 > y) != (y1 > y)
        x = x0[hit] + (y - y0[hit]) / (y1[hit] - y0[hit]) * (x1[hit] - x0[hit])
        inside[j] = (len(x) - np.searchsorted(np.sort(x), lon, side="right")) % 2
    shape = len(latitude), FINE, len(longitude), FINE
    coords = dict(latitude=latitude, longitude=longitude)
    mean = inside.reshape(shape).mean((1, 3))
    return xr.DataArray(mean, coords, dims=("latitude", "longitude"))


def during(forcing, start=None, stop=None):
    """1 for the intervals that lie between start and stop, else 0 [time].

    A label is the end of its interval, so start itself isn't one of them. start and stop
    are times such as "2022-08-31T12"; without them, everything counts.
    """
    time = forcing.time
    ends = time.values
    begins = np.concatenate([ends[:1] - (ends[1] - ends[0]), ends[:-1]])
    keep = np.ones(len(ends), bool)
    if start is not None:
        keep &= begins >= like(start, ends[0])
    if stop is not None:
        keep &= ends <= like(stop, ends[0])
    if not keep.any():
        raise ValueError(
            f"No times between {start} and {stop}: {ends[0]} to {ends[-1]}"
        )
    return xr.DataArray(keep.astype(float), {"time": time}, name="during")


def like(moment, example):
    """The moment in the calendar of the data, which may have no leap days."""
    moment = np.datetime64(moment)
    if isinstance(example, np.datetime64):
        return moment
    moment = moment.astype("datetime64[s]").item()
    names = ("year", "month", "day", "hour", "minute", "second")
    return example.replace(microsecond=0, **{n: getattr(moment, n) for n in names})
