"""Longitude goes around, but the axis of a dataset has two ends. These functions hide that."""

from typing import TypeVar

import numpy as np
import xarray as xr

Data = TypeVar("Data", xr.Dataset, xr.DataArray)

# Longitudes that are less than this apart (in degrees) are the same; about 10 cm. Coordinates
# are often stored in single precision, and then 0.1 is not exactly 0.1.
TOLERANCE = 1e-6


def wrap(lon, west: float = -180):
    """Express longitudes as numbers from `west` up to, but not including, `west` + 360."""
    return (lon - west) % 360 + west


def select(
    data: Data, west: float, south: float, east: float, north: float, relabel: bool = True
) -> Data:
    """Select a box, including its edges.

    It doesn't matter if longitudes are from -180 to 180 or from 0 to 360, in the data or in the
    box, or if latitudes increase or decrease. If `west` is larger than `east`, the box crosses
    the date line (or the prime meridian, for longitudes from 0 to 360).

    The result always starts in the west, and has the latitudes in the original order.

    Args:
        relabel: let the longitudes increase through the box, starting between `west` and
            `west` + 360. Most plots and interpolations need that. Otherwise the longitudes
            keep the values that they have in the data.
    """
    lon, lat = _coordinate(data, "longitude"), _coordinate(data, "latitude")
    result = _from_west_to_east(data, lon, west, _width(west, east), relabel)
    in_box = (lat >= south - TOLERANCE) & (lat <= north + TOLERANCE)
    result = result.isel({lat.name: _as_slice(np.flatnonzero(in_box))})
    if 0 in (result.sizes[lon.name], result.sizes[lat.name]):
        raise ValueError(
            f"There is no data in this box. Longitudes are from {lon.values.min()} to "
            f"{lon.values.max()}, latitudes from {lat.values.min()} to {lat.values.max()}."
        )
    return result


def start_at(data: Data, west: float, relabel: bool = True) -> Data:
    """Move the edge of the map: the first longitude will be the first one from `west`."""
    return _from_west_to_east(data, _coordinate(data, "longitude"), west, 360, relabel)


def mask(data: Data, west: float, south: float, east: float, north: float) -> xr.DataArray:
    """True for the grid points in a box, with the dimensions (latitude, longitude)."""
    lon, lat = _coordinate(data, "longitude"), _coordinate(data, "latitude")
    in_lat = (lat >= south - TOLERANCE) & (lat <= north + TOLERANCE)
    return in_lat & (_distance(lon, west) <= _width(west, east) + TOLERANCE)


def goes_around(data: Data) -> bool:
    """Whether the data goes around the world, so the last longitude is next to the first."""
    lon = np.sort(wrap(_coordinate(data, "longitude").values.astype(float)))
    if lon.size < 2:
        return False
    steps = np.diff(lon, append=lon[0] + 360)
    steps = steps[steps > TOLERANCE]
    return bool(steps.max() < 1.5 * np.median(steps))


def add_halo(data: Data, width: int = 1) -> Data:
    """Repeat some columns of global data on the other side, with longitudes that continue.

    Then interpolation and differences also work at the edge of the map.
    """
    if not goes_around(data):
        raise ValueError("The data doesn't go around the world.")
    lon = _coordinate(data, "longitude")
    index = np.arange(-width, lon.size + width)
    turns = index // lon.size * np.sign(lon.values[-1] - lon.values[0])
    index = index % lon.size
    values = lon.values[index] + 360 * turns
    return data.isel({lon.name: index}).assign_coords({lon.name: (lon.name, values, lon.attrs)})


def _from_west_to_east(data, lon, west, width, relabel):
    distance = _distance(lon, west).values
    order = np.argsort(distance, kind="stable")
    # Some datasets have both 0 and 360, which are the same place
    again = np.diff(distance[order], prepend=-1) < TOLERANCE
    order = order[~again & (distance[order] <= width + TOLERANCE)]
    data = data.isel({lon.name: _as_slice(order)})
    if relabel:
        old = lon.values[order]
        turns = np.round((west + distance[order] - old) / 360)
        data = data.assign_coords({lon.name: (lon.name, old + 360 * turns, lon.attrs)})
    return data


def _distance(lon, west):
    """How far to go east from `west` to get to each longitude."""
    return (lon.astype(float) - west + TOLERANCE) % 360 - TOLERANCE


def _width(west, east):
    return east - west if 0 <= east - west <= 360 else (east - west) % 360


def _as_slice(index):
    """Use a slice if possible: that reads faster from a file, and doesn't make a copy."""
    if index.size and np.all(np.diff(index) == 1):
        return slice(int(index[0]), int(index[-1]) + 1)
    return index


NAMES = {
    "longitude": ("longitude", "lon", "degrees_east"),
    "latitude": ("latitude", "lat", "degrees_north"),
}


def _coordinate(data, kind) -> xr.DataArray:
    """Find the longitude or latitude, by its CF attributes or its name."""
    for name, coordinate in data.coords.items():
        attrs = coordinate.attrs
        labels = {str(name).lower(), attrs.get("standard_name"), attrs.get("units")}
        if labels & set(NAMES[kind]):
            if coordinate.dims != (name,):
                raise ValueError(
                    f"{name!r} has the dimensions {coordinate.dims}. This only works for grids "
                    "with one longitude per column and one latitude per row."
                )
            return coordinate
    raise ValueError(f"The data has no coordinate that looks like a {kind}.")
