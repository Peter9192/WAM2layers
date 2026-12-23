"""Weather from the internet, without a login: one module per source, each about a page.

    from wam2layers.wings.sources import arco, layers, ncep
    era5 = layers(arco, "2022-09-05", "2022-09-18", box=[120, 0, 240, 75])
    other = layers(ncep, "2022-09-05", "2022-09-18", box=[120, 0, 240, 75])

A source is anything with `atmosphere(start, stop, box)`, so your own module works too. Most
of the work is in the core: the module finds the data, and a Recipe says what is what.
"""

import numpy as np
import pandas as pd
import xarray as xr

from ... import to_layers


def layers(source, start, stop, box=None, number=2, days=2):
    """The forcing from a source, read a few days at a time to save memory.

    box: [west, south, east, north]; it may cross the date line. Without it, the globe.
    """
    start, stop = pd.Timestamp(start), pd.Timestamp(stop)
    pieces = []
    while start < stop:
        end = min(start + pd.Timedelta(days=days), stop)
        piece = side_by_side(source.atmosphere(start, end, box))
        pieces.append(to_layers(piece, number).astype("float32"))
        start = end
    first = pieces[0]
    rest = [x.isel(time=slice(1, None)) for x in pieces[1:]]  # its first time is there already
    return xr.concat([first, *rest], "time", combine_attrs="override") if rest else first


def cut(data, box, margin=0):
    """The part of a dataset in the box, in order of longitude. It may cross the date line."""
    lat, lon = (
        next(n for n in names if n in data.dims)
        for names in (("lat", "latitude"), ("lon", "longitude"))
    )
    if box is None:
        return data
    west, south, east, north = box
    data = data.isel(
        {lat: (data[lat].values >= south - margin) & (data[lat].values <= north + margin)}
    )
    width = east - west if east - west >= 360 else (east - west) % 360
    if width + 2 * margin >= 360:
        return data
    return data.isel({lon: (data[lon].values - west + margin) % 360 <= width + 2 * margin})


def side_by_side(data):
    """Put the two halves of an area around the date line next to each other.

    The reader sorts longitudes from -180 to 180, which leaves a gap in the middle. The part
    in the west then continues beyond 180. The globe has no gap, and stays as it is.
    """
    lon = data.longitude.values
    gaps = np.diff(lon, append=lon[0] + 360)
    last = int(gaps.argmax())
    if last == len(lon) - 1 or gaps[last] < 1.5 * np.median(gaps):
        return data
    data = data.roll(longitude=-(last + 1), roll_coords=True)
    lon = data.longitude.values
    return data.assign_coords(longitude=np.where(lon < lon[0], lon + 360, lon))


def regrid(values, latitude, longitude):
    """Means over the cells of another grid, by the area that cells have in common.

    values: with the dimensions latitude and longitude, evenly spaced in longitude. Cells
    that the values don't cover completely are missing.
    """

    def borders(x, low=-np.inf, high=np.inf):
        x = np.asarray(x, float)
        middle = (x[1:] + x[:-1]) / 2
        return np.block([1.5 * x[0] - x[1] / 2, middle, 1.5 * x[-1] - x[-2] / 2]).clip(low, high)

    def common(old, new):
        """The part of each new cell [new, old]; borders may go up or down."""
        old, new = (np.sort(np.stack([x[:-1], x[1:]]), axis=0) for x in (old, new))
        width = np.minimum(old[1], new[1][:, None]) - np.maximum(old[0], new[0][:, None])
        return width.clip(0) / (new[1] - new[0])[:, None]

    sines = lambda lat: np.sin(np.deg2rad(borders(lat, -90, 90)))
    rows = common(sines(values.latitude), sines(latitude))
    old, new = borders(values.longitude), borders(longitude)
    columns = sum(common(old + turn, new) for turn in (-720, -360, 0, 360, 720))
    covered = np.outer(rows.sum(1), columns.sum(1))
    values = values.transpose(..., "latitude", "longitude")
    mean = np.where(covered > 1 - 1e-6, rows @ values.values @ columns.T, np.nan)
    coords = {n: values[n] for n in values.dims[:-2] if n in values.coords}
    coords |= dict(latitude=np.asarray(latitude), longitude=np.asarray(longitude))
    return xr.DataArray(mean, coords, values.dims, values.name, values.attrs)
