"""The grid: size of the cells, regions, and what is land."""

import gzip
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import shapefile
import shapely
import shapely.geometry
import xarray as xr

FILES = Path(__file__).parent / "files"
EARTH_RADIUS = 6.371e6  # m
DEGREE = 111089.56  # m, length of one degree of latitude


def spacing(data):
    """Distance between grid cells in degrees: (dlat, dlon)."""
    lat, lon = data.latitude.values, data.longitude.values
    return abs(float(lat[1] - lat[0])), abs(float(lon[1] - lon[0]))


def cell_area(data):
    """Area of the grid cells in m2, one value for each latitude."""
    dlat, dlon = spacing(data)
    lat = data.latitude.values.astype("float64")
    north = np.sin(np.deg2rad(np.minimum(90, lat + dlat / 2)))
    south = np.sin(np.deg2rad(np.maximum(-90, lat - dlat / 2)))
    return EARTH_RADIUS**2 * np.deg2rad(dlon) * (north - south)


def cell_sides(data):
    """Length of the sides in m: dy (one number) and dx (one value for each latitude).

    dx is the average of the northern and the southern side, as in version 3.
    """
    dlat, dlon = spacing(data)
    lat = data.latitude.values.astype("float64")
    north = np.cos(np.deg2rad(lat + dlat / 2))
    south = np.cos(np.deg2rad(lat - dlat / 2))
    return dlat * DEGREE, dlon * DEGREE * (north + south) / 2


def goes_around_the_world(data):
    """True if the last longitude is next to the first one."""
    _, dlon = spacing(data)
    return abs(data.longitude.size * dlon - 360) < dlon / 2


# ---------------------------------------------------------------------------- regions


def region_fraction(data, region):
    """Which part of each grid cell is in the region: 0 (outside) to 1 (inside).

    Arguments:
        data: dataset with the grid
        region: one of
            - a box: [west, south, east, north] in degrees. west > east crosses the
              date line
            - path to a shapefile or GeoJSON file. All shapes in the file count
            - path to a netCDF file, or a DataArray, with numbers from 0 to 1 on the
              grid of the data
    """
    if isinstance(region, xr.DataArray):
        fraction = _from_array(data, region)
    elif isinstance(region, (str, Path)):
        path = Path(region)
        if not path.exists():
            raise FileNotFoundError(
                f"There is no region file '{path}' (looked in {Path.cwd()}). Give the path "
                "to a shapefile, GeoJSON or netCDF file, or a box: [west, south, east, north]."
            )
        if path.suffix == ".nc":
            with xr.open_dataset(path) as ds:
                names = [n for n in ds.data_vars if not n.endswith("_bnds")]
                if len(names) != 1:
                    raise ValueError(
                        f"The region file '{path}' has {len(names)} variables: {names}. "
                        "Open it yourself and give the right one: region=ds['name']."
                    )
                fraction = _from_array(data, ds[names[0]].load())
        else:
            fraction = _from_polygon(data, _read_polygon(path))
    else:
        fraction = _from_box(data, region)

    if not fraction.sum() > 0:
        lat, lon = data.latitude.values, data.longitude.values
        raise ValueError(
            f"The region {_short(region)} is outside the data. The data has longitude "
            f"{lon.min():g} to {lon.max():g} and latitude {lat.min():g} to {lat.max():g}. "
            "A box is written as [west, south, east, north]."
        )
    return xr.DataArray(
        fraction.astype("float32"),
        coords={"latitude": data.latitude, "longitude": data.longitude},
        dims=("latitude", "longitude"),
        name="region",
        attrs={"long_name": "part of the grid cell that is in the region", "units": "1"},
    )


def _short(region):
    return "" if isinstance(region, xr.DataArray) else f"'{region}'"


def _overlap(low, high, centres, width):
    """Part of cells with these centres that is between low and high."""
    inside = np.minimum(high, centres + width / 2) - np.maximum(low, centres - width / 2)
    return np.clip(inside / width, 0, 1)


def _from_box(data, box):
    try:
        west, south, east, north = (float(x) for x in box)
    except (TypeError, ValueError):
        raise ValueError(
            f"I can't read the region {box!r}. Give four numbers, [west, south, east, north], "
            "a path to a file, or a DataArray."
        ) from None
    if south >= north:
        raise ValueError(
            f"In the region {list(box)}, south ({south:g}) isn't below north ({north:g}). "
            "The order is [west, south, east, north]."
        )
    dlat, dlon = spacing(data)
    lat, lon = data.latitude.values.astype("f8"), data.longitude.values.astype("f8")
    if west > east:
        east += 360
    # Longitudes repeat every 360 degrees, so -10 and 350 are the same place
    in_lon = sum(_overlap(west + 360 * k, east + 360 * k, lon, dlon) for k in (-2, -1, 0, 1, 2))
    return np.outer(_overlap(south, north, lat, dlat), np.minimum(in_lon, 1))


def _read_polygon(path):
    if path.suffix == ".shp":
        shapes = [shapely.geometry.shape(s) for s in shapefile.Reader(str(path)).shapes()]
    elif path.suffix in (".json", ".geojson"):
        shapes = [shapely.from_geojson(path.read_text())]
    else:
        raise ValueError(
            f"I can't read the region file '{path}'. Use .shp, .geojson or .nc (netCDF)."
        )
    return shapely.union_all(shapely.make_valid(shapes))


def _from_polygon(data, polygon):
    dlat, dlon = spacing(data)
    lon, lat = np.meshgrid(data.longitude.values, data.latitude.values)
    lon = (lon + 180) % 360 - 180
    cells = shapely.box(lon - dlon / 2, lat - dlat / 2, lon + dlon / 2, lat + dlat / 2)
    fraction = np.zeros(cells.shape)
    touches = shapely.intersects(cells, polygon)
    fraction[touches] = shapely.area(shapely.intersection(cells[touches], polygon))
    return fraction / (dlat * dlon)


def _from_array(data, region):
    grid = {"latitude": data.latitude, "longitude": data.longitude}
    if set(region.dims) != set(grid):
        raise ValueError(
            f"The region has dimensions {region.dims}, but should have latitude and longitude. "
            "Rename them, or choose one time first (regions that move aren't supported)."
        )
    dlat, dlon = spacing(data)
    region = region.sortby("latitude", ascending=False)
    aligned = region.reindex(grid, method="nearest", tolerance=min(dlat, dlon) / 100)
    if aligned.isnull().any():
        raise ValueError(
            "The region is on another grid than the data, or doesn't cover it completely. "
            "Try region.reindex(latitude=data.latitude, longitude=data.longitude, "
            "method='nearest', tolerance=1).fillna(0), or use a box or a shapefile."
        )
    if float(aligned.min()) < 0 or float(aligned.max()) > 1:
        raise ValueError("The region should have numbers from 0 (outside) to 1 (inside).")
    return aligned.transpose("latitude", "longitude").values


# ------------------------------------------------------------------------------- land


@lru_cache(1)
def natural_earth():
    """Land and borders from Natural Earth (1:50 million, public domain)."""
    with gzip.open(FILES / "natural_earth_50m.json.gz", "rt") as f:
        shapes = json.load(f)
    return {name: shapely.from_wkt(wkt) for name, wkt in shapes.items()}


def land_fraction(data, points=4):
    """Part of each grid cell that is land, from points x points samples in each cell."""
    dlat, dlon = spacing(data)
    offsets = (np.arange(points) + 0.5) / points - 0.5
    lat = (data.latitude.values[:, None] + offsets * dlat).ravel()
    lon = ((data.longitude.values[:, None] + offsets * dlon).ravel() + 180) % 360 - 180
    land = natural_earth()["land"]
    shapely.prepare(land)
    is_land = shapely.contains_xy(land, *np.meshgrid(lon, lat))
    shape = (data.latitude.size, points, data.longitude.size, points)
    return is_land.reshape(shape).mean(axis=(1, 3))
