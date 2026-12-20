"""Make a tagging region: which part of each grid cell is tagged."""

from pathlib import Path

import geopandas
import regionmask
import shapely
import xarray as xr


def region_mask(region, grid) -> xr.DataArray:
    """Return which part of each grid cell is inside the region, from 0 to 1.

    Arguments:
        region: one of
            - a shape from shapely, e.g. shapely.box(west, south, east, north)
            - a file with shapes, e.g. a shapefile; all shapes in it are used
            - regions from regionmask, e.g. regionmask.defined_regions.giorgi[[10, 11]]
        grid: anything with latitude and longitude, e.g. the preprocessed data

    For example, to tag the rain in two regions and store the result:

        mask = region_mask(regionmask.defined_regions.giorgi[[10, 11]], grid)
        mask.to_netcdf("tagging_region.nc")

    A region that moves is a list of masks along time:

        masks = [region_mask(shapely.box(x - 5, y - 5, x + 5, y + 5), grid)
                 for x, y in track]
        mask = xr.concat(masks, dim=times)
    """
    if isinstance(region, str | Path):
        region = geopandas.read_file(region).to_crs("EPSG:4326").union_all()
    if isinstance(region, shapely.Geometry):
        region = regionmask.Regions([region])
    fraction = region.mask_3D_frac_approx(grid["longitude"], grid["latitude"])
    mask = fraction.sum("region").clip(max=1)
    return mask.drop_vars(set(mask.coords) - {"latitude", "longitude"}).rename(
        "tagging_region"
    )
