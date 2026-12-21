"""Make a tagging region: which part of each grid cell is tagged."""

import logging
from pathlib import Path

import geopandas
import regionmask
import shapely
import xarray as xr

from wam2layers.config import BoundingBox, Config

logger = logging.getLogger(__name__)


def region_mask(region, grid) -> xr.DataArray:
    """Return which part of each grid cell is inside the region, from 0 to 1.

    Arguments:
        region: a shape from shapely, e.g. shapely.box(west, south, east, north); a
            file with shapes, e.g. a shapefile, of which all shapes are used; or
            regions from regionmask, e.g. regionmask.defined_regions.giorgi[[10, 11]]
        grid: anything with latitude and longitude, e.g. the preprocessed data

    For example, to tag the rain in two regions and store the result::

        mask = region_mask(regionmask.defined_regions.giorgi[[10, 11]], grid)
        mask.to_netcdf("tagging_region.nc")

    A region that moves is a list of masks along time::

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


def load_tagging_region(config: Config, grid) -> xr.DataArray:
    """Return a mask for the tagging region, on the same grid as the input data."""
    region = config.tagging_region

    if isinstance(region, BoundingBox):
        lat, lon = grid["latitude"], grid["longitude"]
        in_lat = (region.south <= lat) & (lat <= region.north)
        if region.west > region.east:  # the region crosses the antimeridian
            in_lon = (region.west <= lon) | (lon <= region.east)
        else:
            in_lon = (region.west <= lon) & (lon <= region.east)
        return (in_lat & in_lon).astype(int)

    if region.suffix == ".shp":
        logger.info("Generating mask from shapefile...")
        mask = region_mask(region, grid)
        logger.info("Writing mask to debug folder.")
        (config.output_data / "debug").mkdir(parents=True, exist_ok=True)
        mask.to_dataset().to_netcdf(config.output_data / "debug/tagging_region.nc")
        return mask

    try:
        return (
            xr.open_dataarray(region)
            .sortby(["latitude", "longitude"])
            .sel(
                latitude=grid["latitude"],
                longitude=grid["longitude"],
                method="nearest",
                tolerance=0.001,
            )
        )
    except KeyError as exc:
        raise ValueError(f"{region} should have the same grid as the data") from exc
