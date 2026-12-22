"""Three ways to choose the region where moisture is tagged.

A region is a data array on the grid of the forcing, with the part of each grid cell that is
tagged: between 0 and 1. To keep one, use region.to_netcdf("region.nc").
"""


def box(grid, west, south, east, north):
    """All cells with their centre in the box.

    The sides can also be data arrays with a time dimension. Then the box moves. For example,
    to follow a storm with the position of its centre in `latitude` and `longitude`:

        box(forcing, longitude - 5, latitude - 5, longitude + 5, latitude + 5)
    """
    inside = (
        (grid.latitude >= south)
        & (grid.latitude <= north)
        & (grid.longitude >= west)
        & (grid.longitude <= east)
    )
    return inside.astype(float)


def shapefile(grid, file):
    """The part of each cell that is within the shapes in a file, such as a river basin."""
    import geopandas
    import regionmask

    shapes = geopandas.read_file(file).to_crs("EPSG:4326").dissolve()
    mask = regionmask.from_geopandas(shapes).mask_3D_frac_approx(grid.longitude, grid.latitude)
    return mask.isel(region=0, drop=True)


def climate_region(grid, name):
    """One of the regions of the sixth IPCC report, such as "WCE" (West and Central Europe)."""
    import regionmask

    regions = regionmask.defined_regions.ar6.all.mask_3D(grid.longitude, grid.latitude)
    return regions.set_index(region="abbrevs").sel(region=name, drop=True).astype(float)
