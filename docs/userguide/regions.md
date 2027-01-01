---
file_format: mystnb
kernelspec:
  name: python3
---

# Tagging regions

The tagging region says where we tag: rain if you track backward, and evaporation if you track
forward. On the grid of your input, each cell gets a number from 0 (not tagged) to 1 (tagged). A cell
that is half in the region gets 0.5, so then we tag half of its rain or evaporation.

For a box, a shapefile or a netCDF file, you can use the `tagging_region` in the
[config file](./config):

```yaml
tagging_region: [5, 50, 8, 52]  # west, south, east, north
tagging_region: catchments.shp  # all shapes in the file together
tagging_region: region.nc       # on the same grid as the input
```

For all other regions, make a file first. `load_region` does that for any shape.

```{code-cell} python
:tags: [remove-cell]
import os
import warnings

os.chdir("../..")  # the paths in the examples start at the base of the repository
warnings.filterwarnings("ignore")
```

```{code-cell} python
import matplotlib.pyplot as plt
import regionmask
import shapely
import xarray as xr

import wam2layers as wam

# Any file with your grid
grid = xr.open_dataset(
    "tests/test_data/verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc"
)
```

## A region of the IPCC, or another one with a name

The package [regionmask](https://regionmask.readthedocs.io/en/stable/defined_scientific.html) has
the regions of the IPCC reports (`srex` and `ar6`), and others, such as `giorgi`. You can install it
with `pip install regionmask`.

```{code-cell} python
europe = regionmask.defined_regions.srex["CEU"].polygon  # Central Europe
region = wam.load_region(europe, grid)
region.plot();
```

Write it to a file to use it in the config file:

```python
region.to_netcdf("region.nc")
```

## A circle, or several shapes together

You can make shapes with [shapely](https://shapely.readthedocs.io), and combine them:

```{code-cell} python
circle = shapely.Point(6, 50).buffer(2)  # longitude, latitude and radius in degrees
triangle = shapely.Polygon([(1, 48), (3, 48), (2, 51)])
region = wam.load_region(shapely.union_all([circle, triangle]), grid)
region.plot();
```

## One shape of a shapefile

If you give the name of a shapefile, all shapes in it together are the region. To choose one, such
as a country, read the file with [geopandas](https://geopandas.org):

```python
countries = geopandas.read_file("countries.shp").to_crs(
    4326
)  # to latitude and longitude
ghana = countries[countries.NAME == "Ghana"].union_all()
region = wam.load_region(ghana, grid)
```

`to_crs(4326)` is needed if the shapes are on a flat map. WAM2layers stops with an error if they are.

## A region that moves

A region can follow a storm. Then it has a time dimension. For each interval of the input, we use
the region at the time that is nearest to the middle of it.

```{code-cell} python
track = {"2022-08-31T00:00": (1, 47.5), "2022-08-31T12:00": (4, 49), "2022-09-01T00:00": (8, 51)}
circles = [
    wam.load_region(shapely.Point(centre).buffer(1.5), grid).expand_dims(time=[time])
    for time, centre in track.items()
]
region = xr.concat(circles, "time")
region["time"] = region.time.astype("datetime64[ns]")
region.plot(col="time");
```

## Check it

`plot_input` shows the rain and evaporation with the outline of the region, before you do any
tracking. The outline is around all cells that are at least partly in it. The figures of the output
and the report show it too.

```python
wam.plot_input(wam_input, "2022-08-31", "2022-09-01", region)
```
