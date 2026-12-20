---
file_format: mystnb
kernelspec:
  name: python3
---

# Tagging regions

The tagging region says where moisture is tagged: rain when tracking backward,
evaporation when tracking forward. For a box, write `tagging_region: [west, south, east,
north]` in the [configuration](config.md). For anything else, make a netCDF file with
values from 0 (not tagged) to 1 (tagged) on the grid of the preprocessed data, and give
its path. Grid cells that are partly in the region get a value in between.

{func}`wam2layers.utils.regions.region_mask` makes such a file from a shape, a shapefile
or [regions from regionmask](https://regionmask.readthedocs.io/en/stable/defined_scientific.html).
The examples below use the grid of the Rhine example.

```{code-cell} python
:tags: [remove-cell]
import os
import warnings

os.chdir("../..")  # the paths in the example start at the base of the repository
warnings.filterwarnings("ignore")
```

```{code-cell} python
import xarray as xr
import regionmask
import shapely

from wam2layers.analysis.visualization import plot_map
from wam2layers.utils.regions import region_mask

grid = xr.open_dataset(
    "tests/test_data/verify_output/preprocessed_data/2022-08-31_fluxes_storages.nc"
)
```

A shapefile; all shapes in it are used:

```{code-cell} python
mask = region_mask("tests/test_data/shape/Rhine.shp", grid)
mask.to_netcdf("tagging_region.nc")  # then use tagging_region: tagging_region.nc
plot_map(mask, mask);
```

A region from regionmask, in this case one of the IPCC AR6 regions (number 17, Western
and Central Europe):

```{code-cell} python
mask = region_mask(regionmask.defined_regions.ar6.land[[17]], grid)
plot_map(mask, mask);
```

A circle with a radius of 2 degrees, or any other shape from shapely:

```{code-cell} python
mask = region_mask(shapely.Point(6, 50).buffer(2), grid)
plot_map(mask, mask);
```

A region can also move, for example with a storm. Make a mask for each time, and
combine them along a time dimension. WAM2layers uses the mask closest in time.

```{code-cell} python
track = {"2022-08-31T12:00": (4, 48), "2022-08-31T18:00": (6, 50)}
masks = [region_mask(shapely.Point(x, y).buffer(2), grid) for x, y in track.values()]
moving = xr.concat(masks, dim=xr.DataArray(list(track), dims="time", name="time"))
moving["time"] = moving.time.astype("datetime64[ns]")
moving.to_netcdf("tagging_region.nc")
```

```{code-cell} python
:tags: [remove-cell]
os.remove("tagging_region.nc")
```

```{eval-rst}
.. autofunction:: wam2layers.utils.regions.region_mask
```
