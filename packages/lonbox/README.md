# lonbox

Select regions from global xarray data, also across the edge of the map.

Longitudes go around the world, but the axis of a dataset has two ends. So Fiji can't be selected
from a map that runs from -180 to 180, Europe can't from a map that runs from 0 to 360, and you
have to know which of the two you have.

```python
import numpy as np, xarray as xr
import lonbox

lat, lon = np.arange(90, -91, -30), np.arange(0, 360, 30)
sst = xr.DataArray(np.random.rand(7, 12), {"lat": lat, "lon": lon}, ("lat", "lon"))

print(lonbox.select(sst, west=-60, south=0, east=60, north=60).lon.values)
print(lonbox.select(sst, west=150, south=0, east=-120, north=60).lon.values)
```

- `select` gives the same places for any kind of longitudes, in the data and in the box, and for
  latitudes in any order. Longitudes in the result increase, so that it can be plotted.
- `mask` tells which grid points are in a box; `start_at` moves the edge of the map.
- `goes_around` tells if data covers the whole world. `add_halo` repeats some columns on the other
  side, so that interpolation works everywhere.
- Finds the coordinates by their name (`lon`, `longitude`) or by their CF attributes. Works with
  data that isn't loaded yet.

`examples/fiji.py` shows what goes wrong without it.

**Alternatives.** [Iris](https://scitools-iris.readthedocs.io) cubes have `intersection`, which does
the same. The boxes of [clisops](https://clisops.readthedocs.io) and
[xarray-subset-grid](https://github.com/ioos/xarray-subset-grid) can't cross the edge of the map (we
read their code in December 2026). For shapes on the map there is
[antimeridian](https://pypi.org/project/antimeridian/).

Only for grids with one longitude per column and one latitude per row.
