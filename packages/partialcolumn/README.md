# partialcolumn

Integrate profiles over part of a column, between boundaries that differ from place to place.

How much ozone is below the tropopause, how much water in the root zone, how much heat in the
mixed layer? The boundary is never exactly at a level of your data, and the ground or the sea floor
isn't either. Adding up the levels between the boundaries then gives large errors in thin layers.

```python
import numpy as np
from partialcolumn import Points

depth = np.array([0, 10, 20, 50, 100.0])           # [m]
temperature = np.array([[18, 17, 15, 9, 6.0], [20, 20, 19, 12, 7.0]]).T  # two places
sea_floor = np.array([80, 100])
mixed_layer = np.array([12.5, 27])

column = Points(depth, end=sea_floor)
print(column.between(0, mixed_layer).mean(temperature))
print(column.between(mixed_layer, sea_floor).mean(temperature))
```

- `Points` for values at points; in between, they change linearly. `Layers` for averages over
  layers, like most models have. Both are exact for that assumption, and the parts always add up to
  the whole column.
- The position can be pressure, height or depth, increasing or decreasing, and different in every
  column. Levels outside the column, such as pressure levels inside a mountain, are ignored.
- You can give values at the ends of the column, like the temperature at 2 metres.
- `part.sample(q) * part.sample(u) * part.thickness` integrates products of fields.
- `partialcolumn.integral` and `partialcolumn.mean` do the same for xarray.

`examples/ozone.py` compares ozone below the tropopause, over the Andes, with the exact answer.

**Alternatives.** [xgcm](https://xgcm.readthedocs.io) transforms whole fields to other vertical
coordinates, conservatively if you like. [geocat-comp](https://geocat-comp.readthedocs.io) and
[MetPy](https://unidata.github.io/MetPy) can integrate over the whole column or one profile.
[earthkit-meteo](https://earthkit-meteo.readthedocs.io) knows the hybrid levels of ECMWF; its
pressures at half levels are the edges for `Layers`. We didn't find a package that integrates
between two boundaries that both depend on the place.

Arrays have the levels first, and are in memory; dask is not supported. Only numpy is needed.
