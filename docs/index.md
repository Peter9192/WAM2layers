# Welcome to WAM2layers!

Welcome to the documentation of the WAM2layers moisture tracking code.
WAM2layers can be used to determine where precipitation originally evaporated
(backtracking), or where evaporated moisture eventually ends up (forward
tracking).

```{warning}
This branch is a new design of the package. The page about [what happens to the water](./processes.md) is
about the new model; the [theory](./theory.md) still describes version 3. The other pages are being rewritten.
```

WAM2layers is a Python package. Everything goes from one xarray dataset to the next:

```python
import wam2layers as wam

atmosphere = wam.open_atmosphere("ERA5_2021-07-01_*.nc", wam.recipes.era5)
forcing = wam.to_layers(atmosphere)
rain = wam.region("Rhine.shp", forcing) * wam.during(forcing, "2021-07-01T12")
origin = wam.track(forcing, rain=rain)  # evaporation=... goes forward
origin.found.plot()
```

* To access source code, see our [GitHub repository](https://github.com/WAM2layers/WAM2layers)
* For a reference publication, see [v2 paper](https://doi.org/10.5194/esd-5-471-2014)
  and [v3 paper](https://doi.org/10.5194/gmd-18-4335-2025)
* To cite the code, use the software citation information [for the appropriate
  version of the code](https://doi.org/10.5281/zenodo.7010594)

```{toctree}
:hidden:
self
processes
theory
```
