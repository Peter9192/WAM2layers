
# WAM2layers

[![DOI](https://zenodo.org/badge/471007521.svg)](https://zenodo.org/badge/latestdoi/471007521)
[![PyPI](https://img.shields.io/pypi/v/wam2layers)](https://pypi.org/project/wam2layers/)

WAM2layers is an atmospheric moisture tracking model. It can be used to determine where
precipitation originally evaporated (backward tracking), or where evaporated moisture
eventually ends up (forward tracking).

Reference paper: [Atmospheric moisture tracking with WAM2layers v3](https://doi.org/10.5194/gmd-18-4335-2025)

https://user-images.githubusercontent.com/17080502/233834536-a82ca96d-e303-4592-a588-472097ebe6c5.mp4

The animation above illustrates the concept of backward tracking: you first see the water
content and fluxes in the tracking domain move forward in time (left panel). 
Midway through, the animation reverses and the moisture from the "tagging region" 
is tracked backward in time (right panel).

## Try it

With [uv](https://docs.astral.sh/uv/getting-started/installation/), in a copy of this repository:

```sh
uv run examples/rhine.py
```

This makes the forcing from a day of ERA5, tracks the rain around the Rhine back in time, and
makes a figure. It takes a few seconds.

## What is where

| | |
|-|-|
| [`wam2layers.py`](wam2layers.py) | The model. Read it from top to bottom: first the experiment, then the physics. |
| [`forcing/`](forcing) | One script per dataset to make the forcing. They don't depend on each other or on the model. |
| [`examples/`](examples) | Experiments, and ways to make a region. |
| [`docs/theory.md`](docs/theory.md) | The equations. |

## Your own experiment

**1. Make the forcing**, with one of these scripts. The top of each script explains how to use it.

| Script | Dataset | You need |
|-|-|-|
| `preprocessed_era5.py` | ERA5 at 0.5 degrees, 1941 to 2024, ready to use | nothing |
| `era5_model_levels.py` | ERA5 on model levels, any region and resolution | a [CDS account](https://cds.climate.copernicus.eu/how-to-api) |
| `era5_pressure_levels.py` | ERA5 on pressure levels, any region and resolution | a CDS account |
| `arco_era5.py` | ERA5 on pressure levels, global, from the Google cloud | a fast connection |
| `cmip6.py` | CMIP6 climate models | the data from ESGF |

`uv run forcing/<script>` also installs what the script needs. For another dataset, copy the script
that is most like it. The result should have the variables in the table `FORCING` at the top of
`wam2layers.py`, on a grid with decreasing latitude and longitudes from -180 to 180.

**2. Write the experiment.** Copy [`examples/eiffel.py`](examples/eiffel.py) and change it. In short:

```python
import xarray as xr
from wam2layers import save, track

forcing = xr.open_mfdataset("forcing_data/*.nc")
region = xr.open_dataarray("region.nc")

for output in track(forcing, region, "backward", timestep=600):
    save(output, "output")
```

- A shorter period or a smaller domain: select it from the forcing, for example
  `forcing.sel(time=slice("2021-07-01", "2021-07-15"), longitude=slice(-80, 30))`.
- Across the date line: first let the longitudes run from 0 to 360, with
  `forcing.assign_coords(longitude=forcing.longitude % 360).sortby("longitude")`, and do the
  same for the region.
- Without downloading: `open_mfdataset` also accepts OPeNDAP addresses, such as those of the
  [ready-made ERA5 data](https://opendap.4tu.nl/thredds/catalog/data2/djht/00f7fa45-899e-4573-ae23-234f6c5193d0/1/catalog.html).
- A whole latitude circle: nothing to do. The model sees that the first and last longitude are
  neighbours.
- A region: a data array with the part of each cell that is tagged. See
  [`examples/regions.py`](examples/regions.py) for a box, a shapefile and a region that moves.
- Continue an earlier run: `restart=xr.open_dataset("output/tracked_2021-07-08T00-00.nc")`, and
  select the rest of the period from the forcing.
- All other options are explained in the function `track`.

## Change the model

Make your changes in `wam2layers.py`, and run the tests with `uv run pytest`. They compare the
results with those of version 3, and with what must be true, such as a closed water balance.

## Finding help

Look at the [discussions](https://github.com/WAM2layers/WAM2layers/discussions) and
[issues](https://github.com/WAM2layers/WAM2layers/issues), or start a new discussion. Introduce
yourself and your use case briefly, and include your script.

# Other versions

This is the official codebase for the WAM-2layers moisture tracking model as of
18/03/2022, but there are still several other (older) versions around:

- [Original Python code for ERA-Interim by Ruud van der Ent](https://github.com/ruudvdent/WAM2layersPython)
- [Adapted version for EC-Earth by Imme Benedict](https://github.com/Imme1992/moisture_tracking_mississippi)
- [Adapted version for MERRA2 by Pat Keys](https://github.com/pkeys/WAM2layersPythonMerra2)
- [Adapted version for ERA5 pressure levels by Mingzhong Xiao](https://zenodo.org/record/4796962#.Y25d1-TMIVA)
- [Adapted version for ERA5 by Theo Carr](https://github.com/ktcarr/WAM2layers_ERA5)

# Reuse and acknowledgement

This code is currently developed by a core team:
Ruud van der Ent (Delft University of Technology)
Imme Benedict (Wageningen University)
Chris Weijenborg (Wageningen University)
Peter Kalverla (Netherlands eScienceCenter)
Bart Schilperoort (Netherlands eScience Center)

We are proudly part of [open-sustainable-technology](https://github.com/protontypes/open-sustainable-technology).

If you use the code for a publication, please cite it using the [DOI of the
appropriate release](https://doi.org/10.5281/zenodo.7010594) and the
following paper :
[Atmospheric moisture tracking with WAM2layers v3](https://doi.org/10.5194/gmd-18-4335-2025)

<p align='right'>
<img src="https://github.com/user-attachments/assets/6d553165-88d5-40d3-8def-2aec45cb695b" width="100"/>
<img src="https://github.com/user-attachments/assets/99617790-ae0c-484c-971d-d9a7e0d8da5a" width="100"/>
<img src="https://github.com/user-attachments/assets/fb29f5ab-bdb5-4008-b6a7-3b44c6b1f5a1" width="100"/>
</p>
