
# WAM2layers

[![DOI](https://zenodo.org/badge/471007521.svg)](https://zenodo.org/badge/latestdoi/471007521)
[![Documentation Status](https://readthedocs.org/projects/wam2layers/badge/?version=latest)](https://wam2layers.readthedocs.io/en/latest/?badge=latest)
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

## Try it: one minute, no account

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) (or see below for pip).

```sh
git clone --depth 1 --branch explore/researcher https://github.com/Peter9192/WAM2layers
cd WAM2layers
uv run wam2layers
```

This follows the rain of the flood in the Eifel (July 2021) back to where it evaporated. It
prints the result in words, and writes a map to `eifel.png`. The data comes with the package.

<img src="docs/_static/eifel.png" width="600" alt="Map of the sources of the rain of 13 and 14 July 2021">

In Python, or better in a notebook:

```python
import wam2layers as wam

data = wam.example("eiffel")
result = wam.track(data, region=[4, 49, 9, 52], event=("2021-07-13", "2021-07-14"))

fig = wam.plot_map(result)
print(wam.sentence(result))   # the numbers in words
print(wam.methods(result))    # the settings and references for your paper
wam.savefig(fig, "figure1.png", result)
wam.settings("figure1.png")   # which settings gave this figure?
```

For your own flood, change one line. This downloads ERA5 that is prepared already
(1941 to 2024, half a degree), without an account, in a few seconds for each day:

```python
data = wam.download_era5("my_flood", domain=[-50, 30, 30, 60], start="2021-07-01", end="2021-07-14")
```

## The whole package

| I want to | use |
| --- | --- |
| get data | `example`, `download_era5`, `prepare_era5` (your own ERA5 files), `two_layers` (any xarray data), `open_data` (prepared before, also by version 3) |
| follow the water | `track` (one event), `track_each` (every day, month, ... in a period; continues after a crash) |
| get numbers | `budget` (one run), `compare` (many runs), `sentence` |
| make maps | `plot_map`, `plot_difference` |
| know how it was made | `methods`, `settings`, `savefig` |

Everything that goes in and comes out is an [xarray](https://docs.xarray.dev) dataset, so anything that is not
in this table is an ordinary xarray operation: select a period with `data.sel(time=...)`, save with
`result.to_netcdf(...)`. The details are in the help of each function, for instance `help(wam.track)`.

Good to know:

- A region or domain is `[west, south, east, north]`. A region can also be a shapefile, a GeoJSON or
  netCDF file, or a DataArray.
- A date without a time is a whole day: `("2021-07-13", "2021-07-14")` ends at midnight after 14 July. All
  times are UTC.
- All amounts are kg m-2, which is the same as mm. Fluxes of rain and evaporation in the input are
  kg m-2 s-1, and both are positive.
- Water travels for more than a week over thousands of kilometres. Start with a large domain and 10 to 15
  days, and look at how much came from outside.
- If a check complains and you know better, use `check=False`. It will be mentioned in `methods`.

The notebooks show three complete stories: [one flood](notebooks/1_flood_event.ipynb),
[recycling for many periods](notebooks/2_recycling_climatology.ipynb), and
[comparing settings and data](notebooks/3_compare_settings.ipynb).
Start them with `uv run --extra notebooks jupyter lab notebooks`.

Without uv: `python -m venv env`, `source env/bin/activate`, `pip install -e ".[notebooks]"` and `wam2layers`.

## Finding help

```mermaid
graph TD
    A[Question or idea?] --> B[Check existing resources:<br><a href='https://wam2layers.readthedocs.io'>Documentation</a>, <a href='https://github.com/WAM2layers/WAM2layers/discussions'>Discussion forum</a>, <a href='https://github.com/WAM2layers/WAM2layers/issues'>Open issues</a>]
    B --> |Still unresolved?| C[<a href="https://github.com/WAM2layers/WAM2layers/discussions/new">Start a new discussion</a><br>Briefly introduce yourself and your use case and provide relevant context, e.g. config files]
    C --> |Work needed?| D[Discussion is converted to issue]
    D --> |Want to contribute?| E[See <a href='https://wam2layers.readthedocs.io/en/latest/develop.html'>Developer guide</a>]
    D --> F[Wait for others to hopefully work on it]

    class A startStep;
    classDef startStep fill:#f9f,stroke:#333,stroke-width:4px,font-size:16px;
```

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
