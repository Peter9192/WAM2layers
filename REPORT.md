# Simplify: what is the simplest code that does the same?

## Demo

```sh
uv run examples/rhine.py
```

This makes the forcing from the ERA5 test data, tracks the rain back in time, and writes a figure
to `output/rhine/origin.png`. It takes a few seconds, after the first time. The full Eiffel case is
in `examples/eiffel.py`.

## The idea

The whole model is **one file** of 379 lines, `wam2layers.py`, that you read from top to bottom:
the experiment, the physics, the grid and time, the output. Around it:

- **An experiment is a short Python script**, not a config file for a command line program. A
  shorter period, a smaller domain, another folder: you select it with xarray, and the model needs
  no options for it.
- **Every dataset has its own script that makes the forcing.** The scripts don't share code with
  each other or with the model. The only agreement is a table of eight variables.
- **Backward is forward with the time reversed.** There is one time loop. For backward tracking,
  the fluxes change sign, and precipitation and evaporation swap roles.

## Structure

```mermaid
graph LR
    subgraph "forcing/ (one script per dataset)"
        A[era5_model_levels.py]
        B[era5_pressure_levels.py]
        C[arco_era5.py]
        D[cmip6.py]
        E[preprocessed_era5.py]
    end
    A & B & C & D & E --> F[("daily netCDF files,<br>8 variables")]
    F --> X["your experiment<br>(examples/eiffel.py)"]
    R["region: a data array<br>(examples/regions.py)"] --> X
    X -->|"track(forcing, region, ...)"| W["wam2layers.py"]
    W -->|one dataset per output period| X
    X --> O[("files, figures")]
```

## Results against the reference

The largest difference, relative to the largest value of the variable. The tolerance is 1e-5.

| Case | Largest difference |
|-|-|
| Small, backward (Rhine) | 2e-7 |
| Small, forward (Volta) | 4e-7 |
| Eiffel, all variables in all 14 output files | 7e-7 |
| Eiffel, forcing on model levels, all 15 files | identical, except for rounding (2e-6 kg/m/s) in one variable |
| Forcing on pressure levels | up to 6e-3, because of a bug in `main` (below). After correcting it in `main`: identical |
| ARCO-ERA5, Europe, one hour | the same bug. After correcting it: 1e-7 |
| CMIP6, one day of MPI-ESM1-2-LR | 1e-7, except precipitation (7e-2), because of a bug in `main`. After correcting it: identical |

The four known bugs are fixed: restarting, the last output file in the figure, the edge of a global
domain, and cells without wind. Each has a test, except the figure, which is now part of the
example script.

**New bugs found in `main`:**

1. **Precipitation and evaporation hardly count in the vertical flux.** `calculate_fz` divides them
   by the area of the grid cell, but they are per m2 already. I kept this, to get the same results,
   with a `TODO` in the code. Correcting it gives **1.9% more tracked evaporation** for Eiffel, and
   local differences up to 4% of the largest value.
2. **Forcing on pressure levels (ERA5 and ARCO):** the pressure levels are integers, so the surface
   pressure and the boundary between the layers lose their decimals. Up to 0.6% of the largest
   value, but only 2e-5 on average. Corrected here.
3. **CMIP: dew is subtracted from precipitation** instead of added. Corrected here.
4. **CMIP: latitudes stay increasing**, while the tracking assumes that they decrease. Corrected
   here. I didn't run the tracking of `main` with such data, so I don't know how bad it is.
5. Small: the area is calculated in single precision (2e-5 off, no visible effect), and the length
   and the area of a cell use a different radius of the earth (0.2%). Both kept.
   *Correction: I also changed something without reporting it. `main` uses the longitude spacing for
   the height of a cell in its area, my `describe_grid` the latitude spacing (found by scale).*

## Speed and memory

Eiffel, measured directly after each other on a quiet computer. A second round was within 5%.

| | `main` | here |
|-|-|-|
| Making the forcing, 15 days | 43 s, 346 MB | 29 s, 269 MB |
| Tracking, 14 days | 71 s, 233 MB | 17 s, 605 MB |
| of which reading and interpolation | not measured | 8 s |
| of which stepping and output | not measured | 9 s |

`main` converts only the first hour of the last day, so the comparison of the forcing is slightly in
its favour. The figure in `examples/eiffel.py` takes a few seconds and 90 MB more.

| Entire globe, 0.25 degrees | Time | Memory |
|-|-|-|
| ARCO-ERA5, one day | 4 min, mostly downloading | 3.3 GB |
| ERA5 on pressure levels, 8 hours (synthetic files) | 29 s | 2.2 GB |
| ERA5 on model levels, 8 hours (synthetic files) | 13 s | 2.0 GB |
| Tracking one day | 26 s | 1.6 GB |

**The computer froze** during a test of the ARCO script. The likely cause: `open_zarr` lets dask
prepare for all 273 variables and 1.3 million hours, which takes more than 9 GB before any data is
read. `chunks=None` avoids this (0.2 GB). `main` does that already.

## Size and dependencies

Code without empty lines, comments and docstrings (between brackets: all lines).

| | `main` | here |
|-|-|-|
| Model, with config and command line | 1810 (2568) | 230 (379) |
| Preprocessing and downloading | 1137 (1886) | 372 (592) |
| Figures and regions | 626 (990) | 68 (123), in examples |
| Tests | 642 (865) | 219 (292) |
| Documentation | 1357 lines and notebooks | 173 lines |

- **Dependencies to install the model:** 19 become 5 (dask, netcdf4, numpy, pandas, xarray). With
  everything they need: from 60 packages to 22.
- **Removed:** pydantic, pyyaml, click, scipy, cftime (xarray still needs it for climate models, and
  netcdf4 installs it), distributed, psutil, matplotlib, seaborn, cmocean, regionmask, pyshp,
  shapely, threddsclient.
- Each forcing script names its own dependencies at the top, and `uv run` installs them.

## What got easier

- **Understanding it.** The equations are 6 small functions, next to each other, in numpy.
- **Changing the physics.** One place, instead of the same change in backward and forward.
- **Adding a dataset.** Copy the script that is most like it. You can't break another dataset.
- **Trying something.** `track` gives datasets back, so a notebook needs no files or config.
- **Reading the forcing over the internet (OPeNDAP)** needs no code: give the address to
  `open_mfdataset`. Six hours of tracking gave the same as with a downloaded file.
- **Global domains** work without an option: the model sees that the longitudes go around.
- **Testing.** 26 tests in 8 seconds, many of them with made-up weather. *Correction: they miss two
  mistakes, no limit on the vertical flux and excess water that stays in its layer. The model does
  both right (`discussion/storm.py`).*

## What got harder

| Gone | Code in `main` | Who would miss it |
|-|-|-|
| Command line and YAML config | about 950 lines | Users who don't write Python, and people who start many runs from a config. The record of an experiment is now the script. Old configs don't work. |
| Checks of the settings | part of the config | Everybody who makes mistakes. Six clear errors are left. |
| Log files, debug figures of the stability correction | 344 lines | People who investigate instability. The percentage of reduced cells is still printed. |
| Download of the example data by name | 170 lines | New users: they now download from the website of 4TU. |
| Command for figures | 233 lines | Beginners. The example has 8 lines to copy. |
| Descriptions of variables in the forcing files | 182 lines | People who share these files. |

- The integration to two layers for pressure levels (35 lines) is in three scripts. A test checks
  that the copies stay the same. For more than about five datasets, I would share it.
- Users need a copy of the repository for the scripts. `pip install` gives only the model.
- The model uses more memory than `main` for Eiffel, probably because `open_mfdataset` keeps files open.

## Dead ends

- **Dask to convert several hours at once.** Up to 1.5 times faster for Eiffel, but 8.5 GB for global
  pressure levels. Pieces of the globe gave 3 GB, but made a small region 8 times slower. Going
  down level by level in a plain loop needs 2 to 3 GB, and is the simplest.
- **Double precision for the area** seemed harmless, but gives differences just above the tolerance.
- **No general module for figures or regions.** The functions of 600 lines for regions became three
  functions of a few lines with xarray and regionmask.

## Answer to my question

About 230 lines of code for the model, and 60 to 110 per dataset, give the same results. Most of `main` is
not about moisture: it moves settings from a file to the place where they are used, and it makes
different datasets look the same. If the user writes the script, most of that disappears.

The price is that a user must read and write some Python. I think that's right for researchers, but
it is a choice about users, not about code. The model itself doesn't depend on that choice: a
command line of 30 lines could call `track`.

## What I'd take to WAM2layers

1. **The bugs above**, each as a small PR. Start with the vertical flux: it changes results, so
   Ruud, Imme and Chris should judge it first. A few lines each.
2. **The tests of what must be true**: restart, water balance, turning the globe, no wind. Half a
   day, and useful whatever happens to the structure.
3. **One time loop for both directions, in numpy.** It removes about 400 lines and gives most of the
   speed. It can stay behind the current config and command line, so users notice nothing. A few
   days, with review.
4. **`track(forcing, region, ...)` as a function with datasets**, that the command line calls.
   Easy after 3.
5. **Separate scripts for the forcing.** Cheap for a new dataset. Replacing the current modules
   changes how everybody works, so only for version 4.
6. **No config and no command line.** The largest reduction, and the largest change for users. Ask
   them first.

**What doesn't work, or isn't tested:** the downloads from CDS (there is no account on this computer;
the requests are copied from `main`), the full Volta case (only the small one), months of data, and
the results of tracking with CMIP6 (it runs, but its latitudes are not exactly regular, and the model
assumes that they are; so does `main`).
