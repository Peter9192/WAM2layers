# The maintainer: one hour a month, really

## My ideal WAM2layers

**At most 1000 lines and three direct dependencies** (numpy, xarray, netcdf4). Now: 5132 lines and 20.
Installed, that is 9 packages and 147 MB instead of 59 and 636 MB (measured).

You write a short Python script: open the forcing with xarray, call `track(forcing, region, ...)`, get a
dataset back, plot it with xarray. The model picks a safe time step. Wrong input gives an error that says how to
repair it. `selftest()` runs known answers in your own installation. Its table is the bug report.

Raw data is not the package's business. One page describes the forcing: eight variables, units, signs. Each
dataset has a standalone **recipe** outside the package, with an owner's name. A monthly job runs
them. After three failures, the website lists a recipe as "not maintained", without anybody deciding that.

I merge a pull request; version, changelog and release follow by themselves if the known answers hold. Today a
release is a checklist of eleven boxes.

## What I gladly sacrifice

- The command line, and the YAML config with its 924 lines of code. Old configs stop working.
- `download`, THREDDS, remote stores, dask and distributed.
- ERA5, ARCO, CMIP6 and UKESM as built-in sources: they become recipes.
- Shapefiles and named regions: a region is an array.
- Figures, animation, cartopy, seaborn, and image tests.
- Memory monitoring. The choice between upwind and MPDATA: one scheme.
- Numba, JAX, Rust and web pages in this repository. Welcome elsewhere, with their own owner.

Who pays: users who don't write Python, and everybody with old configs. No user was asked.

## What must be true of the package

1. At most 1000 lines and 10 installed packages. CI fails above that; raising it is a visible choice in a PR.
2. Tracking works without network or config file, and writes no files.
3. The model names no dataset. A new source changes no file in the package.
4. Every limit, sign and balance in the step has a check that fails when that part is broken on purpose.
   Now you can remove limits and all tests pass.
5. No human step between merging and a release.

## What my script must show

- One call from the forcing in `tests/test_data` to the origin of the Rhine's rain, with a map in the terminal.
- Tagged water equals the rain in the input within 1%, computed outside the model. Origin + left + in the
  air - created equals tagged within 1e-5.
- Forcing without evaporation is refused, and the message names it.
- At least five self-checks pass, and each notices its broken model.
- **It fails** if water disappears, a check can't fail, or the package outgrows its ceiling.

I tried the script with a stand-in around the explorer *simplify* (fake self-checks, ceiling not tested). It
found a real mistake: that code tags one time step too many, 4% too much water. After correcting that, it
passes; with 10% of the origin removed, it fails.
