# The toolmaker's dream

## My ideal WAM2layers
You have air from anywhere: ERA5, a climate model, a weather forecast, a server.
You write a **recipe**: which variable is humidity, wind, rain, and what kind of levels there are. A few lines,
in your own script. The package reads units, order, longitudes and calendar from the data itself. It
refuses what can't be right, naming *your* variable.

Then you ask **questions**: a dictionary of tags. A tag says which water (rain, evaporation, what is in the air now),
where (box, shapefile, mask, a region that moves) and when. Ask one or three hundred; the answers come
from one pass over the data. The direction follows from the question: rain goes back, evaporation goes
forward.

Air in levels or already in layers: the same function takes it. ERA5 and CMIP6
are just recipes that we ship.

## What I gladly sacrifice
- The closed list of datasets: `Literal["era5", "arco-era5", "cmip6", "ukesm"]` in the config, and `DATASETS`.
- The one large config, and `tracking_direction`, `level_type`, `calendar` and `input_frequency` as settings:
  the question or the data says them.
- One tagging region per run, the names `e_track`, `p_track`, `tagged_precip`, and old output files.
- `preprocess` as a required stage, and its command per dataset. Stored layers are a cache.
- A simple inside.

## What must be true of the package
1. **A new source changes no file in the package.** Test: the script runs.
2. **Our own sources use the same public door.** Test: nothing outside the ERA5 recipe contains the word `era5`.
3. **Tracking knows no source, file, config or region.** Test: importing the step loads no xarray, and it takes made-up arrays.
4. **Tags are a dimension.** Test: a hundred tags read each input time once, and give the same as a hundred runs.
5. **Every input passes one check, with units.** Test: a wrong unit stops with the user's variable name.

## What my script must show
- ERA5 disguised as a foreign model (names, units, calendar, signs, axes) gives the **same map** as ERA5 itself, within 0.01% of its largest value.
- Four regions in one call; two halves add up to the whole box.
- Air that is already in layers, tracked forward, goes through the same function.
- All tagged water is found, still in the air, or gone over the edge: within 0.1%.
- **It fails** if a source needs an edit in the package, if a flipped axis or sign slips through, or if
  humidity that is 1000 times too large gives a map instead of an error.

**Is this possible?** I ran the script on `base` with 60 lines of glue, in 17 s. All checks passed; the disguised
map was identical. With one wind reversed, rain in a wrong unit, or a shift of one cell, it failed.
The glue ran each tag separately and edited a config for it.
So demands 2 to 5 are untested wishes. Real foreign data is messier.
