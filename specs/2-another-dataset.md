# 2. The same rain in another dataset

*Do we find the same origin if we use another reanalysis? And how much work is it to add my own data?*

```python
import wam2layers as wam
from wam2layers.datasets import era5, merra2

period = "2021-07-10", "2021-07-15"
runs = {}

wam_input = era5.prepare(*period, box=(-50, 30, 30, 60), files="era5/*.nc")
tags = wam.create_tags(
    wam.load_region("eiffel.shp", wam_input), wam_input, "2021-07-13", "2021-07-15"
)
runs["ERA5"] = wam.track(wam_input, rain=tags)

wam_input = merra2.prepare(*period, box=(-50, 30, 30, 60), files="merra2/*.nc4")
tags = wam.create_tags(
    wam.load_region("eiffel.shp", wam_input), wam_input, "2021-07-13", "2021-07-15"
)
runs["MERRA-2"] = wam.track(wam_input, rain=tags)

print(wam.compare(runs))  # found, left the domain, and how much is somewhere else
wam.plot_comparison(runs)  # the maps next to each other
```

**Why this one.** Another dataset is the best test of the input format. MERRA-2 differs from ERA5 in what matters: grid cells of 0.5 by 0.625 degrees, water and wind every 3 hours, and rain and evaporation as hourly averages.

## Done when

1. The script runs as written, on a small sample of both datasets that is in `tests/test_data`.
2. Adding the dataset took one script, one line in `cli.py`, and a sample for the tests. The core (`tracking.py`, `transport.py`, `io.py`, `checks.py`) didn't change.
3. The same tests run for every dataset, with one line to add a dataset:
   - `check_input` gives no errors and no warnings
   - the water balance closes as well as we expect for that dataset, with the limit written next to the sample
   - with the wind reversed, or evaporation with the wrong sign, it closes worse
   - `prepare` for two days is the same as for each day apart
4. `compare` works for runs on different grids. It first moves both to the coarsest grid, and keeps the total amount of water the same.
5. `compare` of a run with itself gives 0% somewhere else, and of two maps without overlap 100%.
6. The user guide has a page "Use your own data", that follows these steps.

## How far are we

- The four scripts that we have give the same format, and the core doesn't know the dataset. So point 2 should be possible, but we never tried it with really new data.
- There is no `compare`. The number that we use ourselves ("misplaced") is only in private scripts, for one grid.
- Files of ERA5 are made with separate download scripts. A better version is on the branch `feature/download-era5`.
- `load_region` uses only the first shape of a shapefile, without a warning.

## Decide first

- **Which dataset?** Advice: MERRA-2. Other options are JRA-3Q (6-hourly), or a second climate model, see [workflow 4](4-warmer-climate.md). Step 1 checks if we can get the data. MERRA-2 probably needs a free account of NASA.
- **Does `prepare` also download?** Advice: no. Downloading is another function in the same script, so that you can prepare files that you already have.

## Steps

1. **Get one day** of the second dataset, and write down variables, times, units and size. Decide if we go on.
2. **The same tests for each dataset**, for those that we have now. Point 3.
3. **The new script**, and the page. Points 2 and 6.
4. **`compare` and `plot_comparison`.** Points 1, 4 and 5.

Needs step 1 of [workflow 1](1-cloud-to-report.md).

## Not in this spec

Grids without regular latitudes and longitudes, such as CERRA or HEALPix. More than two layers.
