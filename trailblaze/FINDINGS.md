# Findings of the trailblazing session, 20 December 2026

Everything is on the local branch `trailblaze`, which starts at `develop`. Nothing was
pushed, and nothing upstream was read or changed. All tests pass on Python 3.12 and 3.15.
This branch is for learning: take commits from it, but don't merge it as a whole.

## New problems, not in the plan yet
1. **CMIP: moisture moves in the wrong north-south direction.** CMIP6 files run from south
   to north, our solver assumes north to south, and nothing turns them around. The model
   doesn't give an error. On the Rhine case with reversed latitude, the
   correlation of `e_track` with the right answer is 0.85 after one day
   (`latitude_order.py`). Confirmed with artificial files, not with real CMIP files.
2. **OPeNDAP can return random numbers without an error.** If a response is cut off, the
   netCDF library only prints a line, and the model continues. This may explain strange
   errors in #506, and perhaps the corrupt days (#515), but I couldn't test against 4TU.
3. `mask_with_regionmask` with two regions gives a mask of 0.5 instead of 1 (with three
   0.33), so too little moisture is tagged.
4. `wam2layers visualize input` always stops with an error.
5. Gained moisture has the wrong sign in the closure in the log.
6. In CMIP, the setting `levels` is ignored. Not fixed.
7. `cmocean` uses something that matplotlib removes in version 3.13. Not fixed.
8. Our files store time as 64-bit integers, which OPeNDAP 2 doesn't support.

## What was done per theme
- **Packaging:** done; builds without warnings. `seaborn` and `distributed` are never
  imported, and could go as well.
- **Docs:** the documented build command now succeeds (it had 57 warnings). All to-dos are
  done, except the 4TU download.
- **Known bugs:** confirmed and fixed, with tests that fail without the fix (except for
  the deprecated xarray calls, which have no test of their own).
  Not done: #310 and #495, because I didn't look at upstream issues. On a grid of 1 by 2
  degrees, cells were a factor 2 too large. Dew in CMIP was indeed subtracted from rain.
- **Rain half an hour off (#360):** measured with `rain_half_hour.py`, not fixed. For
  hourly data, `e_track` changes by 0.2% and 0.5% of it moves. For 6-hourly data, as CMIP,
  the shift is 3 hours: 5% and 2.3%. The fix is small: use the total of the period we are
  in, instead of interpolating. It works for both, because both label the end of a period.
- **OPeNDAP:** one read per day takes 12 requests instead of 400, and 5 s instead of 36 s
  on a local server. I also ran it 7 times with a server that cuts off 2 to 3% of the
  responses: 5 runs were right, 1 stopped with an error (I added a check for that, after
  which it worked), and in 1 run damaged data went unnoticed (difference of 0.01%).
- **One simulation object:** works. One `step` for both directions, plain arrays in and
  out, and one small class. Results are equal within 4e-7 (rounding), also for Eiffel.
  `src/` has about 580 lines less. Percentages after a restart are right. There is a docs
  page that steps through a simulation.
- **Pluggable input:** CMIP has a test. Calculating and writing are separate, and tracking
  without preprocessing first works in a script of 50 lines. ARCO works with real data.
  Not tried: CMIP7 and NextGEMS, as I have no data.
- **Faster solver:** Eiffel went from 89 to 26 s, only by reading data once per day and by
  removing xarray from the calculations. Numba makes `step` 3 times faster (7 times with 8
  threads), but `step` is only about 15% of the time for Eiffel, and half for global data.
- **Numerical diffusion in the log:** possible, and cheap. The estimate for Eiffel is 240
  km, where the sources are spread over 1220 km. My check was not conclusive: the right
  order of magnitude for other timesteps, but 4 times too high for a coarser grid.
- **Plots:** `plot_map` accepts any field and returns the axes. To do: the colour bar of
  the input still shows the unit of the flux.
- **Zarr:** appending works, also backward, and the store can be read during the run. But
  time then decreases, and there are many small files (106 instead of 4).

## Roadblocks
- 4TU still refuses connections, so the example downloads and OPeNDAP can't be tested.
- No real CMIP or NextGEMS data here.
- We can't fully detect damaged OPeNDAP data. Options: download everything twice and
  compare, or advise `download-from-config` first. I would do the latter.
- Several commits build on each other, especially after "Use the same calculation for
  forward and backward tracking". The bug fixes before it can be taken one by one.

## Suggested updates to the plan
1. **Put the CMIP fixes first** (direction, dew and cell area, with the CMIP test), in one
   release. Check the direction with a real file, then warn people who used CMIP.
2. Then Packaging, because of the deadline of 18 February.
3. Then the region masks, `visualize input`, and the smaller bugs.
4. Change "Reliable OPeNDAP": one read per day plus the check, and recommend downloading
   first. It no longer depends on 4TU, except for a last test.
5. "One simulation object" is feasible as four PRs: `step`, `Simulation`, plain arrays, and
   the log. It removes `run_experiment`, which our docs mentioned; decide if that is fine
   in v3.x or needs a short deprecation.
6. Fix #360 together with CMIP: for hourly data it hardly matters, for 6-hourly it does.
7. Move "Faster solver" to "Later". Reading and interpolating data is the larger part.
8. Keep the diffusion estimate out of the log until it has a better check.
9. Add: replace `cmocean` or wait for a new version; remove `seaborn` and `distributed`;
   `levels` in CMIP.

## Decisions for Peter
- May wrong latitude in existing files stop the model, as it does now, or only warn?
- May typos in the config give an error in v4? Now it is a warning.
- Is it fine to delete `analysis/checks.py` (#384)? It is a separate commit.
