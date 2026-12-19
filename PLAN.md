# WAM2layers: staged improvement plan

**Approach:** most of this fits in v3.x. Work goes upstream in small batches as soon as it is ready, and v4 only holds what really breaks users: new file formats and a new config layout.

## Code style: what every commit is held to
- The smallest diff that solves the problem. No reformatting, renaming or tidying along the way; that gets its own commit.
- A one-liner beats a helper. Add a function only if it is used twice, or names a step a scientist would recognise.
- Add an abstraction only when a second case needs it. Plain functions and arrays by default; a dataclass only if it clearly shortens signatures; one class for the simulation itself; no hierarchies, registries or wrappers.
- Prefer deleting. A refactor should normally end with fewer lines in `src/` than it started with; if not, the commit message says why.
- Use what numpy, xarray and pydantic already do before writing our own.
- The main loop stays readable from top to bottom, with docstrings explaining the physics, not the syntax.

## The four boundaries we are working towards
- **Reader:** dataset-specific files in, standard variables out.
- **Integration:** 3D fields in, two-layer states and fluxes out.
- **Solver:** `step(state, fluxes, source, sink, dt)`, numpy arrays in and out; no config, files or logging.
- **Simulation:** the only place that knows about time, config, logging and output.

## How we work
- The branches and the route to upstream are described in `CLAUDE.md`, under "Working towards upstream". In short: a batch is a theme with one or more small PRs, each with one purpose. `develop` in the fork collects them, and they go upstream one by one.
- Have at most two batches waiting upstream. No `v4` branch until "Zarr and new config".
- Explore uncertain ideas in a throwaway script first; only commit code once we know the path works and stays clean.
- Commits either keep results identical or change them on purpose, never both.

## Status on 19 December 2026
PR numbers up to 25 are in the fork; #535 and higher are upstream. Open issues have lower numbers and are upstream too.

**Start here next time**
1. Check for news upstream: reviews of #542 to #547, and Ruud's reaction to #548. After each merge: sync `main`, merge it into `develop`, and resolve the conflicts in the other PRs.
2. Peter: answer mullenkamp, who wants to approve #542 and asks how. Their approval may not count for the required review, because that usually takes write access.
3. Continue with "Known bugs", starting with those that can silently give wrong results: the cell area on non-square grids, ignored typos in the config, and dew in CMIP.

Nothing is waiting for review in the fork. All tests pass on `develop`.

**Waiting upstream:** all bug fixes so far, each with its own test, at Peter's request (an exception to the limit of two):
- #543: Python 3.14 and 3.15. Best merged first, followed by release v3.3.2: on these versions, pip now silently installs a beta from 2023.
- #544: restart. #545: last period in the figure. #547: no wind.
- #542: vertical flux, and #546: periodic vertical flux. Both change results, so they belong in the same release.
- They conflict in `CHANGELOG.md`; #542 and #546 also in `calculate_fz`, and #544 and #546 in `tests/test_tracking_options.py`. Resolve this each time one is merged.

**To send upstream, in this order.** Each needs Peter's approval, with at most two waiting at a time:
1. "Packaging", see below.
2. Low-maintenance CI: branch `low-maintenance-ci`, plus commit `3187984` (CI on all PRs) and #21 (current versions).
3. Docs: #3, #4 and #5. Wait until some of the bug fixes are merged. They don't depend on anything.
4. Tests: #14, #15, and what is left of #16 and #17. Their other parts are in #544, #545 and #546. Then #22 and #24 together, which need #542; the docstring in #24 refers to the docs page in #548.
5. Tooling, after low-maintenance CI: #8 (uv), #9 (link check), #6 (lint fixes), #12 (ruff), #13 (ruff's default rules). First ask the team about uv and ruff. Formatting changes stay out of upstream for now.

The branches were not made in this order, so expect small conflicts, for example in `CHANGELOG.md`.

**Waiting for others:** the 4TU OPeNDAP server refuses connections. Peter could contact 4TU, also about the eight corrupt days in the 0.5° data (#515).

## v3.x: no breaking changes, in this order

**Green CI** (#535): done, merged upstream as #540, followed by #536 (xarray deprecations).

**Current Python versions**: in `develop`, and waiting for review upstream as #543
- Python 3.12 or newer, without an upper limit: that limit made pip fall back to an old release.
- CI tests the oldest and the newest version. The monthly checks use the newest, so that a new version reports itself.

**Packaging**: one or two small PRs, before 18 February 2027
- setuptools stops supporting our license notation on that date, after which a release may fail to build.
- Declare `requests` and `geopandas`, which we import but only get through other packages. Remove the duplicate entries.

**Low-maintenance CI**: in `develop`; not upstream yet
- The monthly checks and Dependabot only work on the default branch, so they have never run. Start the checks by hand once after the merge.
- CI installs exact versions from `uv.lock`, and actions are pinned to commit hashes. Dependabot updates both every quarter.
- A separate monthly test uses the newest dependencies and opens an issue if it fails, so nobody has to watch it.
- The developer guide describes the routine: at most an hour a month and an afternoon per quarter. Skipping a round breaks nothing.

**Clean development setup**: in `develop`; not upstream yet
- uv is the recommended setup, and ruff replaces black, isort and flake8. pre-commit runs it with a fixed version, also in CI.
- ruff's default rules are used, except two that make our code less readable.
- To do: drop mypy from the dev tools and the developer guide for now. It reports 21 errors and nobody runs it. Reconsider after "One simulation object".

**Docs and examples that work**: mostly in `develop`; not upstream yet
- The instructions, links and interactive example are corrected, and the monthly checks include the links.
- The Eiffel example runs from start to finish with a local copy of the data.
- To do: the documented build command fails with 57 warnings, mostly about links to other packages; `wam2layers==3.2.2` can't be installed on the Python 3.13 we recommend; the CMIP section talks about ARCO-ERA5; the section on tests is outdated; the release template contains two templates.
- To do: `wam2layers download` fails, because the 4TU OPeNDAP server refuses connections from both of us. Contact 4TU, or look for a plain HTTP download. Then also run the Volta example.

**Vertical flux fix** (#539): in `develop`, and waiting for review upstream as #542
- For the Eiffel example, total `e_track` increases by 1.9%, with nearly the same pattern. Propose a release once it is merged.

**Sturdier tests**: in `develop`; not upstream yet
- The regression tests check all output variables. The figure test checks the results, the data in the figure and the image, in that order.
- Moving regions, periodic boundaries and restart are tested by comparing two runs that should be equal.
- These tests found three bugs, which are fixed: the figure left out the last period, the vertical flux was not periodic, and restart failed (#309).

**Physical tests** (#357): in `develop`; not upstream yet
- A round trip with constant wind, and a comparison of forward and backward tracking between two regions. They notice most deliberate errors in the model, and the regression tests notice the others.
- Skipped: the dateline is covered by the test for periodic boundaries, and solid-body rotation adds little. An atmosphere at rest led to #23.

**Numerical diffusion**: in `develop`; the docs page is upstream as draft #548, for feedback from Ruud
- The round trip shows how much the upwind scheme smears out the moisture. Each step moves a fraction C (the Courant number) of the moisture to the next cell, which is a random walk. In a script, the spread matches that theory within 1.5%: per step, the variance grows by C(1-C)dx² in x and in y, and the covariance by -CxCy dx dy.
- So it is directional. With wind along the grid, moisture only spreads along the wind: 137 km after one day, for 10 m/s, 0.25° and steps of 600 s. With diagonal wind it spreads in all directions, and most across the wind. Tracking back adds the same amount again, instead of undoing it.
- It decreases with a finer grid, and increases slightly with a smaller timestep.
- The round trip test checks the spread against this theory (#24). The docs page explains it with a movie, which is made when the docs are built (#25). The page on the simulation ("One simulation object") can be made in the same way.
- Idea from Peter: give an estimate for a real experiment in the log, e.g. "numerical diffusion so far: about 300 km". In each step, calculate C(1-C)dx² and C(1-C)dy² from the fluxes and states, average them over the tracked moisture, and add them up; the square root is a distance. Moisture that is tagged later has had less time to spread, so the average needs some thought.
  - Try it in a script first, on the Eiffel example. Compare it with the difference between runs with another timestep, and on a coarser grid.
  - It only includes the numerical scheme, so the message must say so. Differences in wind and the vertical mixing (`kvf`) also spread the moisture.
  - The same numbers could give the suggested timestep in the log (#395).
- Not covered yet: wind that varies in space and time, and the extra spread through vertical mixing. Use this as the yardstick for a second numerical scheme (#262), and for advice on the timestep (#141).

**Known bugs**, one commit each
- Cell area on non-square grids, `~` in paths, `levels: all`, and dew in CMIP, which seems to be subtracted from precipitation (not tested yet). Delete unused code, such as `analysis/checks.py` (#384 is about this file, so ask first) and `check_advection.ipynb`, which imports a function that no longer exists.
- `mask_with_regionmask` selects regions by position, but regions outside the data are left out first. On a regional grid it can select the wrong region, or crash.
- If the server returns an error, both download commands save the error page as if it were data.
- A typo in an optional setting is ignored: with `tracking_domian`, you silently get the full domain.
- Deprecated xarray calls remain in the ERA5, CMIP and ARCO code and in the figures (#536 only fixed `io.py`).
- ERA5 rain and evaporation are totals over the past hour, but we use them as values at that time, so they seem to be half an hour off (#360). Measure the effect before "One simulation object"; a fix changes results.
- Small, when we are in that code anyway: #310, #395, #495.
- `time_bnds` assumes full output periods, so it is wrong if a run starts or ends halfway a period.
- The figure of the output probably can't find its files if the tracking period doesn't start at a multiple of `output_frequency`, and `visualize input` seems to skip the last files too (`dates[:-1]`). Both are from reading the code, not tested.

**Reliable OPeNDAP** (#506)
- Likely cause, from the code: every hour of data opens the remote file twice and never closes it, and you found that a second open of the same file fails. The retry only catches `IndexError`, while users report `RuntimeError`.
- Proposed fix: open each daily file once, read the subdomain for the whole day in one go, and close it. That should also remove most of the waiting, and perhaps the retry code. Keep hourly reads for large local files if memory requires it.
- Try this in a short script against the 4TU server first; I couldn't connect to it today. If the server itself is the problem, stop, and recommend downloading first; then fix the cropping there (#513).

**One simulation object** (#361, #260)
- Send this as several small PRs, so that the steps with identical results stay visible upstream.
- The two directions are nearly the same calculation: backward flips the fluxes and swaps source and sink. Forward, evaporation is the source and rain the sink; backward, the reverse. So one `step` function can serve both, given source, sink and the sign of time.
- After a restart, the percentages in the log are wrong (`inf`, `nan` or far above 100%), because they miss the moisture tagged before. Solve that here.
- First move numpy conversion, logging and file writing out of the numerics, then merge. Small steps, with identical results after each commit.
- On top, one small class that holds only config, time and state:
  `sim = Simulation(config)`, `sim.step()`, `sim.run()`, with the current fields available for plotting.
- The command line stays the main way to use the model, and the one we support and document first. `Simulation` is the same thing with more control, so it needs no second set of features.
- Once it is stable, add one docs page that explains how the model works by stepping through a small simulation, using the test data in the repository. It replaces the interactive example and the "Idea" box, and is run when the docs are built, so it can't go out of date unnoticed.
- The command line becomes `Simulation(config).run()`, replacing both `run_experiment` functions.
- `sim.step(backward=True)` is possible, but reversing halfway only makes sense for pure transport. With rain and evaporation, the tracked water means something different in each direction: "came from A" or "will rain in B".

**Pluggable input data**
- First add a small CMIP test (#422): the CMIP and ARCO code is hardly tested.
- Split `preprocess()` into compute and write. On-the-fly preprocessing then means calling the compute part from the loop.
- CMIP7, with table and variable names as settings (#423).
- NextGEMS: integrate on healpix, then regrid only the 2D results to lat-lon, so the solver doesn't change.

**Faster solver**
- Try numba on the isolated `step`, and keep it only if the gain justifies the dependency; the baseline is 0.21 s per step at 0.25°. Coordinate with #538.

**Better plots**
- Plotting functions accept a dataset and return axes; fix `visualize input` (#498).

## v4: breaking changes only

**Zarr and new config**
- Zarr for intermediate data and output, replacing `xarray_append.py`, with one store per run that can be opened during the run for monitoring. Config in sections. Published netCDF and OPeNDAP input stays readable.
- Before release, go through all skills in [rseng-agent-skills](https://github.com/fdiblen/rseng-agent-skills) (so far we read five of the 67) and run its read-only `rseng-check` audit, without installing the pack. Adopt only what fits our code style rules.
- Before release: rerun the v3 paper cases, write a migration guide, and have others try a release candidate.

## Later, only if needed
Rust backend, dask decomposition, native healpix solver, second numerical scheme (#262), age and distance tracking (#306). "One simulation object" should make most of these possible, but we add no code in advance for them.

## Questions for you
1. Who can review a batch now and then? The pace should follow their time, not ours.
2. The vertical flux fix and some known bugs change results. Is that acceptable in v3.x releases with a clear changelog entry (my assumption)?
3. Should "Pluggable input data" or "Faster solver" come first? They are independent.
4. Is the core team fine with uv and ruff as the standard tools? Both affect every contributor.
