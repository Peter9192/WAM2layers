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
- **Solver:** `step(state, forcing, dt)` holds the whole algorithm, including the vertical flux. Plain arrays in and out; no config, files or logging.
- **Simulation:** the only place that knows about time, config, logging and output.

## How we work
- The branches and the route to upstream are described in `CLAUDE.md`, under "Working towards upstream". In short: a batch is a theme with one or more small PRs, each with one purpose. `develop` in the fork collects them, and they go upstream one by one.
- Two phases: first trailblaze until we have a good view of where we want to go, then go back and get there step by step with clean, small PRs. See "Trailblazing".
- Have at most two batches waiting upstream. No `v4` branch until "Zarr and new config".
- Explore uncertain ideas in a throwaway script first; only commit code once we know the path works and stays clean.
- Commits either keep results identical or change them on purpose, never both.

## Status on 20 December 2026
PR numbers up to 25 are in the fork; #535 and higher are upstream. Open issues have lower numbers and are upstream too.

**Start here next time:** the third round of "Trailblazing" below: more layers. The status upstream was last checked on 20 December: mullenkamp approved #542 after checking it locally (it may not count for the required review, as they have no write access); no other news on #542 to #548.

**When we go back to clean PRs**
1. Check for news upstream: reviews of #542 to #547, and Ruud's reaction to #548. After each merge: sync `main`, merge it into `develop`, and resolve the conflicts in the other PRs.
2. Peter: answer mullenkamp, who wants to approve #542 and asks how. Their approval may not count for the required review, because that usually takes write access.

In the fork, only draft #26 (`trailblaze`) is open; it is not meant to be merged. All tests pass on `develop`.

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

## Trailblazing
The branch `trailblaze` (draft #26 in the fork) tries out most of this plan. `trailblaze/FINDINGS.md` on that branch reports the first round; the sections below say what it changes. Continue there, after merging `develop` into it to get this plan:
- Commit only to `trailblaze`: nothing to `develop`, nothing upstream. Small commits, so that we can reuse them.
- Try every item far enough to know if it works, what it costs and what it looks like. Write down roadblocks, measurements and choices for Peter in `FINDINGS.md`.
- A negative result is fine: say so and go on.

The first two rounds are done; the second is reported at the top of `trailblaze/FINDINGS.md`, with a target structure and a list of 15 clean PRs. Don't rewrite the v3.x section below around that list yet: that waits until the target is clear, layers included.

**Third round: an n-layer core, with a two-layer wrapper**
Goal: find out whether the solver can work with any number of layers, so that a two-layer and an n-layer command share everything except the output format. Peter: always a layer dimension internally, no `fx_lower` and so on; but it is a big step away from the original code, so it is not yet decided that we want it upstream.
- Core: every array with layers is [L, M, N], and L is never written in the code. fz lives on the L-1 interfaces between layers, like the face fluxes horizontally.
- `calculate_fz`: a cumulative sum of the residuals from the bottom layer up, distributing the closure error over the layers by their moisture, as now.
- Vertical transport: an upwind flux and dispersion per interface, then the difference along the layer axis, with zero flux at the surface and at the top.
- Limit on fz: per interface, from the two adjacent layers.
- Excess moisture in `move`: pushed up through the column, then down. Find the simplest rule that keeps moisture conserved.
- First check: with two layers, the results are identical to today, in a separate commit.
- Internally, `State` and the output always have a `layer` dimension. Only the two-layer wrapper (files, output, plots) turns it into the names used now (`_lower`, `_upper`), so the current CLI and file formats stay as they are.
- Preprocessing: integrate into layers between a list of boundaries (fractions of surface pressure), on the fly from the raw Eiffel model levels.
- A trailblaze command, or script, for n layers that writes the layer dimension.
- Experiment: Eiffel with 2, 3, 5 and 10 layers. How far does `e_track` move from two layers, does it converge, what does it cost, how often does the limit on fz act, and what to do with `kvf` for thin layers?
- Write down in `FINDINGS.md`: how much code changes, whether the core became simpler, and whether an n-layer option is worth a PR, or should stay a branch.

**Done when** we can describe the target: the structure of the code, which of these ideas we keep, and a list of clean PRs to get there. Then rewrite this plan around that list.

**Don't wait too long with** "Packaging", which has a deadline, and the CMIP fixes, because CMIP results may be wrong now.

## v3.x: no breaking changes, in this order

**Green CI** (#535): done, merged upstream as #540, followed by #536 (xarray deprecations).

**Current Python versions**: in `develop`, and waiting for review upstream as #543
- Python 3.12 or newer, without an upper limit: that limit made pip fall back to an old release.
- CI tests the oldest and the newest version. The monthly checks use the newest, so that a new version reports itself.

**Packaging**: one or two small PRs, before 18 February 2027
- When we build a wheel, setuptools warns that our license notation must change by that date, "or your builds will no longer be supported".
- Declare `requests` and `geopandas`, which we import but only get through other packages. Remove the duplicate entries, and `seaborn` and `distributed`, which we never import.
- Done on `trailblaze`, which builds without warnings, except that `seaborn` and `distributed` are still there.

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
- The to-dos below are done on `trailblaze`, except for the download.
- To do: the documented build command fails with 57 warnings, mostly about links to other packages; `wam2layers==3.2.2` can't be installed on the Python 3.13 we recommend; the CMIP section talks about ARCO-ERA5; the section on tests is outdated; the release template contains two templates.
- To do: `wam2layers download` fails, because the 4TU OPeNDAP server refuses connections from both of us. Contact 4TU, or look for a plain HTTP download. Then also run the Volta example.

**Vertical flux fix** (#539): in `develop`, and waiting for review upstream as #542
- For the Eiffel example, total `e_track` increases by 1.9%, with nearly the same pattern. Propose a release once it is merged.

**Sturdier tests**: in `develop`; not upstream yet
- The regression tests check all output variables. The figure test checks the results, the data in the figure and the image, in that order.
- Moving regions, periodic boundaries and restart are tested by comparing two runs that should be equal.
- These tests found three bugs, which are fixed: the figure left out the last period, the vertical flux was not periodic, and restart failed (#309).
- Still missing. We broke the code on purpose in 11 ways: the workflow tests missed 5, and the other tests caught 3 of those. No test notices it if the limit on the vertical flux is removed, or if excess moisture no longer moves to the other layer. Add a small unit test for each.
- Eiffel does notice both, but its input is 2 GB. Make it an optional test that runs if the data is available, and see if a smaller version can run in CI.

**Physical tests** (#357): in `develop`; not upstream yet
- A round trip with constant wind, and a comparison of forward and backward tracking between two regions. They notice most deliberate errors in the model, and the regression tests notice the others.
- Skipped: the dateline is covered by the test for periodic boundaries, and solid-body rotation adds little. An atmosphere at rest led to #23.

**Numerical diffusion**: in `develop`; the docs page is upstream as draft #548, for feedback from Ruud
- The round trip shows how much the upwind scheme smears out the moisture. Each step moves a fraction C (the Courant number) of the moisture to the next cell, which is a random walk. In a script, the spread matches that theory within 1.5%: per step, the variance grows by C(1-C)dx² in x and in y, and the covariance by -CxCy dx dy.
- So it is directional. With wind along the grid, moisture only spreads along the wind: 137 km after one day, for 10 m/s, 0.25° and steps of 600 s. With diagonal wind it spreads in all directions, and most across the wind. Tracking back adds the same amount again, instead of undoing it.
- It decreases with a finer grid, and increases slightly with a smaller timestep.
- The round trip test checks the spread against this theory (#24). The docs page explains it with a movie, which is made when the docs are built (#25). The page on the simulation ("One simulation object") can be made in the same way.
- Idea from Peter: give an estimate for a real experiment in the log, e.g. "numerical diffusion so far: about 300 km". In each step, calculate C(1-C)dx² and C(1-C)dy² from the fluxes and states, average them over the tracked moisture, and add them up; the square root is a distance. Moisture that is tagged later has had less time to spread, so the average needs some thought.
  - Tried in a script: about 240 km for Eiffel. The check was not conclusive (4 times too high for a coarser grid), so keep it out of the log for now.
  - It only includes the numerical scheme, so the message must say so. Differences in wind and the vertical mixing (`kvf`) also spread the moisture.
  - The same numbers could give the suggested timestep in the log (#395).
- Not covered yet: wind that varies in space and time, and the extra spread through vertical mixing. Use this as the yardstick for a second numerical scheme (#262), and for advice on the timestep (#141).

**CMIP fixes**, together in one release
- CMIP6 files run from south to north and nothing turns them around, so moisture moves in the wrong north-south direction, without an error. Confirmed with artificial files; check it with a real one, then warn people who used CMIP.
- For data that is already preprocessed, try to sort the latitude when loading, with a warning, instead of stopping.
- Dew was subtracted from rain, and cells on non-square grids had the wrong area. `levels` is ignored (not fixed yet).
- Rain half an hour off (#360): small for hourly data (`e_track` +0.2%), but for 6-hourly data it is 3 hours, and `e_track` changes by 5%. Use the total of the period we are in instead of interpolating. This changes results.

**Known bugs**, one commit each; fixed on `trailblaze` unless it says otherwise
- `~` in paths, `levels: all`, unused code, deprecated xarray calls, `time_bnds` for incomplete periods, gained moisture with the wrong sign in the log, and `visualize input`, which always stops with an error.
- If the server returns an error, both download commands save the error page as if it were data.
- Not fixed: `cmocean` uses something that matplotlib removes in version 3.13; the colour bar of the input shows the unit of the flux; #310 and #495 (not looked at).

**Input checks** (#384)
- `analysis/checks.py` was turned off because it caused more problems than it solved, but Peter wants something like it. It also has bugs: `check_range` hardly looks at the upper limit. Replace it rather than repair it.
- Idea: one table with limits per variable, and one function that reports everything it finds in one message. Use it on preprocessed data.
- We can't foresee how people use the model, so everything can be overruled: strange values give a warning, and a wrong structure gives an error that a setting turns off.

**Config**: all fixes in one PR
- `~` in paths, `levels`, and a warning for unknown settings (with `tracking_domian`, you silently get the full domain).
- More elegant, but still easy to maintain for researchers: one date type that can read and write itself, so that `to_string` and `convert_dates` don't need lists of dates. Reading a date depends on `calendar`, so try if that stays simple.
- Create folders when writing, not when loading the config. Sections are for v4.

**Regions** (`utils/tagging_region.py`)
- This code has been checked less than the rest. Regions were selected by position instead of number, and two regions gave a mask of 0.5 (both fixed on `trailblaze`). From reading the code: without a region number, only the first shape in a file is used, and the zoomed map changes the sign of longitudes.
- Most of it is duplicate plotting code. Rewrite it as one short function that makes the mask, plus the general `plot_map`. Combine it with `utils/shapefile_mask.py`, and test it on a regional and a global grid.

**Reliable OPeNDAP** (#506)
- Read each day once instead of every hour twice. On a local server: 12 requests instead of 400, and 5 s instead of 36 s.
- If a response is cut off, the netCDF library can return random numbers without an error. We check for impossible values and try again, but can't notice everything. So recommend downloading first; then fix the cropping there (#513).
- Must be tested on a live server before it goes upstream. 4TU's OPeNDAP server still refused connections on 20 December, although their website works. Another public server can show the general behaviour.

**One simulation object** (#361, #260)
- Works on `trailblaze`: one `step` for both directions, and a small class with `sim.step()` and `sim.run()`. Same results, about 580 fewer lines. The percentages after a restart are right, and a docs page steps through a simulation. Peter likes both the class and the `step` function in `core.py`.
- `run_experiment` may disappear, also in v3.x.
- To improve: `Simulation.step` is too long, and the algorithm is split between it and `core.step`. Try:
  - `State` and `Forcing`: plain containers with numpy arrays, which also suit JAX and Rust.
  - Something that returns the `Forcing` for a given time, and keeps only the two surrounding hours in memory. It uses xarray to find the right times and numpy to interpolate, and replaces the LRU caches. A first try took 16.5 instead of 21.7 s for Eiffel, with identical `e_track`.
  - `core.step(state, forcing, dt)` holds the whole algorithm; `Simulation.step` only takes care of time, tagging and totals.
- Send this as several small PRs, with identical results after each, so that the steps stay visible upstream.
- The command line stays the main way to use the model, and the one we document first. `Simulation` is the same thing with more control.

**Stabilisation** (#141, #395)
- Peter suspects that we don't need `stabilize_fluxes`, and for Eiffel that is right. Compared with a timestep of 60 s, 2.3% of `e_track` ends up in another place with stabilisation at 480 s, and only 0.3% without it. At 240 s it makes no difference.
- It is too strict: it changed 13% of the cells in the upper layer, while 0.08% really lost more water than they had.
- Near the poles the cells are narrow, so global runs probably do need something. Try: check the real outflow of each cell, and take smaller steps where needed instead of reducing the wind. Test this on a global case with realistic wind. It changes results.

**Profiling**
- Peter likes the profiling, so keep it. Report the time and peak memory for reading, calculating and writing at the end of every run, in the same way for preprocessing and tracking.

**Pluggable input data**
- Done on `trailblaze`: a small CMIP test (#422), and `preprocess()` split into compute and write. With that, tracking without preprocessing first works in a script. ARCO works with real data.
- CMIP7, with table and variable names as settings (#423).
- NextGEMS: integrate on healpix, then regrid only the 2D results to lat-lon, so the solver doesn't change.

**Faster solver** (#538)
- Eiffel went from 89 to 26 s without new dependencies, mostly by reading less often and using numpy. Next is the interpolation, see `Forcing`.
- JAX looks best: it runs our numpy code with two small changes, and agrees within about 1e-6. Per step, for the calculations only: 3.3 ms with numpy, 1.0 on the CPU and 0.06 on a laptop GPU for Eiffel; 97, 21 and 2.6 ms for a global 0.25° grid. Try it in a full run, where reading and copying data count too. Keep it an optional dependency.
- Numba makes `step` 3 times faster with loops (7 times with 8 threads). A stencil, which is what Peter had in mind, was not tried.
- Rust: Peter is still interested. Compare it with JAX once `step` has its final form, including the work of building packages for all platforms.
- Dask: not needed to fit tracking in memory. A global run at 0.25° (80°S to 80°N) uses 550 MB. Preprocessing was not measured.

**Movie and GUI**
- `plot_map` on `trailblaze` accepts any field and returns the axes (#498). Build on that.
- `wam2layers animate config.yaml`: step through a `Simulation` and save a movie, like the one in the README. GIF works without ffmpeg; mp4 can be optional, with a package that includes it.
- GUI in the browser, as an add-on that only talks to `Simulation`: a small local server and one page, with play, pause and a map. It must be simple and work on a laptop, Mac, WSL and HPC (through an SSH tunnel). Don't write the solver again in the browser.
- With a GPU, live animation should be possible, in the style of Sebastian Lague. Try that after JAX and the prototype.

## v4: breaking changes only

**Zarr and new config**
- Zarr for intermediate data and output, replacing `xarray_append.py`, with one store per run that can be opened during the run for monitoring. Config in sections. Published netCDF and OPeNDAP input stays readable.
- Before release, go through all skills in [rseng-agent-skills](https://github.com/fdiblen/rseng-agent-skills) (so far we read five of the 67) and run its read-only `rseng-check` audit, without installing the pack. Adopt only what fits our code style rules.
- Before release: rerun the v3 paper cases, write a migration guide, and have others try a release candidate.

## Later, only if needed
Dask decomposition, native healpix solver, second numerical scheme (#262), age and distance tracking (#306). "One simulation object" should make most of these possible, but we add no code in advance for them.

## Questions for you
1. Who can review a batch now and then? The pace should follow their time, not ours.
2. The vertical flux fix and some known bugs change results. Is that acceptable in v3.x releases with a clear changelog entry (my assumption)?
3. Can you contact 4TU about the OPeNDAP server?
4. Is the core team fine with uv and ruff as the standard tools? Both affect every contributor.
