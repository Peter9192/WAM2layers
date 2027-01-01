# WAM2layers: from exploring to a clean branch

Agreed on 24 December 2026.

**Status (1 January 2027):** steps 0, 1 and 2 are done, and most of step 3. `develop_next` has a script per dataset (#101), the new tracking (#104) and settings as function arguments, without `Config` (#108). `CLAUDE.md` describes the code as it is now, and `CHANGELOG.md` what changed for users. In the fork, the specs (#112), the proposals #109 to #111 and the old drafts #20 and #26 are open. The branch `pr-previews` only has images for PRs.

**Now: two pieces of work next to each other** (Peter, 1 January; two agents, started on 1 January). This replaces the workflows one by one in the list below:
- **Examples**: the cases of the `trailblaze` page `docs/examples.md` in an adapted form, with the scripts of workflows 1 and 2. Forward, backward, extremes, a storm, recycling and climate models. For the climate models it's a proof of concept with as many models as possible: a week is enough.
- **Stress test of the core assumptions**: the boundary between the layers, `kvf`, numerical diffusion, the number of input levels, and two layers against three and against all levels. More than two layers only goes into the core if it removes the two-layer jargon without changing the look and feel; otherwise it is a separate exercise.
- **#111 stays clean** (Peter): it only gets improvements of the existing code, that make new things possible. So both make PRs into `proposal/gradual` only for those, and for this work that branch is the base instead of `develop_next`. #108 goes in. #114 and #115 are not merged into it: their general improvements are taken out, by theme. Scripts, new datasets, example pages and studies go in separate PRs, or perhaps later to `WAM2layers/user-examples`, so that unfinished proofs of concept don't blur the discussion about #111.

**Decisions on the list of ideas** (Peter, 1 January). Left open: what has landed, and a few questions.
- *Into #111*: one function for all regions, with a docs page, and the region always logged and visible in figures and report; `mixing_factor` as the one name for `mixing` and `kvf`; `input_frequency`, `periodic_boundary` and `calendar` from the data; `check_input` when tracking starts, in the workflow but not in `track`; lighter compression; one line about provenance in your own figures; remove unused packages and mypy; one line about peak memory in the log, if it isn't intrusive; very strong mixing mixes the layers completely, instead of swapping them; `dap4` downloads warn that they are unstable instead of stopping.
- *New PRs after #111*: (1) a dynamic timestep that needs no flux limit, together with the limit as a setting that you have to give with a fixed timestep, the exact limit for the vertical flux, a limit on only what really leaves a cell, and a warning for high latitudes, where even a dynamic timestep needs very many steps; (2) water that appears or vanishes treated the same in both directions, with a test where A and B are far apart; (3) improvements of the docs: a build without warnings, explanations, the Python functions, example workflows, and the theory page with equations 12 to 14. `parallel_preprocess` goes from the commands once the docs show how to do several days at once; (4) a simpler method for pressure levels ([#135](https://github.com/Peter9192/WAM2layers/issues/135)).
- *Later*: a warning if the balance doesn't roughly close, repairing `dap4`, and the exam with known mistakes; also CMIP7 (now only check if the core could handle it), new names for commands, the files at 4TU, easier releases, other grids than flat maps ([#113](https://github.com/Peter9192/WAM2layers/issues/113)), several regions at once (each pixel, or each shape in a shapefile), better diagrams of the structure (Structurizr), and watching a run on a map ([#136](https://github.com/Peter9192/WAM2layers/issues/136)). *Dropped*: a migration guide towards v4, `pandera`, `to_layers`, locks for scripts, a config form or upgrade, a movie from the command line, a library of runs, and classes, JAX or Rust in the core.
- *New datasets*: ERA5 (CDS and ARCO) and CMIP6 stay in the package. JRA-3Q, MERRA-2 and CERRA get draft PRs of their own, that may be merged later, but show now if the core needs anything for them.
- *Principle for the command line*: it supports the standard workflow with small variations. For anything else, such as preprocessing on the fly, users write a script with our functions, and the docs show how.
- *Ready for review* (1 January): the examples agent is done. For #111, in this order: #116, #118 to #127, #129 and #131. Next to that: the datasets #132 to #134, the examples #138 and the trial #130. Checked together: all tests pass, and the Eifel case is identical to #111. After that #117 (layers) and #137 (strong mixing): they conflict with the series, so take the commits of `trial/series-and-layers`, where that is solved.
- *The stress test is done* (#128, not for #111). Vertical mixing matters most: other ways to mix put 13 to 44% of the sources or rain elsewhere. The boundary between the layers, 22 input levels and two layers can stay. Based on two cases of a few days.
- *Broken for users*: 4TU refuses all original files of both examples in the quickstart (Volta and Eifel, 548 files, "Permission denied", 1 January). Peter decides whether to contact 4TU.
- *#111 is cut in PRs by theme when it is complete* (Peter agrees, details later): (1) tools, clean-up and tests, commits 1 to 6; (2) errors, 7 to 16; (3) tracking, 17 to 25; (4) preprocessing and settings, 26 to 29; (5) figures and report, 30 and 31; (6) docs, 32. The open PRs for #111 join the theme where they belong. Until then, keep each commit to one theme.

**Next, in this order** (Peter, 31 December):
1. **Refine the workflows** in `specs/` (#112), together with Peter, one by one. Workflow 2 (several reanalyses) has his comments. Workflow 1 is now "reproduce INSPIRE", the baseline that has to keep working: three days of each event, one day of input at a time because the disk is small (188 GB free on 31 December). His comments are processed; it starts when ERA5 of workflow 2 works. After that the climate models, tracked forward. The full list is in `specs/README.md`.
2. **Trailblaze: make all of them work**, on branches that we don't merge. The code may be rough. What counts is where each script needed something that the API doesn't have, or had to work around it. Workflow 2 runs for all five datasets ([#114](https://github.com/Peter9192/WAM2layers/pull/114), a draft that lists where the API gave way). Workflow 1 runs too ([#115](https://github.com/Peter9192/WAM2layers/pull/115), a draft on top of #114): Pakistan and Australia are as published, and in Scotland 8% of the sources end up elsewhere, mostly because the vertical flux now comes from the flux before we limit it (#94). It uses ARCO, which also has the model levels of INSPIRE. Next: the review of workflow 3 by Peter, and the loaders of section 4.
3. **Check the API against all of them.** Does the current design hold up, and do the three contracts in `specs/README.md`? Decide what changes, once for all workflows together.
4. **Finish or redo #111** with that API. This is why the first three come first: upstream should only have to learn the new API once.

Done: figures (#106), report (#107), and cyclopts with a script per dataset (#108). These now belong to a workflow: downloads (2 and 4), and the dynamic timestep and the flux limit (3).

The new command names (`figure input`, `figure output`, `report`) are not in #108, so that less changes for upstream (Peter, 31 December). The commit is on the branch `feature/command-names`. When to use it is not decided.

**How to present this upstream:** Peter chose the gradual proposal, #111: themes, and commits that can be undone one by one. #109 and #110 are only for reference. #111 has the code of `develop_next` at a145bb3, so without #108. It waits for the check of the API. Nothing goes upstream without Peter's approval.

**Finish before upstream** (proposal of 31 December, for Peter to confirm)
- *Errors*: `download-from-config` skips the last day if the start time is later in the day than the end time. A tag with two regions gives a wrong answer without a warning: the first region is used for the lower layer, and the second for the upper one. A shapefile with more shapes only uses the first, without a warning.
- *Safety*: a higher minimum version of xarray (tracking crashes in our tests with 2026.9.0, 2026.12.0 works). A test that ARCO-ERA5 gives the same as ERA5 on pressure levels, because now no test notices mistakes there. `check_input` when tracking starts.
- *Lost*: with #108, the settings of the preprocessing, such as the levels, are not stored in any file.
- *Clean-up*: `utils/tagging_region.py` (563 lines), packages that we don't use, and mypy.
- *Results*: water without a cause the same in both directions, and the flux limit.

**Later, still wanted** (Peter, 31 December: less important): CMIP7, the overview of papers and example cases in the docs, and time and memory use in the log.

**Upstream:** nothing merged since #542. #543 to #547 are open, have no conflicts with `main`, and have no reviews yet. The license notation must change before 18 February 2027; the fix is on `fix/licence`, but not in any of these PRs. Proposal, not decided: offer it separately and soon, and write the overview issue (section 7) after the figures.

## Good to know

**Water balance of ERA5** (#99). The preprocessed files have the `residual`, and the log has a line per day. On Eiffel (14 days) 0.15 mm per hour appears and as much vanishes, together four times the rain. Liquid water and ice hardly explain it. Where and when it cancels:
- In patches of both signs, about 1° in size, that travel along with the weather. In blocks of 5°, 27% is left, and over a day 11% of that size.
- At 10 and 22 UTC it is almost four times as large as in other hours, and appearing and vanishing don't cancel: the interval in which ERA5 starts a new assimilation window. These two hours have a quarter of the total.
- After 14 days 18% is left in a grid cell, mostly over land, and ten times as much in the Alps as over the open ocean. It alternates between nearby cells. Not known why: the resolution of ERA5's own grid and mountains, or our way to calculate the divergence. Worth a test, because the second we can improve.
- The figure is in the user guide (`docs/_static/water_balance_eiffel.png`). Reuse it for a page about preprocessing ERA5 or a walkthrough of the Eiffel example, and in the upstream PR about transport (Peter, 29 December). The scripts are only on Peter's computer (`closure.py` and `closure_fig.py`, see the memory notes); add them to the repository with that page.
- What to do with it is under "Same water, both directions" in section 3. Not decided: a warning above some limit.

**Datasets**
- Downloading as part of the scripts. ERA5 works on the local branch `feature/download-era5`; the version on GitHub is older. It is based on an earlier version of #100, so it has to be redone for the scripts of #101. Real downloads of all variables on model and pressure levels equal our test data, except for rounding. It replaces `scripts/download_era5_*.py`. The Climate Data Store (CDS) asks for one request at a time, and can suspend accounts that send many. ARCO-ERA5 works without a key: about 13 seconds for each hour of data. For CMIP, look at how ESMValTool does it, with `intake-esgf` and `esgpull` (https://docs.esmvaltool.org/en/latest/input.html).
- With the downloads: test the CMIP6 script with a few other models (Peter). MPI-ESM1-2-LR has a Gaussian grid, with steps in latitude that differ by 0.8%. The wind direction (#66) is confirmed with real files of MPI-ESM1.2-LR, so users of CMIP data can be warned.
- Files go per day, and ARCO-ERA5 per hour. No `open_mfdataset` and no dask in the preprocessing: new files of the Climate Data Store have a whole day in one compressed block, and dask reads as many as there are cores.
- Old input files give a warning that they may stop working in a future version. The example data on 4TU are old files too, so replace those before we remove `use_older_input`.
- Open question to Peter: longitudes from -180 to 180 or also 0 to 360. Advice: keep the first, because with 0 to 360 a box across the antimeridian silently gives too many columns.

**To compare results**: Eiffel at 480 s, which becomes 450 s, gives 42.79% found backward and 22.26% forward (tagging 1 and 2 July).

**Later, small**
- Whether `mixing_factor` (now `mixing`, and `kvf` in the config) needs a default value (Peter). First see what the stress test says.
- A type for `wam_input`, perhaps with `pandera`, that the checks of the input also use (Peter). One timestep already has a type, `Interval`.
- Get `input_frequency` from the data, and remove this and similar settings from the config (Peter). After the figures, nothing needs it any more.
- Latitudes in the files have 32 bits, so the area of the grid cells is off by up to 0.004%. With 64 bits it's exact, but the reference data of the tests changes.
- Use `check_input` when tracking starts, and store the text of the script in each file for provenance.
- "Preprocessing" covers several things: standardize, integrate to layers, diagnose transport. Prefer those names. The command `preprocess` stays in v3.
- The simpler method for pressure levels, and the table that describes the format. See "Three stages" in section 3.

**Ideas, not planned**
- Preprocessing on the fly: taken out of #100 after Peter's review (29 December), because `run_experiment` became hard to follow, especially passing a function `read` to several others. It works on the branch `feature/on-the-fly`: identical results, and 6 instead of 3 seconds for two days of Eiffel. First find a simpler form, that researchers with little programming experience can follow.
- Other datasets in the Climate Data Store (looked up on 29 December, idea of Peter):
  - *CERRA* (Europe, 5.5 km, 3-hourly) has everything: wind and specific humidity on 106 model levels, surface pressure, total column water vapour, and rain and evaporation from the forecasts. But its grid is a Lambert projection, and WAM needs regular latitude and longitude. To find out: whether the wind follows the grid or true north, and how to put it on another grid without breaking the water balance. *CARRA* (the Arctic) is similar.
  - *UERRA*: 6-hourly wind and relative humidity, but no evaporation on the list. *CMIP6* in the CDS: only daily and monthly, so ESGF stays necessary. *CORDEX*: wind only at 200 and 850 hPa, and humidity only at the surface, so not usable.
  - *Mass-consistent moisture budget* (`derived-reanalysis-energy-moisture-budget`): monthly transport and divergence of water vapour from ERA5, with the wind corrected so that the mass of dry air is conserved. The authors say that it has much less noise than ERA5's own divergence. Useful to compare our residual with, especially above mountains, and an example for "Close the balance by adjusting the transport" in section 3.
- **A package for grids** (question of Peter, 31 December): one description of the grid, so that WAM2layers runs on many grids and with different solvers. An agent explored it: see [the issue](https://github.com/Peter9192/WAM2layers/issues/113) and the branch `explore/grid`.
- [inspire](https://github.com/Peter9192/inspire) (private) is a side project: a proof of concept that runs five of the models of the INSPIRE study on the same input, with output in one format.

## 0. Start clean
- Sync `main` in the fork with upstream (one commit behind: #542), then branch `develop_next` from it. Fork PRs go to `develop_next`, one purpose each. Exploration branches stay as they are, for reference only.
- First bring over what is already finished: the open upstream fixes (#543 to #547), then tests, docs, uv, ruff and CI from `develop`. `develop` is then retired.
- New `CLAUDE.md`: the target structure below, conventions, how to test, and how work goes upstream. New `PLAN.md`: this text.
- Rule for every PR: results stay identical, or change on purpose with a measured effect. Never both.
- **Simplify first, then change behaviour.** In simple code it's easier to see what a change does. This holds from step 3 on, and for the batches upstream. The exception is a clear bug with a small repair, because users have wrong results until it's merged.

## 1. Report of the trailblazing rounds
- One coherent story in `docs/`, for you and the team: what we asked, what we learned, what we adopt, what we drop, and what we don't know. It replaces reading about 60 loose files.
- Reviewers: the former agents can't be reached from this session. Six new agents get the original brief and texts of the architect, sceptic, maintainer, scientist, librarian and right-answer. They check facts and fairness; I check their comments.
- Committed on `develop_next`, so it is public.

## 2. Bugs to report and fix
Done in the fork (#51 to #53, #58, #66 to #80, #83). The table in the report has the effect of each. Upstream they still have to be offered, see section 7.

Waiting upstream: restart (#544), last period in the figure (#545), periodic vertical flux (#546), no wind (#547). The others:
- **CMIP**: south-to-north files move water the wrong way; dew is subtracted from rain; `levels` is ignored. The direction is only confirmed with artificial files, so check a real one before warning users.
- **Grid**: wrong cell area if longitude and latitude spacing differ (50% too large for HadGEM3).
- **Time**: one tagging step too many; rain and evaporation half an interval late (small for hourly data, 5% in the total for 6-hourly).
- **Pressure levels**: surface pressure loses its decimals. **Regions**: two regions give a mask of 0.5.
- **Small**: wrong `time_bnds` for incomplete output periods, percentages in the log after a restart, sign of `gains` in the log, `visualize input` crashes, `~` in paths, error pages saved as data.
- **`levels: All`** stops with an error for ERA5.
- **Packaging**: the licence notation must change before 18 February 2027.

## 3. A small core, in steps

**First simplify, with the same results:**
- **Tests**: idealized cases with known answers (`idealized`, was `made_up`), forward against backward, and the "exam" of deliberate mistakes in the test suite, not in the package.
- **Plain numpy step** for both directions, without side effects (#85). Same results, twice as fast.
- **Simpler loading** (Peter, 24 December: before the split, because it is one of the most complex parts, and faster runs save waiting for tests). In two PRs, because the second one changes results:
  1. *Same results*: `load_data` opens a file again for each time in the input, and interpolates three xarray datasets for every timestep. Keep the input at the start and end of the interval as numpy arrays instead, and only read when the next interval starts. It still has to work for OPeNDAP, `tracking_domain`, other calendars and moving regions.
  2. *Replaced on 27 December by equal steps, see "Three stages" below.* Shorter last step, results change slightly (Peter, 25 December): if the timestep doesn't fit in the interval of the input, the last step in each interval is shorter, such as 7 x 480 + 240 s. Then a step is always in one interval, and rain and evaporation simply belong to it (#78). It also fits the dynamic timestep that we want later.
     - Make it explicit in the changelog and the description of `timestep`. We always assumed that timesteps fit, but never checked it.
     - Measured on Eiffel at 480 s: 0.2% of the sources end up elsewhere backward, and 0.4% of the rain forward.

**Then change how it works, one choice at a time:**
- **Three stages** (Peter, 27 December; this replaces splitting the step inside the time loop). Only the first knows the dataset:

  | Stage | Where | What it does |
  |---|---|---|
  | 1. Make layers | outside the core, a script per dataset | names, units, signs, order of latitude, time labels, and from many levels to the layers of WAM |
  | 2. Diagnose | core | how much water moves: average transport per interval, and the vertical flux |
  | 3. Track | core | follow the tag |

  - *One rule for time*: water is given at a time; everything that moves water is the average over the interval that ends at that time, as rain and evaporation are now. Same time labels, with bounds and `cell_methods`. The first interval of a daily file needs the last water and wind of the day before.
  - *Why averages*: simpler, not more accurate. Measured on Eiffel at 450 s: 0.8% of the sources end up elsewhere backward, 0.3% of the rain forward. With 6-hourly input it is 2.0%, against 3.7 to 5.6% for having 6-hourly instead of hourly input at all.
  - *One input format for the core*: water and horizontal transport per layer, rain and evaporation. The core knows nothing about levels: going from levels to layers needs things that belong to the dataset, such as the A and B of the IFS model levels (Peter, 27 December).
  - *Shared tools*: what scripts have in common, such as the method for pressure levels (ERA5, ARCO and CMIP), stays available as ordinary functions that a script can call. Section 3 of the GMD paper describes the methods. Where the boundary between the layers is, is up to the script, and is stored in the metadata. For pressure levels there is a simpler method in `trailblaze`: `pressure_level_edges` in `atmosphere/utils.py`, where each level stands for the air around it. Revisit it when we move this out of the core, and measure the effect (Peter, 28 December).
  - *More than two layers*: nothing in these stages should assume two. A dataset that has vertical transport can skip solving it in stage 2. Then it has to be: through the interfaces between the layers, relative to those (moving) interfaces, positive downward, average over the interval. The balance is still checked, and what doesn't close is reported. Thin layers need a solution for fast vertical transport first (trailblaze, round 3).
  - *Order*, one PR each:
    1. Done (#92): equal timesteps within each interval of the input, such as 8 x 450 s if you ask for 480 s.
    2. Done (#94): average transport and vertical flux per interval, still calculated during tracking.
    3. Done (#95): move that to the preprocessing, and store it. Old files are converted while reading, with the same function, so they and OPeNDAP keep working. This fits in v3.
    4. Done (#101): going from levels to layers is out of the core, with the datasets.
    5. Last: resolving the flux limit, see below. Until then the limit stays in the tracking, because it depends on the timestep.
  - The time loop stays as people know it: no sparse matrix. The code reads as physics: `advect`, `redistribute`, `mix`, `rain_out`, `evaporate`. No "moves", "ledger" or "books".
  - After that, the "exam" of deliberate mistakes can go into the test suite, because each mistake refers to a line of code.
- **Close the balance by adjusting the transport** (idea after a question of Peter, 29 December; not decided): find the smallest change of the horizontal transport that explains the water that appears and vanishes. Tested on column totals of Eiffel (`close_balance.py`): a change of 2.6% closes the balance completely. At 10 and 22 UTC it would take 27%, so there it is better to accept that ERA5 adds and removes water. Smoothing the fluxes doesn't help: over 3 cells 92% is left, and over 5 cells it gets worse (111%), because rain and the amount of water keep their details. Next: divide the change over both layers, and measure the effect on tracking, and on the difference between forward and backward. It would be an optional step between the layers and `calculate_fz`.
- **Same water, both directions**: water that ERA5 adds without a reason gets no tag in either direction, and is reported as `appeared` and `vanished`. This changes results (Eiffel: 42 to 37% found).
  - With a docs page that shows the problem and the repair on an idealized case, and names the versions that have it.
  - With a test where water appears and A and B are far apart: it should fail before the change and pass after it. The current test has A and B close together, where the difference is only 0.2%.

**Resolving the flux limit.** Postponed to the end (Peter, 30 December), so that we look at the setting and the dynamic timestep together. The setting stays in the plan. The limit is not a bug, but a choice to revisit, so word it constructively:
- *What the code does*: the wind moves at most half of a cell's water per step, x and y together. It is a deliberate safety margin: it keeps storage from going negative, also when the vertical flux empties the cell further (Ruud in #412).
- *What is new*: sensitivity tests suggest there is room to loosen it. For Eiffel at 480 s, 2.3% of the sources end up elsewhere with 1/2 and 0.2% with 0.8, without creating water. At 900 s the margin does matter: with 1, a lot of water is created.
- *The setting*: a PR that makes the limit a setting and changes the default to 0.8. Setting 1/2 gives the old results exactly. The log says which value is used, that the default changed, and how to go back; it still warns if many cells are limited.
- Best in the same release as #542, because together they keep forward and backward closest. Refer to upstream issue #412 for the reasons behind 1/2; we won't ask others separately.
- *The dynamic timestep*, tried on `explore/flat-tracking`: choose the number of equal steps for each interval, so that nowhere more than half of the water moves sideways. That is one expression, and then the limit is never needed. For three days of Eiffel it takes 14 to 34 steps per hour (21 on average) instead of 8, and the time loop without reading takes 2.6 instead of 1.0 s. Compared with 64 steps per hour, 0.25% is misplaced backward and 0.35% forward, instead of 1.4% and 2.1%. Not tried: global data, where the narrow cells near the poles may need far more steps. It changes results, so it comes after the PR that keeps them identical.
- *INSPIRE shows why it matters*: with 0.25 degrees, 80°S-80°N and 360 s, we limit about 30% of the cells at least once a day.
- *Also possible*: limit only what really leaves a cell.

## 4. API first
- **Idea of Peter (31 December): a loader for each dataset.** `download` keeps the files as the source made them. `standardize`, next to it, gives our names, units, signs and time labels, adds dew to the rain, and gives the pressures of the levels; `load` opens the files and calls it. Shared: `to_layers` (tops and bottoms for model levels, or points for pressure levels), `average_transport`, `close_balance`, checks and metadata. The average over time comes after the two layers, because the boundary moves with the surface pressure; MERRA-2 skips it. Proposed to build on top of #114, after workflows 1 and 2 have run, with the same results.
- Three plain xarray datasets: `raw_input`, `wam_input`, `wam_output`. Names: `eastward`, `northward`, `origin` and `fate`. "Levels" are the source's, "layers" are ours; one function `to_layers`.
- Target script (`wam_input` includes rain and evaporation):
```python
wam_input = wam.to_layers(raw_input, layers=2)
tags = wam.create_tags(wam.region("eiffel.shp", wam_input), start=..., end=...)
# rain= goes back, evaporation= goes forward
output = wam.track(wam_input, rain=tags, mixing=3)
wam.create_report(output, "eiffel.html")
```
- `track` is a short loop over the two functions of step 3, so anybody can write their own.
- **Scripts instead of an engine**: `scripts/` with complete workflows for ERA5 and CMIP, PEP 723 headers and uv locks. Datasets move out of the package; WAM doesn't need to know their settings: `levels` was ignored for CMIP because a new dataset has to support every option of a shared config, and nothing warns if it doesn't. In a script, you only write what you use.
- **Checks take over what the config did**: whoever writes a script for a new dataset can't know everything that WAM assumes. So one function checks `wam_input`, and explains what is wrong and why it matters. Checks warn, or give an error that you can overrule. They come here, not earlier. Three kinds:
  1. *Conventions*: latitude decreases, rain and evaporation are positive, time labels are regular, the region has the same grid.
  2. *Plausible values*: compare with normal amounts of water, wind, rain and evaporation. This finds wrong units.
  3. *Physics*: does the change in storage plus what flows out resemble evaporation minus rain? This can also find mistakes that nobody thought of. For CMIP data with the wrong north-south direction the correlation was -0.06, and 0.57 after the repair.
  - Tried `pandera` for the first two kinds (27 December): it supports xarray since this year, and found all mistakes in our test file, but its messages don't explain why something matters. `xarray-schema` had its last release in 2022. First write down the format as one table, with names, units, dimensions, time and required metadata. Then decide if we need a package to check it.
  - Test them with the bugs of section 2: put each mistake back in the input, and see which check finds it.
- **Provenance without effort**: every output holds the version, settings and input description. No registering, no `lib.run`. The HTML report shows it next to an animated map.
- **Exercise for tracking and analysis** (Peter, 29 December): first one flat script, then functions, as we did for the preprocessing. It is on the branch `explore/flat-tracking`, in `scripts/tracking`. Peter chose to go on with the functions (30 December): #104. What it shows:
  - With all water in kg per grid cell, the size of the cells and the length of the timestep only matter when reading and writing. No function in the numerics needs more than four arguments.
  - A loop over the intervals of the input, and in it a loop over equal steps, replaces rounding of times, `input_frequency` and the cache for input.
  - Backward is the same interval with the water reversed. The rest of the loop is the same for both directions, except that rain and evaporation change roles.
  - Same results: at most 0.0001% of the largest value different, for three days of Eiffel in both directions, and for random timesteps, also around the world. The README there lists what is missing, such as restart, moving regions and other calendars.
  - Open question: should the preprocessed files be in kg per grid cell too? Advice: keep mm and kg m-1 s-1, that people can check and compare, and convert in one place when reading. Storing the area and the lengths of the sides in the files could be useful for grids without regular latitudes.
  - Idea of Peter for upstream: start with such a simple script there too, instead of repeating all our steps. Not decided.
- **Figures and report** (Peter, 30 December):
  - *Input and output apart*, so that you can look at new input before any tracking. The period is always an argument of `plot_input`, because a default that you can't see is easily misunderstood.
  - *Report*, in the style of the council's explainer (#40): `create_report(outputs, "eiffel.html", region)`. Each output is a frame of the animation. Measured on Eiffel (two weeks): 1.5 MB with output every 3 hours, and 3 MB every hour.
  - *Own figures with provenance* (idea of Peter in #106, not decided): the output now has its version, settings and input in the attributes. Matplotlib writes these into a png with `savefig(file, metadata=...)`, so one line in the docs may be enough.
  - *Walkthroughs instead of more plots* (Peter, 30 December, in #106): example cases as notebooks in the docs, that double as integration tests of the whole package. Proposal: Markdown pages with `myst_nb`, that the docs already use. Small cases with the data in `tests/test_data` run in CI. Real cases such as Eiffel need 2 GB from a server, so store those with their results, and run them again before a release. The numbers are still checked in `test_workflow.py`. Parked for later (Peter, 30 December).
- **Cyclopts** instead of Click and argparse, after the clean-up of the API for tracking and analysis (Peter, 29 December):
  - First the clean-up: `track` and the figures get arguments instead of a config. Tracking uses 15 settings, analysis 9. The scripts for the preprocessing already work this way.
  - Then the switch, in one PR: cyclopts makes the options and the help from those arguments and their docstrings. The commands and the config files that people have should keep working.
  - The names of the commands can be better too: Peter preferred `generate report` over `visualize report` (#107), and expects that we overhaul them.
  - Decide then about the paths in the output and the report. They may stay (Peter, 30 December), but relative ones say less about your computer, and still work if you move the whole folder. Now `Config` makes them absolute, so that they don't depend on the current folder.
  - Tried with version 5.10: it can also read the arguments from a YAML file, with options on the command line going first, and it checks types, choices and unknown names. So the arguments of `track` could replace most of `Config`. Not tried: existing config files, that have the settings of all stages in one file, with old names and other calendars.
- **Config and command line go** in `develop_next`, once the scripts do the same work and give the same results. Upstream that is for v4, after discussion. Importing as `wam` fits here too; the name is free on PyPI.

## 5. Wings: docs pages, outside the package
Each explains one idea, imports the core, and says that it isn't supported. In this order:
1. Sensitivity to `kvf`, with alternatives such as mixing that depends on the flow.
2. How wrong is it? Your assumptions, split into bugs (section 2) and advice for users.
3. The precalculated transport as a sparse matrix: theory, limits, size, and a check against the loop.
4. Click a region (pixel tracker), with timings against `main` and the new core.
5. Rain golf and detective, live globe, Rust in the browser, Lagrangian comparison, JAX derivatives. Only if they stay small.
6. Taichi: the step as plain loops over cells, for the processor and the graphics card. A first version is on [`explore/taichi`](https://github.com/Peter9192/WAM2layers/blob/explore/taichi/wings/taichi/README.md), next to the others, not instead of them. Its README has a table with numba, JAX, Rust, shaders and Taichi side by side.
   - Same results as the package for Eiffel, in both directions (differences below 1e-6 of the maximum).
   - A step is about 6 times faster on the processor. On a small graphics card it is 15 to 50 times faster for Eiffel, and 40 to 80 times for a made-up global grid. But a whole Eiffel run only goes from 25 to about 17 s, because reading files then takes most of the time.
   - Taichi itself seems to have stopped: the last change was in July 2025, and it doesn't support Python 3.14. Quadrants, a fork by one company, is active and runs the same script.

## 6. Research, next to the code
- **Unexplained water**: map it for Eiffel, per hour. Then ask where it comes from, with data that really are continuous:
  1. *Made-up*: a closed idealized case. Unexplained water must be zero, or our own code is the cause.
  2. *MicroHH*, run by ourselves (your idea, and my first choice). It solves the flow on a grid with fluxes through cell faces, so water should only move, not appear. It has moist cases with clouds and rain (`bomex`, `rico`, `weisman_klemp`).
     - Coarsen its output to WAM cells and two layers, and add up the fluxes during the run. The balance should then close. Next, use only hourly or 6-hourly samples: that shows how much "unexplained" water sampling alone creates.
     - A bonus: MicroHH can carry a tagged tracer of its own. That is a known answer for the mixing between the layers, so also a test of `kvf`.
     - Limits: kilometres instead of continents, so it says nothing about weather systems. Some cases add or remove water by prescription; count that or switch it off. Not tried yet: it needs CMake and some libraries here. A small case first.
  3. *Pace*, NOAA's global FV3 model in Python, only if we need weather systems too. It has Docker images, and its smallest example runs on 6 processes. Not tried either.
  4. *ERA5* next to that: what is left beyond the sampling effect points to the reanalysis, for example the jumps at 10 and 22 UTC.
- **Existing ICON output**: I looked again, and found nothing we can use now.
  - ICON-DREAM is open, but it is a reanalysis too, so it has the same problem. The copy I checked only has rain and evaporation, no wind or humidity.
  - The free-running 2.5 km ICON simulation has 6-hourly fields on 30 levels according to its catalog, but the addresses there no longer work. DKRZ's support could tell where it is. For this question 6-hourly samples aren't enough anyway; it would be a good later test for HEALPix input.
- **Theory page** for section 2.3 of the paper:
  - **Equations 12 to 14**: I think (14) should be ∂c/∂t + û·∇c = 0. Subtracting c times (12) from (13) gives that, and it only equals the printed form if û has no divergence, which an integrated velocity does have.
    - In WAM terms: kg through a face divided by kg in the cell is û Δt/Δx, the part of the water that moves. Working in kg puts the grid's shape in the face lengths and areas, so no projection is needed.
    - With many thin layers û becomes the real wind. The vertical flux stays a closure term, relative to moving layer boundaries. I'd write this out and test it numerically.
- **Two more brainstorms**, on paper only: decades of global data on an HPC with GPUs, and which general packages WAM would benefit from (input, grids and stencils, simulation loop, configuration).

## 7. Upstream
- **Not as more than ten loose PRs** (Peter, 24 December): that overwhelms the team, even though these changes shouldn't meet much resistance. First one issue upstream with an overview, sorted by theme. Not yet: make it when more of sections 2 and 3 is ready, so that it can include that. Then one of these:
  1. one large PR;
  2. a few small PRs that link back to the overview;
  3. only the issue, pointing to the PRs in the fork, and proposing to add the same changes upstream.
  - **Main themes** (Peter, 27 December). For each: what it does for users, whether results change, and the PRs in the fork.
    1. *Results you can trust*: the bug fixes, and tests with known answers.
    2. *One readable core*: one time loop for forward and backward, with a plain numpy step.
    3. *Simpler reading and writing*.
    4. *Transport apart from tracking* (Peter: a key improvement): first diagnose how much water moves, then follow the tag. One extra field per hour keeps the intermediate files small.
    5. *Datasets outside the core*: a script per dataset delivers the layers, and the core has one input format.
    - Next to these: Python versions, uv, CI, ruff and docs. Useful, but not the story.
  - **One PR per theme, with one commit per independent change** (idea of Peter, 27 December, to discuss upstream). Upstream only allows squash merging now, so an admin has to allow "rebase and merge". Each commit has its own test and changelog line, and passes all tests by itself. If they prefer to keep squashing, the same commits can become separate PRs.
  - **First clean up, then change** (Peter, 28 December): the first commits of each theme make the code simpler with identical results, and the commits after that change something. This makes the changes easy to review. Not a theme of its own, because a clean-up is easiest to judge next to the change that it is for. "One readable core" is mostly clean-up, so it comes early. If upstream keeps squashing, the clean-up of a theme becomes its own PR.
  - For the overview, per theme: what it does for users, if results change, and the PR in the fork. Themes so far: bug fixes (#51 to #53, #58), tests (#54, #55, #59, #63), Python versions, CI and uv (#50, #60), ruff (#64), docs (#56, #61). Four of the bug fixes and the Python versions are already open upstream (#543 to #547), and numerical diffusion is there as draft #548.
- **Now**: #543 to #547, then the bugs in section 2, packaging and tests. At most two new PRs waiting at a time, and each one needs your approval.
- **Next**: the PRs that simplify the code and keep results identical, starting with the numpy step.
- **After that**: changes in behaviour. The flux limit comes last.
- **Discuss first**, with the fork's docs as material: unexplained water, `kvf`, API and config, datasets as scripts, names, `wam`.
- **Not planned**: BMI, Rust or JAX in the core, five packages, a library of runs, `doubt.py`.

## Decided
- A file with a tagging region covers the whole tracked area, on the same grid; otherwise tracking stops with an error (Peter, 27 December). To track a part of global data, set `tracking_domain`: a global region file is then cut to that part too.
- In v3 only the command line has to stay the same (Peter, 26 December). Imports in Python may change. Behaviour may change to fix a bug, and then the changelog says so.
- Results may change on `develop_next`, once measured and documented. `develop` retires.
- The report is public, on the new branch, and reviewed by six agents.

**Order:** 0, 1, 2, 3, then 4 and 5 side by side; 6 whenever a question comes up.
