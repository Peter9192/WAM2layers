# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

WAM2layers is an atmospheric moisture tracking model: it determines where precipitation originally evaporated (backward tracking) or where evaporated moisture ends up (forward tracking), using a two-layer representation of the atmosphere.

`PLAN.md` says what we are working on, in which order, and why. Read its status first, and verify it with `gh pr list`.

## Commands

```sh
uv sync --extra dev            # extras: viz (cartopy), arco (zarr, gcsfs), docs, complete

uv run pytest                  # run from the repo root: tests use relative paths
uv run pytest tests/test_workflow.py  # end-to-end regression tests

uv run pre-commit run --all-files  # formatting, also of code blocks in Markdown

uv run --extra docs sphinx-build -b html docs docs/_build/html
```

- After changing dependencies in `pyproject.toml`, run `uv lock`.
- The docs build gives over 50 known warnings, mostly about links to other packages, so `-W` always fails. Compare the warnings with those of `develop_next` instead.
- With several checkouts, check which one is tested: `python -c "import wam2layers; print(wam2layers.__file__)"`. `PYTHONPATH=src` forces this one.

A model run, in a folder with input data:

```sh
wam2layers preprocess era5 config-eiffel.yaml   # or cmip, arco-era5
wam2layers track config-eiffel.yaml
wam2layers visualize output config-eiffel.yaml
```

## The code as it is now

`cli.py` (cyclopts) is the entry point, and has a line for each command. The commands are functions in `scripts/` (`track.py`, `visualize.py`, `report.py`, and a script for each dataset in `datasets/`): their arguments are the options, and their docstrings the help. `launch` reads the YAML config, starts the log and calls the function. Preprocessing, tracking and visualization are separate stages that communicate only through this config and netCDF files on disk.

**Settings**: a new setting is a new argument of one of these functions, with the name that it has in the config file. Its line in the docstring is the help and the documentation. If you remove or rename a setting, mention it in `CHANGELOG.md`, because the warning for unknown settings points there. The figures and the report get their settings from the output files (`load_region_of_output`).

**Preprocessing** (`datasets/` and `preprocessing.py`): a script per dataset shows all steps: `read` gives `on_levels` (our names and units, original levels), `integrate` gives `layers` (water and transport in two layers), then `average_transport` and `close_balance` give `wam_input`. At the end come `apply_conventions`, `check_input`, `log_balance` and `write_day`, which makes one `YYYY-MM-DD_fluxes_storages.nc` per day.
- Everything that depends on the dataset is in its script: names, units, signs, averages. Scripts don't import from each other, and a bit of repetition is fine. What all datasets need is in `preprocessing.py`.
- The table `INPUT_VARIABLES` in `reference/variables.py` is the specification of the preprocessed data: units, range and description. The checks in `checks.py` and the attributes in the files both use it.
- `datasets/` also has `download(start, end, box, folder)` and `preprocess(start, end, box, folder)`, for ERA5, ARCO-ERA5, MERRA-2, JRA-3Q and CERRA. They return `wam_input` for a period and box at once, up to and including `end`. To add a dataset, add a sample in `tests/test_data/samples.py` and a line in `tests/test_datasets.py`.
- `provenance.py`: each step adds a line with all its settings to the attribute `history`, and `CREDIT` in the script of a dataset has what its licence asks.
- Scripts loop over days, or over hours if a day doesn't fit in memory (ARCO-ERA5). Don't use dask or `open_mfdataset`: with files that have a day in one compressed block, memory depends on the number of cores.
- The function at the end of a script is the command, such as `preprocess_era5` for `wam2layers preprocess era5`. For several days at once, it calls itself for each day (`run_in_parallel`).

**Tracking**: `run_experiment` in `scripts/track.py` is the workflow: for each day, `read_input`, `create_tags`, `track` and `write_output`.
- `track` in `tracking.py` takes and returns xarray datasets, and doesn't know about files or dates. What you tag decides the direction: `rain=tags` goes backward, and `evaporation=tags` forward. A tag is a number from 0 to 1 for each grid cell and interval of the input.
- The output has the same names in both directions (`OUTPUT`). Only `write_output` in `io.py` knows the names in the files, such as `e_track`.
- To continue, pass the output to the next call as `previous`. A restart is the same, with `read_output`. `combine` adds up the output of several periods.
- The time loop goes over the intervals of the input, and in each interval over equal timesteps (`track_step`). All water in it is in kg per grid cell. `get_interval` converts from the units of the input, and `make_output` to mm. The functions work on plain numpy arrays, without side effects, with shape `[layer, latitude, longitude]` and the lower layer first.
- An interval is a dictionary with the water at the `start` and `end`, and all that moves in between. A timestep looks the same. Backward tracking uses the same interval, turned around by `reverse`; then rain enters the atmosphere and evaporation leaves it.
- `read_input` in `io.py` returns input that starts and ends exactly at the requested times. Reading from a server (OPeNDAP) is unstable, so it stays apart in `open_from_server`.
- `transport.py` finds out how much water moves in each interval of the input, with the vertical flux as the closure term of the moisture balance. This is calculated once and stored; `add_transport` only calculates it for files of older versions, such as those on 4TU. `limit` limits it for each timestep.
- A grid can also be on a flat map (`is_projected`): dimensions `y` and `x`, with a latitude and longitude for each cell. Use `get_dims` for the names of the dimensions. `u` and `fx` are then along the rows, `v` and `fy` along the columns.
- If the grid is `periodic`, everything that looks at neighbouring cells in the x direction needs to wrap around.
- All tagged water is somewhere: `tagged + gained = found + left_domain + lost + in_atmosphere`. The progress messages follow from the output (`get_budget`).

**Figures** (`analysis/visualization.py`): `plot_input` and `plot_output` take datasets and return a figure. Input and output are apart, so that you can look at the input before tracking. `read_output` in `io.py` returns what `track` gave, and `combine` adds up several files. `create_report` (`report.py`) puts the numbers in `report.html`, that draws them without libraries. CI doesn't test that page in a browser, so look at it after a change.

## Where we are going

This is the target from `PLAN.md`, not the current code. Get there in small steps.

- **Core**: plain numpy functions without side effects, in two stages: diagnose the transport (how much water moves) and track (move the tag with it). The time loop stays, and the code reads as physics: `advect`, `redistribute`, `mix`, `rain_out`, `evaporate`.
- **Datasets**: a script per dataset delivers water and transport per layer. The core knows nothing about levels.
- **API first**: three plain xarray datasets, `raw_input`, `wam_input` and `wam_output`. "Levels" are the source's, "layers" are ours. Every output holds its own provenance.
- **Scripts instead of an engine**: complete workflows per dataset in `scripts/`, outside the package. Config and command line go once these give the same results.
- **Wings**: demos and experiments are docs pages that import the core, never part of the package.

## Conventions

- Latitude is decreasing and longitude runs from -180 to 180. A bounding box is `[west, south, east, north]`; `west > east` means it crosses the antimeridian.
- Precipitation and evaporation are both positive: dew (negative evaporation) is moved into precipitation. They are averages over the interval that ends at their time label. The vertical flux is positive downward.
- Model times are cftime objects, to support other calendars. Use the helpers in `utils/calendar.py`.
- Every output variable needs an entry in `reference/variables.py`, or writing fails.
- `preprocessed_data_folder` can be a URL (OPeNDAP), so don't assume it is a `Path` in tracking code.
- Checks on input or config give a warning, or an error that users can suppress.
- Write the reason for a numerical choice next to it: in the docstring, the test, or the docs for developers.
- Add user-visible changes to `CHANGELOG.md` under "Unreleased".
- Only workflow functions, such as `run_experiment` and `visualize_output`, take all settings. The functions below them take what they need.
- How code should read is under "Readable code".

## Readable code

Scientists with little programming experience must be able to read and verify the main loop and the solver.

- Code reads from top to bottom, like a script. Few abstractions: a one-liner beats a helper, and a dataset or dictionary beats a class. Don't pass functions to other functions.
- A function is one step that you can name: a physical process, or a part of the workflow. If you can't find a clear name, it's probably not the right function.
- A long workflow function, such as `run_experiment`, can stay in one piece. Divide it into blocks, with a comment above each.
- Functions take and return data, and only know what they need. `track` doesn't know about files, dates or the config. Ten arguments that repeat the config are still the config.
- Names explain themselves, and say what something is in the physics. Keep words that users know, such as `periodic`. Be exact: we limit the moisture flux, not the wind.
- Document each argument, with a type hint and what it means. If something is passed around a lot, describe what is in it once, as in `Interval`.
- Keep what is unstable or only for old files in its own function, such as `open_from_server` and `add_transport`.

## How to build a change

Peter reviews commit by commit, so their order is part of the work. The PR should read as a story, in which each step is small and easy to check.

**Every change**
- First clean up, then change, in separate commits. A large clean-up gets its own PR.
- A commit keeps results identical, or changes them on purpose with a measured effect. Never both.
- Small improvements to the code you work on are welcome, and so is keeping the next steps of `PLAN.md` in mind. For each, ask: is it backward compatible, and does it make merging upstream harder? If in doubt, put it in `PLAN.md` instead.
- Don't change the same lines twice: think of the end result first.
- In the fork, changes after a review are new commits, one per topic, so that Peter only has to read what's new. For upstream it's the other way around, see "Towards upstream".

**A large refactoring**: don't change the old code step by step, because its structure then stays. Build it again, as we did for the tracking in [#104](https://github.com/Peter9192/WAM2layers/pull/104):
1. Agree on the target. Read `PLAN.md` and earlier explorations, and show in a few lines how you would call the new code. If there are options, compare them and give advice.
2. The first commit replaces the old code by the simplest version that gives the same results: one flat script, without imports from our package. Much may break.
3. Take functions out of the script, one or a few that belong together per commit, until the API is as agreed.
4. Bring back what broke, one feature per commit. Ask for each: do we still need it, is this the right form, and where does it belong? Don't copy old helpers without asking this.
5. End with all tests and features working, or say what we dropped and why.

If a first attempt is hard to review, start again in a new PR, and leave the old one open to compare.

**The PR**
- Title and description are short, in plain language, and start with the effect for users, or an example of the new API.
- For many commits, add a table: a link to each, what to look at, and which tests still fail.
- Say what changes in the results, and how you checked that the rest is the same.
- Merge with "rebase and merge", because squashing would mix the commits again.

## Tests

- `run` in `tests/command_line.py` runs a command in the same process, such as `run("track", "config.yaml")`. `write_config` writes a config file with other settings.
- `tests/test_workflow.py` runs the command line and compares the output with `tests/test_data/verify_output/`. If it fails, the message gives the command to update the reference data; only do that when the change is intended.
- `tests/test_tracking_options.py` compares two runs that should be equal, e.g. one go versus a restart halfway. Prefer this over new reference data, and make sure it can't pass if the second run does nothing. It only covers backward tracking, so check forward separately.
- `tests/test_physics.py` has cases where we know what should happen. Keep the theory in its own function, and compare simulated with expected values directly.
- Tests never contact a data server such as 4TU, because CI should not fail if it is down. Use a local server or a fixed answer, as in `tests/test_download.py`.
- Check that a new test fails for the right reason: without the fix, or after breaking the code on purpose.
- If a test finds a bug that gets its own PR, mark it with `xfail(reason=..., raises=<expected error>, strict=True)`. The PR with the fix removes the mark.

## How we work

Work is prepared in the fork (`Peter9192/WAM2layers`) and goes to `WAM2layers/WAM2layers` in small PRs.

- `main` mirrors upstream; never commit to it. `develop_next` collects our work. `develop`, `trailblaze`, `explore/*` and `council/*` are finished and only for reference.
- Branches start from `develop_next` and PRs go there, one purpose each. Peter reviews and merges all of them. If a PR needs another one, wait until that one is merged. Only the status in `PLAN.md` is committed directly.
- How to divide the work over commits and PRs is under "How to build a change".
- Also test open PRs merged together: they can break each other without a merge conflict.
- Peter comments on commits and PRs on GitHub. Check for new comments at the start and between steps.
- The core maintainers have little time: keep PRs quick to review and add no recurring chores.
- At the end of a session, push what's done, update `PLAN.md` and the memory notes, and say where to start next time.

Towards upstream:

- Opening, changing or merging anything upstream needs Peter's explicit approval. This includes pushing to a fork branch that has an open upstream PR.
- Never open an upstream PR from `develop_next`. Copy the commits onto `main` with `git switch -c <branch>-upstream <branch>` and `git rebase --onto main <commit where the branch started>`, and test again.
- Upstream PRs are clean, with a few clear commits. Put fixes and changes after a review in the commit where they belong (`git commit --fixup` and `git rebase --autosquash`), instead of adding commits on top.
- Upstream squashes each PR into one commit, so its one purpose must fit in the title. Have at most two new PRs waiting there.
- After upstream merges something: sync `main` and merge it into `develop_next`.
