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

`cli.py` (Click) is the entry point. Preprocessing, tracking and visualization are separate stages that communicate only through a shared YAML config and netCDF files on disk.

**Config** (`config.py`): one Pydantic model covers all stages. Loading a config creates `preprocessed_data_folder` and `output_folder`. The docstring below each field is the user documentation. A new date option must be added in both `to_string()` and `convert_dates()`.

**Preprocessing** (`scripts/` and `preprocessing/` in the package): a script per dataset shows all steps, with what is special about that dataset.
- `read` returns the original data at one time with our names and units, `make_layers` the water and transport in two layers, and `prepare` everything for the interval that ends then. The script writes one `YYYY-MM-DD_fluxes_storages.nc` per day. What `prepare` returns is the same as what the file holds for that time. Keep it that way, so that the tracking can call it directly later (on the fly).
- Scripts use building blocks with `import wam2layers.preprocessing as prep`: `layers.py` has everything about the layers and their water balance, `files.py` the times, checks and writing, and `era5.py` what is specific to ERA5 but used by more scripts. Scripts don't import from each other.
- Averages, units and signs depend on the dataset, so they belong in the script. Write out short formulas instead of making a function. A bit of repetition between scripts is fine: each should be readable on its own.
- `wam2layers preprocess` only translates the config into arguments for a script (`prep_experiment` in `cli.py`).

**Tracking** (`tracking/`): `run.py` has the time loop for both directions (`run_experiment`), with an `if backward` where the physics differ. The numerics of a single step are in `core.py`: functions without side effects on plain numpy arrays, with shape `[layer, latitude, longitude]` and the lower layer first.
- Fluxes are averages over an interval of the input. Each step uses states `s0` and `s1` at times `t0 < t1`, also when backtracking.
- `io.load_data` interpolates the states in time. It returns numpy arrays that stay in memory, so never modify them in place.
- `transport.py` finds out how much water moves in each interval of the input, with the vertical flux as the closure term of the moisture balance. This is calculated once and stored; `io.load_transport` only calculates it for files of older versions, such as those on 4TU. Then `stabilize_fluxes` and `limit_fz` limit it for each timestep, and `track_step` moves the tag. Backward uses the same `track_step`, with the states swapped and the fluxes reversed.
- With `periodic_boundary`, everything that looks at neighbouring cells in the x direction needs to wrap around.
- Accumulated output is reset after each write; the `s_track_*_restart` fields carry the state on. `losses` and `gains` keep account of water removed or added by boundaries and clipping.

## Where we are going

This is the target from `PLAN.md`, not the current code. Get there in small steps.

- **Core**: plain numpy functions without side effects, in two stages: diagnose the transport (how much water moves) and track (move the tag with it). The time loop stays, and the code reads as physics: `advect`, `exchange`, `mix`, `rain_out`, `evaporate`.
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
- Only workflow functions, such as `prep_experiment`, `preprocess` and `run_experiment`, take the config. The functions below them take what they need. Not all do yet: change them when you work on them.
- Prefer small diffs and few abstractions; a one-liner beats a helper. Scientists must be able to read and verify the main loop and the solver.

## Tests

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
- First clean up, then change, in separate commits. If the code that a PR changes is hard to read, the first commits make it simpler with identical results, so that the diff of the real change is easy to follow. A large clean-up gets its own PR.
- A commit keeps results identical, or changes them on purpose with a measured effect. Never both. The PR says which commit does what. Merge such a PR with "rebase and merge", because squashing would mix them again.
- PR titles and descriptions are short, in plain language, and describe the effect for users.
- Also test open PRs merged together: they can break each other without a merge conflict.
- Peter comments on commits and PRs on GitHub. Check for new comments at the start and between steps.
- The core maintainers have little time: keep PRs quick to review and add no recurring chores.
- At the end of a session, push what's done, update `PLAN.md` and the memory notes, and say where to start next time.

Towards upstream:

- Opening, changing or merging anything upstream needs Peter's explicit approval. This includes pushing to a fork branch that has an open upstream PR.
- Never open an upstream PR from `develop_next`. Copy the commits onto `main` with `git switch -c <branch>-upstream <branch>` and `git rebase --onto main <commit where the branch started>`, and test again.
- Upstream squashes each PR into one commit, so its one purpose must fit in the title. Have at most two new PRs waiting there.
- After upstream merges something: sync `main` and merge it into `develop_next`.
