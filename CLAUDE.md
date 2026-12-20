# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

WAM2layers is an atmospheric moisture tracking model: it determines where precipitation originally evaporated (backward tracking) or where evaporated moisture ends up (forward tracking), using a two-layer representation of the atmosphere.

## Commands

```sh
uv sync --extra dev            # extras: viz (cartopy), arco (zarr, gcsfs), docs, complete

uv run pytest                  # run from the repo root: tests use relative paths
uv run pytest tests/test_workflow.py  # end-to-end regression tests
uv run pytest tests/test_workflow.py::TestBacktrack::test_backtrack_result

uv run pre-commit run --all-files  # ruff and some small checks

uv run --extra docs sphinx-build -nW --keep-going -b html docs docs/_build/html
```

CI runs pytest (oldest and newest supported Python) and pre-commit with the versions in `uv.lock`; after changing dependencies, run `uv lock`. A monthly workflow tests the newest dependencies and the links in the docs.

Without uv, if several checkouts exist, check that `python -c "import wam2layers; print(wam2layers.__file__)"` points at this one. Otherwise pytest silently tests the other copy; prefix commands with `PYTHONPATH=src` to force this source.

Typical model run:

```sh
wam2layers download example-input-eiffel        # fails while the 4TU server is down, see PLAN.md
cd example-input-eiffel
wam2layers preprocess era5 config-eiffel.yaml   # or cmip, arco-era5
wam2layers track config-eiffel.yaml
wam2layers visualize output config-eiffel.yaml
```

## Architecture

`cli.py` (Click) is the entry point. Preprocessing, tracking and visualization are separate stages that communicate only through a shared YAML config and netCDF files on disk.

**Config** (`config.py`): one Pydantic model covers all stages. Loading a config has side effects: it creates `preprocessed_data_folder` and `output_folder`. The docstring below each field is the user documentation, pulled into Sphinx by autodoc. `to_string()` handles the date fields separately, so a new date option must be added there and in `convert_dates`.

**Preprocessing** (`preprocessing/`): each source module (`era5.py`, `cmip.py`, `arco.py`) provides `get_input_data(datetime, config)`, returning a dataset with standardized names (plus global attributes, except for CMIP). `input_validation.py` defines that contract; it differs between `model_levels` (needs `dp`) and `pressure_levels` (needs surface `qs`, `us`, `vs`). `shared.py` dispatches to the source and integrates vertically into two layers, writing one `YYYY-MM-DD_fluxes_storages.nc` per day. A new source needs a module, a branch in `shared.get_input_data`, and a CLI command.

**Tracking** (`tracking/`): `backtrack.py` and `forwardtrack.py` are deliberately parallel implementations of `initialize`, the time loop (`run_experiment`) and a single step, sharing numerics from `core.py`. A change to one usually needs its mirror in the other.
- Each step uses states `S0` and `S1` at times `t0 < t1` and fluxes `F` at the midpoint `th`. This ordering also holds when backtracking; time then steps down and the fluxes change sign.
- `io.load_data` interpolates linearly from `input_frequency` to `timestep`. Slices are cached, and `load_slice` returns a deep copy because the time loop modifies fluxes in place.
- With `periodic_boundary`, everything that looks at neighbouring cells in the x direction needs to wrap around (`periodic_x` in `core.py`).
- The vertical flux is not an input: `calculate_fz` computes it as the closure term of the moisture balance. `stabilize_fluxes` first limits horizontal fluxes to satisfy the CFL criterion.
- Accumulated output fields are reset after each write; the `s_track_*_restart` fields carry the state on. `losses` and `gains` keep account of water removed or added by boundaries and clipping.

## Conventions

- Latitude is decreasing and longitude runs from -180 to 180. A bounding box is `[west, south, east, north]`; `west > east` means it crosses the antimeridian and the data gets rolled.
- Precipitation and evaporation are both positive; vertical flux is positive downward.
- Model times are cftime objects, to support non-standard calendars. Use the helpers in `utils/calendar.py` instead of pandas or datetime equivalents.
- Every output variable needs an entry in `reference/variables.py`, or writing fails.
- `preprocessed_data_folder` can be a URL (OPeNDAP), so don't assume it is a `Path` in tracking code.
- Add user-visible changes to `CHANGELOG.md` under "Unreleased", and new dependencies to `pyproject.toml`.

## Tests

`tests/test_workflow.py` runs the CLI through session-scoped fixtures and compares all output variables with `tests/test_data/verify_output/` (tolerance: 1e-5 of the largest value of each variable). On a mismatch, the failure message gives the `cp` command to update the reference data; only do that when the numerical change is intended.

`test_output_figure` checks the tracking results, then the data in the figure, and then the image, so that the message tells where the problem is. Keep this order, and keep the image check.

`tests/test_tracking_options.py` compares two runs that should give the same result, e.g. one go versus a restart halfway. Prefer this over new reference data. Make sure such a test can't pass if the second run does nothing. Only backward tracking is covered, so check forward tracking separately.

`tests/test_physics.py` has cases where we know what should happen: a round trip with constant wind, including the numerical diffusion that theory predicts, and forward versus backward tracking between two regions. Keep the theory in its own function, and compare simulated with expected values directly.

If a new test finds a bug that gets its own PR, mark it with `xfail(reason=..., raises=<expected error>, strict=True)`. Without `raises`, the mark also hides mistakes in the test. The PR that fixes the bug removes the mark.

Before trusting a new test, check that it fails for the right reason: without the fix, or after breaking the code on purpose.

## Working towards upstream

Work is prepared in a fork (`Peter9192/WAM2layers`) and goes to `WAM2layers/WAM2layers` in small PRs. `PLAN.md` lists what comes next.

Peter likes to wrap up a session at some point. Then commit and push what's done, update `PLAN.md` and the memory notes, and say where to start next time.

- `main` mirrors upstream; never commit to it or merge fork PRs into it.
- `develop` (fork only) starts with this file and `PLAN.md`, and collects batches of work so they can be used together before upstream has them. Never open an upstream PR from `develop`: it would include these two files.
- A batch is a theme with one or more small PRs. Start the branch of each PR from `develop` and name it after the theme, e.g. `docs/...`, `tests/...`, `tooling/...` or `fix/...`. Peter reviews and merges all PRs.
- One purpose per PR. Separate commits within a PR are fine if they serve that purpose, e.g. automatic and manual fixes, or a bug fix and its test.
- PR titles and descriptions become the commit message of the merge: keep them short, in plain language, and describe the effect for users.
- Only `CLAUDE.md` and `PLAN.md` are committed directly to `develop`.
- If several PRs are open, test them merged together as well. They can break each other without a merge conflict.
- To send a batch upstream, first copy it onto `main`, which leaves out `CLAUDE.md`, `PLAN.md` and the other batches: `git switch -c <branch>-upstream <branch>`, then `git rebase --onto main <commit where the branch started>`. Run the tests again there. A batch that needs another one has to wait until that one is upstream.
- Upstream only allows squash merging, so one PR becomes one commit there. Give each PR one purpose that fits in its title, and split anything whose separate steps should stay visible.
- After upstream merges a batch: sync `main` and merge it into `develop`.
- Let contributors' own PRs be merged instead of copying their commits into ours. If CI fails for another reason, fix that in a separate PR first, then update their branch from `main`.
- The core maintainers have little time: keep PRs quick to review and add no recurring chores.
- Opening, changing or merging anything upstream, or pushing to a contributor's branch, needs explicit approval.
- Fork PRs go to `develop`, never to `main` or to the branch of another PR. If one depends on another, wait until that one is merged (check this with `gh pr view`). CI runs on every PR, whatever its target.
- Issues are enabled in the fork, for discussing choices before they go upstream. "Closes #" doesn't work there, because `develop` is not the default branch.
- Code in the documentation runs when it is built (see `docs/numerical_diffusion.md`). Read the Docs is about five times slower than a laptop, so check the preview of the PR.
- Documentation for developers is explanatory and conversational, like the rest of `docs/develop.md`.
