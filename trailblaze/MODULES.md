# Module structure: a proposal (round 4, step 6)

**Superseded by `ARCHITECTURE.md`**, after Peter's comments on this version.

Written on 21 December 2026 for branch `trailblaze`. Nothing has moved yet: this is for
discussion. Every move below is a rename with no change in behaviour.

## The import graph now

29 modules, 4379 lines. 41 imports cross a package boundary (counting cli, config,
checks, download*, example_cases as one top-level package). Most are harmless: 14 go
to `config` and 8 to `utils.calendar`. What matters are four cycles between packages:

- tracking → preprocessing: `tracking/io.py` imports `add_bounds` from
  `preprocessing/utils.py`.
- top ↔ tracking: `download_preprocessed.py` imports `select_subdomain` from
  `tracking/io.py`, and `tracking/io.py` imports `check_input` from `checks.py`.
- top ↔ preprocessing: `cli` imports `shared`, and `shared.py` imports `checks`.
- top ↔ utils: `config` imports `utils.calendar`, and `utils/profiling.py` imports
  `Config` (`utils/calendar.py` only for type checking).

Knowledge of the preprocessed file format is in `utils/layers.py`,
`reference/variables.py`, `checks.py`, `tracking/io.py` (`LAYERED`, `SURFACE`,
`input_path`, variable selection) and `preprocessing/utils.py` (`add_bounds`). The file
name `*_fluxes_storages.nc` is written out three times.

## Proposed layout

```
wam2layers/
  cli.py, config.py                 unchanged
  download.py                       + AVAILABLE_CASES from example_cases.py
  download_preprocessed.py          unchanged
  files/                            NEW: the file format, used by both stages
    layers.py                       <- utils/layers.py
    variables.py                    <- reference/variables.py
    checks.py                       <- checks.py
  preprocessing/
    arco.py, cmip.py, era5.py, input_validation.py, xarray_append.py   unchanged
    shared.py                       the pipeline: dates, dispatch, writing
    integrate.py                    NEW <- slabs, integrate_layers, shift_longitude
    utils.py                        without add_bounds
  tracking/
    core.py, io.py, simulation.py   io.py without select_subdomain
    progress.py                     NEW <- ProgressTracker
  analysis/                         unchanged
  utils/
    calendar.py, regions.py         unchanged
    grid.py                         + add_bounds, select_subdomain
    profiling.py                    peak_memory and Profiler only
```

## The moves, and why

1. **`add_bounds` and `select_subdomain` to `utils/grid.py`.** Both are grid
   operations, and each is the only cause of an import between stages. Removes two
   cycles. Touches `test_io.py`.
2. **A `files/` package for the format.** All three modules describe the files between
   the stages, and both stages import all three. This does not reduce the number of
   imports, but removes the cycles through `checks`, the top-level `checks.py` and the
   one-module `reference/` package, and gives one folder to read for the format.
   Reading and damaged downloads (`check_values`, `open_file`, `load_day`) stay in
   `tracking/io.py`. Cheap timing: `checks.py` and `utils/layers.py` are new on
   `trailblaze`, so the clean PRs that bring them can put them in `files/` directly.
3. **`input_validation.py` stays in `preprocessing/`.** Its only user is
   `shared.get_input_data`: it checks what the source modules return, which is internal
   to preprocessing. `checks.py` is used by both stages. They only look alike because
   both check data.
4. **`example_cases.py` (6 lines) into `download.py`.** `cli.py` is its only user. No
   `data/` package for two modules, and downloads stay in the core package because
   `wam2layers download` is a CLI command.
5. **Split `preprocessing/shared.py`.** The physics (`slabs`, `integrate_layers`,
   `shift_longitude`, about 140 lines) goes to `integrate.py`, so it can be read and
   tested on its own; `shared.py` keeps the pipeline.
6. **`ProgressTracker` to `tracking/progress.py`.** About 120 of the 192 lines of
   `utils/profiling.py` are only for tracking (it knows `e_track` and
   `tagged_precip`), and it is the only reason `utils` imports `Config` at run time.

Result: about as many imports across packages, but the cycles drop from four to one,
which is only for type checking.

## Left as it is

- `cli.py` and `config.py` at the top: the two shared entry points. `config.py` is
  large, but it is one Pydantic model whose docstrings feed the docs.
- `tracking/io.py` as one module: `InputData` reads, caches and interpolates. It returns
  a `Forcing`, but its cache is tied to the open file; a `forcing.py` would import
  `io.py` straight back.
- No shared output writing: preprocessing and tracking share about 6 lines of encoding,
  and otherwise write differently (appending vs `time_bnds`).
- `xarray_append.py`: adapted third-party code, clearer on its own.
- `preprocessing/utils.py`: after move 1 it still holds helpers for ERA5 and ARCO.
- Renaming `shared.py` to `pipeline.py` would be clearer after move 5, but touches
  `cli.py`, a test and CLAUDE.md. Only if the maintainers want it.

## Order of PRs

1. `add_bounds` and `select_subdomain` to `utils/grid.py` ("Tracking no longer imports
   from preprocessing").
2. `ProgressTracker` to `tracking/progress.py` (check against `develop` first).
3. The physics of preprocessing to `preprocessing/integrate.py`.
4. `example_cases.py` into `download.py`, and `docs/develop.md`.
5. `reference/variables.py` to `files/variables.py`, and CLAUDE.md.
6. The clean PRs for input checks and layers create `files/checks.py` and
   `files/layers.py` directly.

1, 3 and 4 also apply to `develop` today. Also noticed: lines 43 to 45 of CLAUDE.md
describe `backtrack.py`, `forwardtrack.py` and `io.load_data`, which no longer exist on
`trailblaze`.
