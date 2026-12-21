# Architecture: a proposal (round 4, step 6, second version)

21 December 2026. This replaces the module moves in `MODULES.md`, after Peter's comments
on it: think about the whole architecture, not only where modules sit. Nothing has
moved yet.

## The test: five ways to get data into a run

Peter's test: a good architecture handles these cleanly.

| | workflow | the layers come from | kept on disk |
|---|---|---|---|
| 1 | preprocess, then track | raw files, integrated into layers | yes, then read back |
| 2 | track on the fly | raw files, integrated when needed | no |
| 3 | 1 or 2 with remote raw data | OPeNDAP, ARCO-ERA5 (Zarr), ESGF (byte ranges) | either |
| 4 | shared preprocessed data, stored | Zenodo, 4TU | yes |
| 5 | shared preprocessed data, streamed | OPeNDAP | no |

I agree with the test. The five only differ in two choices: where the layers come from,
and whether they are kept. If that takes more than choosing two parts, the boundaries
are in the wrong place. Today it does:

- **The only joint between the stages is a folder of daily files with fixed names.**
  Preprocessing can only write there, and tracking can only read there (`input_path`,
  `load_day`). Tracking on the fly needed a monkeypatch of `InputData.read`
  (`trailblaze/on_the_fly.py`).
- **Local and remote reading share one function** (`load_day`), although they are
  different workflows: a remote read needs retries and checks for damaged data.
- **`download_preprocessed.py` repeats** the file names and the cropping, and
  `download.py` (example cases by DOI) is something else again.
- **Raw sources are chosen by a string** (`get_input_data(..., "ERA5")`) and a CLI
  command per source. Where the data is comes from `filename_template` (local only),
  except for ARCO, which has its bucket written into the code.
- **One setting, `preprocessed_data_folder`, is both** the output of preprocessing and
  the input of tracking, and there are two date ranges.
- **`Simulation` reads and writes by itself** (`InputData`, `write_output`,
  `ProgressTracker`), so a notebook can't give it other data or keep the output in
  memory.

## The proposal: one joint, and small parts on either side

The joint is a **layer source**: anything that gives the atmosphere in layers (the
preprocessed format) at a time, `source.at(time) -> xr.Dataset`. There are two kinds:

- **Preprocessed data**: daily files, as now. `LocalFiles(folder)` opens them;
  `RemoteFiles(url)` downloads a day with retries and checks. Separate classes, so the
  two workflows are separate.
- **Integrated on the fly**: `Integrated(raw)` computes the layers from a raw source
  with `integrate_layers`. A raw source gives columns: `q`, `u`, `v`, `dp` or surface
  values, `ps`, `precip`, `evap` (the contract that `input_validation.py` checks now):
  `Era5Files(template)`, `ArcoEra5()`, `CmipFiles(template)`, later `Esgf(...)`.

And a **store** that keeps the layers: `Store(folder)` writes days, and
`Kept(source, store)` reads a day from the store if it is there, and otherwise gets it
from the source and writes it. With these:

```mermaid
flowchart LR
    era5[Era5Files] --> int[Integrated]
    arco[ArcoEra5] --> int
    cmip[CmipFiles / Esgf] --> int
    int --> kept[Kept + Store]
    remote[RemoteFiles: OPeNDAP, Zenodo, 4TU] --> kept
    local[LocalFiles] --> forcing
    int --> forcing[ForcingProvider]
    kept --> forcing
    remote --> forcing
    forcing --> sim[Simulation]
    sim --> out[OutputWriter]
```

| | workflow | parts |
|---|---|---|
| 1 | preprocess, then track | `preprocess`: loop over days of `Kept(Integrated(Era5Files), Store)`; then track with `LocalFiles` |
| 2 | on the fly | track with `Integrated(Era5Files)` |
| 3 | remote raw | the same, with `ArcoEra5` or `Esgf` |
| 4 | shared, stored | `fetch`: loop over days of `Kept(RemoteFiles, Store)`; then track with `LocalFiles` |
| 5 | shared, streamed | track with `RemoteFiles` |

`download_preprocessed.py` then has no code of its own: it is workflow 4. Preprocessing
becomes a loop of a few lines. Workflow 1 and 2 give the same result (the experiment in
`trailblaze/on_the_fly.py` agreed to within rounding).

Between the source and the simulation sits a **ForcingProvider**: it keeps two input
times in memory, interpolates in time, and computes the face fluxes. That is the part of
`InputData` that is not reading, so reading and interpolating separate as well.

And `Simulation` gets its forcing and tagging from outside, and hands its output to
whoever runs it: `for output in sim.run(): writer.write(output)`. `Simulation(config)`
can still build the default parts, so existing scripts keep working.

## Module layout

```
wam2layers/
  cli.py            thin: reads the config, calls workflows
  config.py         later in sections, see "Zarr and new config" in PLAN.md
  workflows.py      preprocess, track, fetch: a few lines each; also the Python API
  simulation.py     Simulation: time loop, substeps, tagging; gets forcing, gives output
  model/            the numerics: numpy only, no files
    grid.py         Grid, face_fluxes, grid from coordinates (core.py, utils/grid.py)
    state.py        State and Forcing
    solvers/        horizontal advection, one module per scheme
      __init__.py   SOLVERS = {"upwind": ..., "mc": ..., "mpdata": ...}
      upwind.py
      limiters.py   minmod, van_leer, mc, superbee
      mpdata.py
    vertical.py     vertical flux, exchange between layers
    step.py         step, move, limit_fluxes
    layers.py       columns to layers: slabs, integrate_layers, negative humidity
  data/             everything that reads or writes
    conventions.py  names, units, attributes, layers, the two-layer format, file names
    checks.py       checks on columns (input_validation.py) and on layers (checks.py)
    raw/            era5.py, arco.py, cmip.py, later esgf.py: give columns
    preprocessed.py LocalFiles, RemoteFiles, Store, Kept
    forcing.py      ForcingProvider
    output.py       writing output (later Zarr)
    examples.py     example cases by DOI (download.py, example_cases.py)
  analysis/         visualization, animation
  utils/
    calendar.py
    monitoring.py   Profiler and ProgressTracker together
```

Answers to the comments on `MODULES.md`:

- **"`files/`" → conventions.** Agreed: `data/conventions.py`. It holds the conventions
  of the preprocessed format and the output, not files.
- **Grid, Forcing, State, Simulation at the same depth.** The numerical objects all go
  in `model/`, next to each other. `Simulation` sits one level up, because it is what
  connects data and model. I don't see the need for a separate flux object: the fluxes
  are part of `Forcing`, and the one operation on them, face fluxes, sits with the grid.
- **Preprocessing and tracking as short scripts.** Yes. The domain code (numerics,
  vertical integration, about 900 lines) stays in `model/`, and the workflows become
  compositions of a few lines. I would put them in `workflows.py` rather than in the
  CLI, so that notebooks and the CLI use the same functions.
- **Local and remote reading separated.** `LocalFiles` and `RemoteFiles`.
- **A `solvers` module** (Peter's later suggestion). Yes: the schemes are becoming a
  family (upwind, four limiters, MPDATA, maybe PPM next, see the literature scan in the
  MPDATA commit). One module per scheme, all with the same signature
  `solve(s, fx, fy, mass, dt) -> inflow`, and a dict from the name in the config to the
  function. A new scheme is then one file and one line, `move` loses its `if` on names,
  and the config can take its choices from the dict. Upwind ignores `mass` and `dt`;
  that is the price of one signature, and it makes clear that upwind needs nothing
  else. The vertical exchange stays in `vertical.py`: it has one scheme.
- **Profiling and progress together.** Agreed, my earlier split was wrong: both report
  how a run is going. `utils/monitoring.py`.
- **`download` and `download_preprocessed`.** Example cases are raw input to try the
  model with (`data/examples.py`, CLI `wam2layers download <case>`, as now). Shared
  preprocessed data is workflow 4 (`wam2layers fetch`), without code of its own.

## The CLI and the config

```
wam2layers preprocess config.yaml   # workflow 1 and 3: raw data to the store
wam2layers track config.yaml        # from the input named in the config: on the fly or preprocessed
wam2layers track config.yaml --keep # on the fly, and keep the layers in the store
wam2layers fetch config.yaml        # workflow 4: shared preprocessed data to the store
wam2layers download example-input-eiffel
```

```yaml
input:
  source: era5      # era5, arco-era5, cmip, or preprocessed
  location: ./ERA5_{year}-{month:02d}-{day:02d}{levtype}_{variable}.nc  # template, folder or URL
store: ./preprocessed  # optional: where the layers are kept
```

The dates to preprocess default to the tracking dates, so one date range is enough.

## Costs and risks

- **On the fly costs time** if you track the same data more than once: for Eiffel,
  preprocessing takes about 30 s and tracking about 35 s. For one run it doesn't matter.
  For many runs, keep the layers (`--keep`).
- **Raw sources must read any time in any order**, because tracking backward goes back
  in time. All current readers open data by date, so they can.
- **Parallel preprocessing** stays possible: days are independent, and each process
  writes its own day to the store.
- **Old preprocessed files** stay readable: `conventions.py` knows both the two-layer
  names and the `layer` dimension.

## Steps, each a small PR without a change in results

1. Separate reading from interpolation: `LocalFiles`, `RemoteFiles` and a
   `ForcingProvider` replace `InputData` and `load_day`.
2. `Simulation` gets its forcing from outside and gives its output back; writing moves
   to `output.py`. `Simulation(config)` keeps working.
3. `Integrated`: tracking on the fly (workflow 2), tested against preprocess-then-track.
4. `Store` and `Kept`: preprocessing becomes a loop, and `fetch` replaces
   `download-preprocessed`.
5. Move modules into `model/` and `data/`, without changes in the code.
6. The config in sections, together with "Zarr and new config" in PLAN.md.

Steps 1 and 2 also make the control centre (step 5 of the round) simpler: it needs
exactly a `Simulation` that gets forcing and gives output.

## Call graphs in the documentation

Yes, I think that fits the developer docs. A drawing by hand goes out of date, so I
would generate it when the docs are built, from the code itself (with `ast`, no new
package), and render it with Mermaid. A prototype is in `docs/how_it_works.md`.
