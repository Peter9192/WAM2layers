# The structure, take two: three kinds of data, three operations

A proposal after Peter's review of round 5 (21 December 2026), **implemented on 22
December** with Peter's answers:

1. Classes, numpy style: the objects are classes with methods, but you make them with
   functions (`forcing.open_folder`, `forcing.from_atmosphere`, ...), never directly.
   Names: `AtmosphereData` (Peter's suggestion; not `SourceData`, because "source"
   already means the evaporation source region, and `forcing_data.source`),
   `ForcingData`, `OutputData`, without a `WAM2Layers` prefix: they live in
   `wam2layers.` already. The step tuple is `StepForcing`. Open: the config section is
   still called `raw_data`; rename it to `atmosphere_data` once the names are settled.
2. Levels: in each dataset. `fix` gives the pressure at the top and bottom of each
   level; `atmosphere/utils.py` has `pressure_level_edges` as a helper that ERA5 and
   CMIP6 call (no shared contract beyond `checks.py`).
3. `OutputData` has the same verbs now.
4. `step` and `move` are one function; the tests are updated.
5. The verbs are `open_folder`, `open_url`, `download(url, folder)` in each module.

Differences from the text below: `model/` stays at the top level (forcing data uses
its grid too, and under `track/` it made an import cycle); `ForcingData.at`
interpolates, `during(start, end, grid)` gives a model step its numpy arrays.

## The picture

```mermaid
flowchart LR
    subgraph raw [Raw data]
        rr[(remote)] <--> rl[(local)] <--> rm[RawData]
        rr --> rm
    end
    subgraph forcing [Forcing data]
        fr[(remote)] <--> fl[(local)] <--> fm[ForcingData]
        fr --> fm
    end
    subgraph output [Output data]
        or[(remote)] <--> ol[(local)] <--> om[OutputData]
        or --> om
    end
    rm -- preprocess --> fm -- track --> om -- analyse --> fig[figures, numbers]
```

Every kind of data has the same verbs, so they are easy to see in a call graph and
easy to guess in an editor:

| | RawData | ForcingData | OutputData |
|---|---|---|---|
| read remote into memory | `RawData.open(url)` | `ForcingData.open(url)` | `OutputData.open(url)` |
| copy remote to local | `stores.download(url, folder)` | same | same |
| read local | `RawData.open(folder)` | `ForcingData.open(folder)` | `OutputData.open(folder)` |
| write local | (the dataset's own tools) | `forcing.save(folder)` | `output.save(folder)` |
| one time | `raw.at(t)` | `forcing.at(t)` | `output.at(t)` |

`open` takes a folder or a URL: the difference is in the store, not in the data. The
download of an example case (now `download.py`) is the same `download` of a remote raw
store, plus its config.

The operations are each one function from one kind of data to the next:

```python
raw = RawData.from_config(config)  # config.raw_data says dataset and where
forcing = preprocess(raw, config.forcing_data)  # a ForcingData, made when asked for
output = track(forcing, config)  # an OutputData, made when asked for
analyse.sources(output)
```

with shortcuts for the usual cases, so a script doesn't have to know the chain:

```python
forcing = ForcingData.from_config(
    config
)  # from raw data or a store, as the config says
```

## ForcingData is the central object

`ForcingData` becomes a class instead of a bare function. It keeps the composability
of round 5 (each method returns a new ForcingData), but groups what belongs together:

```python
class ForcingData:
    def at(self, t) -> xr.Dataset: ...         # the data at any time; between input
                                               # times, interpolated linearly
    def during(self, start, end) -> Atmosphere # what one model step needs: the states
                                               # at both ends, the fluxes halfway, numpy
    grid: Grid                                 # the grid cells, from the coordinates
    def crop(self, bbox) -> ForcingData
    def save(self, store) -> ForcingData       # passes it on, keeps whole days
    @classmethod open(location, settings)      # folder or URL; checks the settings
    @classmethod from_config(config)
```

That removes `Interpolation`: interpolating in time is what `ForcingData.at` does
between input times, and `during` is what is now `Interpolation.forcing`. The
`Forcing` NamedTuple in `model/state.py` becomes `Atmosphere` (its docstring already
says "the atmosphere during one timestep"), so there is one thing called forcing.

## Preprocessing: datasets give levels, preprocessing makes layers

Peter's point: `integrate_layers` mixes dataset fixes with the one generic job. The
split I propose:

- **A dataset's `fix`** gives the data on its own levels, cleaned: the conventions
  (longitude -180 to 180, latitude from north to south), ERA5's negative humidity
  moved down, the total column water correction, and **the pressure at the top and
  bottom of each level**. That is the one thing that differs between kinds of levels,
  so it gets small named functions in `raw/levels.py` that the datasets call:
  - `model_levels(dp)`: the edges follow from dp;
  - `pressure_levels(p, ps, surface)`: edges halfway between the levels, the surface
    values for the air below the lowest level (now `slabs`, a name I made up);
  - a subset of model levels needs no third function: ERA5's `fix` already computes
    dp over the levels it got.
- **`preprocess`** only does what is the same for every dataset: given each level's
  pressure range and the layer boundaries, take the part of each level in each layer,
  and sum moisture and fluxes. About 40 lines instead of 120, no dataset names in it.

The checks between the two (`validation.py`) then check one contract instead of two.

## Tracking: Simulation and the model

- `model/step.py`: `step` and `move` are one function now split at an odd place
  (`move` exists so that tests and the round 4 diagnosis could call the numerics
  without a State). I'd make `step` read top to bottom as the physics, with a few
  named parts: fluxes in the tracking direction, the vertical flux, transport, the
  sinks and sources, the column that has to hold it. Signature
  `step(state, atmosphere, tagging, grid, settings)`.
- **Limiting**, named by what it limits, because there are four different things:
  - `cap_outflow` (now `limit_fluxes`): no cell gives away more than it holds, the CFL
    safeguard near the poles;
  - `cap_vertical_flux` (in `calculate_fz`): the vertical exchange takes no more than
    each side holds;
  - `fit_in_column` (now inline in `move`): tracked moisture can't exceed the total;
  - flux limiters keep their textbook name, inside `solvers/` only.
- `solvers/upwind.py` gets the upwind code itself (now in `grid.py`), so each solver
  file holds its whole scheme.
- `tagging.py` moves into `track/`, next to the simulation that uses it.

## The source tree

```
wam2layers/
  config/        raw.py, forcing.py, tracking.py, upgrade.py (v3), __init__ (Config)
  cli/           preprocess.py, track.py, analyse.py, download.py, __init__
  stores.py      folders and URLs: one file per day, download, the settings attribute
  raw/           RawData, levels.py, checks.py, era5.py, arco_era5.py, cmip6.py, ukesm.py
  forcing/       ForcingData, preprocess.py (levels to layers)
  output/        OutputData (writing, reading, restart)
  track/         simulation.py, tagging.py, model/ (grid, state, step, vertical, solvers/)
  analyse/       figures and animations
  conventions/   names, attributes, the two-layer format
  utils/         calendar, monitoring
```

Nothing at the top level but the three kinds of data, the three operations, and what
they share (config, stores, conventions). `store.py`'s mix of `open_file`,
`download_day`, `daily_files`, `check_values`, `forcing_variables` becomes
`stores.py` (generic: day paths, read a day local or remote, write a day, settings)
plus methods of ForcingData; OutputData uses the same store code.

## The diagrams

The call graphs in "How the code fits together" become: first the picture above (by
hand, it is the design), then per operation a call graph that stops at the methods of
the data classes. If the code matches the picture, the graphs are small. The
Structurizr model gets the same three columns; its component view would show the
packages above.

## Questions for Peter

1. Classes for the three kinds of data, with methods that return new ones (as above),
   or keep functions and only fix the names?
2. Pressure and model levels: shared functions in `raw/levels.py` that each dataset
   calls (my proposal), or all inside each dataset?
3. `OutputData` with the same verbs: worth it now, or only once output goes to Zarr?
4. `step` and `move` as one function: fine to change `test_physics` and `test_step`
   to call `step`?
