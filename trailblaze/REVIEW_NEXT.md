# Round 5: a review of the plan, and a proposal (second version)

21 December 2026. The first version (commit fa2ab13) reviewed `NEXT.md`. This version
takes in Peter's answers. Questions for Peter are at the end.

## Decided

- **"Forcing data"** for what the model is driven with (the preprocessed format, now
  "layers" or "input data"). `core.Forcing` (the atmosphere during one timestep) keeps
  its name: one step of forcing data.
- **`Simulation` gets its forcing data from outside** and gives its output back. Done:
  commit 3466d18 (no change in results).
- **Breaking the config and the CLI is fine** on `trailblaze`. Later we work towards it
  from `main`: non-breaking changes in a last v3 release, then the breaking ones for v4.
- **Stores document themselves**, so that a simulation can be reconstructed from them.
  A store that doesn't match the config is an error.
- **Zarr for both** the forcing store and the output.
- **One store, many runs.** A forcing store can be made once (say, all of ERA5) and
  used by many runs with other domains, periods and tagging regions. See "One store,
  many runs" below.
- **`fetch` and `fix`**: ARCO-ERA5 is the same data as ERA5 from the CDS, stored
  differently. So both use the same ERA5 `fix`; only `fetch` differs.
- **The vertical flux**: derivation for N layers checked against section 4.1 of the v3
  paper, see below.
- **CMIP7 and the literature scan** run in parallel (in agents), and so does the
  control centre, on the new `Simulation`.

## Data flow

Only data, no simulation steps. A **store** is one kind of thing, whoever made it: a
folder or a URL with forcing data, which says in its attributes how it was made. So
reading one doesn't care whether we made it here, or someone shared it.

```mermaid
flowchart LR
    raw[(raw data: files, ARCO, ESGF)] --> fetch
    subgraph dataset[a dataset module]
        fetch --> fix
    end
    fix --> integrate
    integrate --> forcing{{forcing data}}
    store[(forcing store: folder or URL)] --> open --> forcing
    forcing -. "if store is set" .-> save --> store
    forcing --> sim[Simulation]
    sim --> output[(output store)]
```

In code, everything on the left is a function of time that gives a dataset:

```python
# a dataset module (wam2layers/datasets/era5.py): fetch and fix
def fetch(time, location, settings) -> xr.Dataset: ...  # where and how it is stored
def fix(native, settings) -> xr.Dataset: ...  # what the numbers mean


# ARCO-ERA5 (datasets/arco_era5.py) has its own fetch, and imports fix from era5

forcing_data = integrate(raw_data("era5", template, config), config)  # on the fly
forcing_data = open_store("./forcing/eiffel")  # a folder, or a URL
forcing_data = save(forcing_data, "./forcing/eiffel")  # passes it on, keeps a copy

sim = Simulation(forcing_data, config)
```

`save` keeps each day it passes on, and gives a day from the store instead if it is
there already (unless `overwrite`). That is the cache that worried me in the first
version; it is safe if the store documents itself (below), and if each day is written
to a temporary file that is renamed when complete, so a store never has half days.
Tracking backward collects a day before writing it.

## The config and the CLI

Two settings for the forcing data, as you suggested, plus an explicit source, so that
nothing depends on whether a path is given:

```yaml
raw_data:
  dataset: era5          # era5, arco-era5, cmip6, ukesm: which fetch and fix
  location: ./ERA5_{year}-{month:02d}-{day:02d}{levtype}_{variable}.nc

forcing_data:
  source: raw_data       # or the folder or URL of a forcing store
  store: ./forcing/eiffel  # optional: keep a copy here, and use it next time
  overwrite: false       # make the copy again, even where it exists

output_data: ./output/eiffel
```

```
wam2layers preprocess config.yaml   # fill the store, without tracking
wam2layers track config.yaml        # track; uses the store where it has the data
wam2layers download example-input-eiffel
```

The five workflows from your comment then need no other settings:

| | workflow | `source` | `store` |
|---|---|---|---|
| 1 | preprocess, then track | `raw_data` | a folder; `preprocess`, then `track` |
| 2 | on the fly | `raw_data` | none |
| 3 | remote raw data | `raw_data`, with a URL or ARCO as `location` | either |
| 4 | shared, kept | the URL of a store | a folder |
| 5 | shared, streamed | the URL of a store | none |

One config serves preprocessing and tracking: no editing the config between them, and
one date range (preprocessing covers the tracking dates). `download-preprocessed` goes.

## Self-documenting stores

- **A forcing store** keeps in its attributes: the `raw_data` and layer settings (number
  of layers, boundaries, `face_fluxes`), the version of WAM2layers, and where the raw
  data came from (`source` and `history`, as now). Opening it checks these against the
  config: a mismatch is an error, which `overwrite: true` resolves by making it again,
  and which you can turn into a warning (as other checks that users may overrule).
- **The output** already keeps the whole config (`WAM2Layers_config`). With a
  `Config.from_output(path)` you can run it again, or continue it.

## One store, many runs

Peter's caveat: preprocessing can be reused across cases, e.g. the whole ERA5 archive,
then many runs with other tracking domains and periods. That means:

- **The config splits in two parts**: what makes the forcing data (`raw_data`, the layer
  settings, `input_frequency`) and what a run does with it (tracking domain, dates,
  tagging, timestep, scheme, output). Only the first part is stored with the forcing
  data and compared when a run opens the store. A run may use any part of a store in
  space and time; a run that asks for times or a region the store doesn't have is an
  error that says what the store does have.
- **Preprocessing has its own domain and period**, which default to the run's but can
  be larger. No more second date range in the run's config: `wam2layers preprocess`
  takes them from the forcing part.
- **Chunks are tiles, not whole maps.** A run over Europe should not read global maps.
  Chunks of one time and, say, 128 by 128 cells, with Zarr sharding so that a day is
  still one file, let a regional run read only the tiles it needs.
- **Many runs at once.** Readers never get in each other's way. To fill a store from
  several runs at once, the time axis of the whole store is created in advance; each
  run then writes whole days, and never changes the metadata. A day must be a whole
  shard: a shard is rewritten as a whole, so two runs writing parts of the same shard
  would overwrite each other. With that, it is safe in Zarr (not tried yet). Extending a store to new years is a separate,
  explicit step (`wam2layers preprocess` with a later end date).
- **The location of the raw data is recorded but not compared**: data that moved to
  another disk is still the same data.

## Formats: Zarr, and maybe STAC

What has become common practice for cloud-optimised data, and what I'd take from it:

- **Zarr v3, one store per run**, for the forcing store and the output, instead of a
  netCDF file per day. It can be read while the model runs (round 2). The two problems
  we found then have answers: many small files (106 instead of 4) are what Zarr v3
  sharding is for (many chunks in one file), and time decreasing when tracking backward
  goes away if the time axis is created in advance (all output times are known) and
  each output is written into its place (`to_zarr(region=...)`).
- **Chunks of one time**: the model reads and writes one time at a time. For forcing
  stores, tiles in space as well (above); the output of a run is small enough for
  whole maps. Analyses of time series at one point would prefer other chunks; leave
  that to rechunking afterwards.
- **CF conventions** for names, units and coordinates, as now, so any tool can read it.
- **STAC** only for sharing: a small JSON item next to a store (its region, period,
  dataset and settings, with the datacube extension) makes it findable in a catalog,
  e.g. on 4TU or Zenodo. Not needed to run the model, so later.
- **netCDF stays readable**: the published preprocessed data on 4TU (OPeNDAP) is daily
  netCDF, so `open_store` reads both.

I haven't tried sharding and region writes with our data yet: that is a short
experiment before deciding.

## Assume the experiments come in

The trailblaze folder holds experiments (JAX, Rust, Numba, Zarr output, the control
centre, on the fly). The architecture should assume that some of them become part of
the package:

- **Backends**: `core.py` uses numpy only, on whole arrays, without assigning into
  them, and `State` and `Forcing` are NamedTuples, which JAX takes as they are. Then a
  backend is a choice of array module (`numpy` or `jax.numpy`), not a second copy of
  the algorithm. This already broke once without anyone noticing: the vertical flux
  limit of round 4 assigned into an array (fixed in 37c683f). So a test that runs
  `step` with JAX belongs in CI, as an optional extra like `viz`.
- **Solvers** (upwind, limiters, MPDATA) in `solvers/`, as planned.
- **Zarr** for stores and output, as decided.
- **The control centre and other front ends** use `Simulation` only through one
  interface. That interface could be BMI, see next.
- **Rust and Numba** stay experiments: JAX does the same without a second copy of the
  algorithm (round 2).

## BMI

The `Control` class of the control centre (step, step back, reset, fields, totals)
looks a lot like the [Basic Model Interface](https://github.com/csdms/bmi): `initialize`
from a config file, `update`, `update_until`, `get_value`, `get_current_time`, grids,
`finalize`. With BMI as the interface of WAM2layers:

- A thin class `Wam2layersBmi(bmipy.Bmi)` around `Simulation`, maybe 150 lines. Its
  variables are the state and the forcing fields; its grids the lat/lon grid
  (`uniform_rectilinear`), with layers as a third dimension.
- [Remote BMI](https://github.com/eWaterCycle/remotebmi) then serves it over HTTP, and
  [bmi-controller](https://github.com/BSchilperoort/bmi-controller) works as it is.
  WAM2layers could also be coupled to other models, e.g. in eWaterCycle.
- The control centre would speak Remote BMI for stepping and fields, and keep a few
  endpoints of its own for what BMI doesn't have (coastlines, the tagging outline,
  snapshots).

Things that don't fit BMI as easily:
- **Stepping back** is not in BMI. It would stay in the controller: snapshots of
  `(time, state)`, as now.
- **Time goes down when tracking backward.** BMI doesn't forbid it, but clients may
  assume that time increases (`update_until`, plots). To check with bmi-controller.
- **Dependencies**: `bmipy` needs numpy, click, jinja2 and black (for its code
  generator), and `remotebmi` needs connexion and uvicorn. Both as an optional extra.

My advice: yes, as the one interface for front ends, after the data side is done. A
first check is cheap: the BMI class with `remotebmi`, and bmi-controller on the Eiffel
case.

## The vertical flux with N layers

Written out in `docs/theory.md` ("The vertical flux with any number of layers"), and
checked: equations 20, 21, 23 and 24 of the paper, with the layers from the bottom up,
give the flux through the top of layer m as the sum over the layers below it of the
residual minus the error. With two layers that is equation 25. `calculate_fz` is exactly
that (a cumulative sum); a check with four random layers closes the balance, with
errors in proportion to the moisture at the end of the step, as in the code.

Two things I found on the way:
- The equations leave open which moisture divides the rain and the error. The code
  uses the moisture halfway for the rain (the rain is taken halfway), and at the end for
  the error (equation 20 has the error at t + 1). Both as in v3; now written down.
- **The limit is stricter than needed**: it divides by 1 + kvf for both layers, but the
  layer the net flux goes to only loses kvf |F| dt (mixing). An exact limit per side
  would allow 4/3 more there (kvf = 3), but it changes results. This also answers the
  TODO in the code ("why not just the upstream bucket?"): because mixing also takes
  from the other layer. The TODO now points to the docs.

## Order

1. Done: `Simulation(forcing_data, config)`, `run` gives the output back,
   `workflows.track` does the reading and writing.
2. Done: `integrate` on the fly, tested against preprocess-then-track with `assert_equal`
   (both rounded to float32).
3. `fetch` and `fix` for ERA5, ARCO-ERA5 and CMIP6; UKESM as the test of the design.
4. `open_store` and `save`, the self-documenting attributes, the new config and CLI.
5. The Zarr experiment (sharding, region writes); then Zarr for stores and output.
6. Module moves, `solvers/`; regenerate the call graphs after each step.
7. Later, with a real UKESM reader: winds at the faces.

## Questions for Peter

1. `source: raw_data` as an explicit keyword next to a folder or URL: clear enough?
2. Answered: an error.
3. Answered: Zarr for both.
4. The exact limit per side on the vertical flux: try it, knowing it changes results?
