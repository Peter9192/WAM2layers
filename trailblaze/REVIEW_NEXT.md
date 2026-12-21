# Round 5: a review of the plan, and a proposal

21 December 2026. Before starting on `NEXT.md`, Peter asked for a critical review of
it: does the plan make sense, or is another design or order better? Nothing is coded
yet. Questions for Peter are at the end.

## In short

The direction is right: three formats, small `fetch` and `fix` functions per dataset,
`Simulation` getting its data from outside, and call graphs before code. The "layer
source" joint of `ARCHITECTURE.md` survives, with your names. But the plan has gaps
that would cost us time once coding starts:

1. **Track B can't start in parallel.** B2 needs the new `Simulation` interface, but
   that only comes in A6, after you have reviewed A1 to A5. (`NEXT.md` says "step A3",
   which is the integrator; a leftover from an older numbering.) Fix: change
   `Simulation` first. It doesn't depend on the data model.
2. **`RawData` is not one format.** ERA5 files, ARCO, CMIP6 and UKESM all differ; what
   they share only exists after `fix`. So `RawData.from_disk` / `from_url` has nothing
   generic to do. For raw data, the location is an argument of `fetch`.
3. **`fetch` means two things.** In `cmip7/fetch.py` it downloads a subset to disk; in
   A2 it gives data at a time to the integrator; and `ARCHITECTURE.md` used
   `wam2layers fetch` for shared preprocessed data. It needs one meaning.
4. **Layers from a moisture profile need a pass over the data first.** The boundaries
   come from a mean profile over the whole period (`round4/setup.sh`). On the fly, they
   must be known before the first step, so suggesting them is a separate step.
5. **Naming a store after origin and settings** is the complexity you were afraid of.
   Simpler: you name the folder, the files say what made them, and reading checks it.
6. **Face fluxes from a C-grid help less than it seems.** UKESM gives the winds at the
   faces, but the moisture is still at the centres and the winds are on other levels
   (rho vs theta). So only the horizontal averaging of the wind is saved. Worth a place
   in the contract now, but code it with a real UKESM reader, not in the refactor.
7. **The round is too big.** Architecture, control centre, the vertical flux maths, an
   examples page with a literature scan, and CMIP7 research. And the check of
   `calculate_fz` needs your N-layer derivation, which isn't in the repo.

Details, the design I propose instead, and an order follow.

## What holds up

- **Three formats, with origin and location kept apart.** Yes. Origin (ERA5, UKESM) is
  metadata. Location (MARS, ARCO, ESGF, 4TU, a USB stick) is a path or a URL.
  Representation (CDS netCDF vs ARCO Zarr) decides which `fetch` you need.
- **Two functions per dataset, no class hierarchy.** Yes, and the current code shows
  why the split is in the right place: `arco.py` repeats the ERA5 conversions
  (accumulations to fluxes, dew to precipitation, hPa to Pa, `qs` from the dew point).
  With `fetch` for where and how the data is stored, and `fix` for what the numbers
  mean, ARCO is `fetch_arco` + the ERA5 `fix`. In your terms: `fetch` is about
  location and representation, `fix` about origin.
- **On the fly, with storing as an option.** Yes. It already gave the same result to
  within rounding (`on_the_fly.py`).
- **`Simulation` gives its output back.** Yes, and its signature is free to change:
  `Simulation` only exists on `trailblaze`, upstream still has `run_experiment`.

## Details of the gaps

**The GUI and `Simulation`.** `State` is already an immutable `NamedTuple`, and `step`
returns a new one. So a snapshot is just `(time, state)`, stepping back is going back
in a list, and B2 needs almost nothing from the backend. What it does need is
`Simulation` without reading and writing inside. That is one small step, so do it first,
and start the agent on it.

**Remote raw data on the fly can be slow.** ESGF byte ranges read a global field per
time (`CMIP7.md`: 4 minutes for three weeks of Eiffel). Tracking back reads each time
once, so it is not worse than preprocessing, but a second run pays again. Keeping a
cropped raw subset, as `cmip7/fetch.py` does, is the dataset's own business (a cache
inside its `fetch`), not something the architecture needs to offer.

**Storing while tracking back.** The days come in reverse order, and the files must have
increasing times (`check_values`). So storing collects a whole day in memory and writes
it once complete. Small, but easy to get wrong.

**On the fly equal to preprocess-then-track, exactly.** Preprocessed files are float32.
If the integrator always rounds to float32, both paths give the same numbers, and the
test can use `assert_equal` instead of a tolerance.

**The call graphs (A5).** A skeleton with stubs, only to generate a graph, is work we
throw away. I drew the graph by hand below, with the code that each workflow would
take. Once the code exists, `docs/how_it_works.md` makes the real ones.

**Names.** `io.InputData` (reads and interpolates) clashes with your `InputData` (the
layered format). The current class becomes the interpolation, see below. And "input
data" is a bit vague next to raw input files (`input_frequency`, `filename_template`);
"layered data" would say what it is. Your call, I use your names here.

## The design I propose

The joint is a function: give it a time, get the layers back (`t -> xr.Dataset`).
Everything on the left makes such a function; `Simulation` takes one.

```python
# a dataset: one module, two functions (wam2layers/datasets/era5.py)
def fetch(time, location, settings) -> xr.Dataset: ...  # its own names, one time
# fix gives the column contract, which input_validation.py checks now
def fix(native, settings) -> xr.Dataset: ...


template = "./ERA5_{year}-{month:02d}-{day:02d}{levtype}_{variable}.nc"
raw = raw_data("era5", template, config)
layers = integrate(raw, config)  # t -> layers, the layer settings from the config
layers = input_data.from_disk("./prep")  # t -> layers, daily files
layers = input_data.from_url(url)  # t -> layers, with retries and checks
layers = input_data.stored(layers, "./prep")  # passes them on, and writes each day

sim = Simulation(layers, config)  # interpolation in time stays inside
for output in sim.run():  # one dataset per output time
    output_data.to_disk(output, config)
```

`raw_data` is the only place that knows the datasets: a dict from the name in the
config to the module, then `check_columns(fix(fetch(t)))`. The five workflows:

| | workflow | code |
|---|---|---|
| 1 | preprocess, then track | `input_data.to_disk(integrate(raw), folder, dates)`, then `Simulation(input_data.from_disk(folder))` |
| 2 | on the fly | `Simulation(integrate(raw))`; with `--store-intermediate-data`, `Simulation(stored(integrate(raw), folder))` |
| 3 | remote raw | as 1 or 2, with `raw_data("arco-era5", ...)` or a URL as location |
| 4 | shared, stored | `Simulation(stored(input_data.from_url(url), folder))`, next time `from_disk(folder)` |
| 5 | shared, streamed | `Simulation(input_data.from_url(url))` |

And UKESM: a module with the `fetch` of `cmip7/fetch.py` (per time instead of a
download) and the `fix` of `ukesm_adapter.py` (`dp` from hybrid heights, winds, daily
fluxes). No monkeypatching.

```mermaid
flowchart LR
    subgraph ds[a dataset module]
        fetch --> fix
    end
    fix --> check[check_columns]
    check --> integrate --> stored
    from_disk --> interp
    from_url --> interp
    integrate --> interp
    stored --> interp
    interp[interpolate in time, face fluxes] --> step[Simulation.step] --> core[core.step]
    run[Simulation.run] --> step
    run --> to_disk[output_data.to_disk]
```

**Storing.** No read-through cache (`Kept` in `ARCHITECTURE.md`): it can mix files from
different settings, and half-written days. Instead the folder is named by the user,
the files keep the dataset, location, layer settings and version in their attributes,
and `from_disk` compares them with the config: a warning, or an error you can switch
off.

**Face fluxes.** The contract allows the winds at the east and south faces
(`u_east`, `v_south`); `integrate` then multiplies them with the moisture averaged to
the faces, and skips averaging the wind. Coded together with the UKESM reader.

**Layer boundaries from a moisture profile.** A separate function and command that reads
raw data for a sample of times and prints `layer_boundaries` for the config.

**Config and CLI.**

```yaml
raw_data:
  dataset: era5        # era5, arco-era5, cmip6, ukesm: which fetch and fix
  location: ./ERA5_{year}-{month:02d}-{day:02d}{levtype}_{variable}.nc  # or a URL
input_data: ./preprocessed  # folder or URL; leave out to integrate on the fly
```

```
wam2layers preprocess config.yaml   # raw_data -> input_data (a folder)
wam2layers track config.yaml        # input_data if given, otherwise raw_data on the fly
wam2layers track config.yaml --store-intermediate-data ./layers
wam2layers download example-input-eiffel  # example cases, as now
```

`preprocessed_data_folder`, `filename_template` and `preprocess era5` keep working, with
a deprecation warning, so the change can go upstream later. `download-preprocessed`
goes: it is workflow 4.

## Alternatives I considered

- **A lazy xarray dataset as the joint** (`open_mfdataset`, and dask for on the fly).
  Nice for notebooks, but on the fly would need a dask graph over several lazy sources,
  which is slow and hard to debug. The model reads one time at a time, often
  backward; a function of time fits that exactly.
- **Classes for the formats** (`InputData.from_disk` as a classmethod). Possible, but
  each class would only hold one method that gives a function. Plain functions in a
  module `input_data` read the same way: `input_data.from_disk(folder)`.
- **The minimum**: only `Simulation(layers, config)` and `integrate` as a function,
  and the readers as they are. That gives workflows 1, 2 and 5, and the GUI. The
  `fetch`/`fix` split costs moving code in four readers. I'd still do it, because it
  removes the ARCO duplicate and makes UKESM a plugin, but the order below puts the
  minimum first, so we can stop there.

## Order

1. You review this.
2. `Simulation(layers, config)`: reading and writing go out, `run` gives output back,
   snapshots for stepping back. No change in results. Then the agent starts on B1 to
   B3, on this interface.
3. `input_data.from_disk` and `from_url` apart (now one `load_day`), interpolation
   separate from reading.
4. `integrate` on the fly, tested against preprocess-then-track with `assert_equal`.
5. `fetch` and `fix` for ERA5, ARCO and CMIP6, with UKESM as the test of the design.
6. `stored` and `to_disk`; `preprocess` becomes a loop; config keys and CLI as above.
7. Module moves, `solvers/`. After each step, the generated call graphs show the result.
8. Later, with a real UKESM reader: winds at the faces.

From the other items, I'd keep the examples page in an agent alongside, and move the
CMIP7 research and the scan for often-studied events to the next round.

## Questions for Peter

1. Is the line between `fetch` (where and how it is stored) and `fix` (what the
   numbers mean) where you want it?
2. "Input data" or "layered data" for the preprocessed format?
3. Can I change `Simulation` (step 2) before you have seen the call graphs of the data
   side? It is independent of them, and unblocks the GUI.
4. Where is your N-layer derivation of the vertical flux? Without it I can only write
   down the maths of the code, for you to compare.
5. Is this refactor meant to go upstream eventually? Then I keep the old config keys
   and CLI working (as above); otherwise it can be simpler.
6. Agree to move the CMIP7 research and the literature scan to the next round?
