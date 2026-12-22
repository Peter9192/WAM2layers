# Index

The first round of trailblazing, newest step first. Where each theme ends up in the plan
is decided after the second round (see `NEXT.md`).

| Step | Themes |
|---|---|
| 6, 22 December | three kinds of data, packages without cycles |
| 5, 21 December | `fetch` and `fix` per dataset, stores, new config, config form |
| 4, 21 December | negative humidity, vertical flux limit, layers from a moisture profile, MPDATA, CMIP7 |
| 3, 21 December | any number of layers, flux limiters, Rust or JAX |
| 2, 20 December | `State`, `Forcing`, `Grid`, face fluxes, splitting the timestep, list of clean PRs |
| 1, 20 December | bugs in v3 (CMIP, OPeNDAP, regions), rain half an hour off, speed |

# Findings of the sixth round: three kinds of data, 22 December 2026

All on branch `trailblaze`, pushed after each step. Nothing upstream was read or
changed. All tests pass (225), the results are the same (regression data untouched),
and the docs build without warnings. Design and decisions: `STRUCTURE.md`.

1. **Three kinds of data, as classes made by functions** (numpy style):
   `AtmosphereData`, `ForcingData`, `OutputData`, each made by `open_folder`,
   `open_url`, `download` (and `from_config`, `from_atmosphere`, `track`). Each gives
   its data with `at(time)`; `ForcingData.at` interpolates between input times, so
   `Interpolation` is gone. `crop` and `save` return forcing data again. A store opens
   without a config: it says how it was made.
2. **Datasets give levels, preprocessing makes layers.** `fix` gives the pressure at
   the top and bottom of each level; ERA5's negative humidity, the total column water
   and the latitude and longitude order moved into the datasets. `forcing/layers.py`
   (was `integrate_layers`, 120 lines) has no dataset left in it. Negative humidity is
   now only moved for ERA5 (and ARCO-ERA5), as you suggested; CMIP6 and UKESM don't
   need it in the tests, but nobody checked their data for it.
3. **Top level**: `atmosphere/`, `forcing/`, `output/`, `track/`, `analyse/`,
   `model/`, `stores.py`, `config/` and `cli/` (split per section and per command),
   `conventions/`, `utils/`. `workflows.py`, `download.py`, `output.py`,
   `simulation.py`, `tagging.py` are gone.
4. **The model**: `step` and `move` are one function again; `limit_fluxes` is
   `cap_outflow`, the cap in `calculate_fz` is `cap_vertical_flux`, the excess in a
   column is `fit_in_column`. Flux limiters keep their name, in `solvers/`.
5. **"How the code fits together"** starts with your picture, then a table of the
   functions per kind of data, a graph of 8 packages (no cycles), and one small call
   graph per operation. The call graph script had a bug that dropped imports after
   the first name on an import line; fixed.

Open: the config section is still `raw_data` (rename to `atmosphere_data` once the
names are settled); `architecture.dsl` is updated but still not validated.

# Findings of the fifth round: the big refactor, forcing data as code, a config form, 21 December 2026

All on branch `trailblaze`, pushed after each step. Nothing upstream was read or
changed. All tests pass (221), and the results are the same as before: the regression
data is unchanged. The docs build without warnings. Design: `REVIEW_NEXT.md`; what is
next: `NEXT.md`.

## In short
1. **Step 3, `fetch` and `fix` per dataset** (566c531): `wam2layers/datasets/` has
   `era5`, `arco_era5` (its own `fetch`, ERA5's `fix`), `cmip6` and `ukesm`. UKESM is
   the test of the design, and it fits: the round 4 adapter script became a module of
   two functions, with exactly the same result (30.9% of the tagged rain traced to
   evaporation, 65.4% still in the air). One thing the design had to learn: `fetch`
   gives the variables on their own grids, so staggered winds get their own coordinate
   names (`lon_u`, `lev_rho`), or xarray aligns them with the humidity and makes NaNs.
   Things that need several times (3-hourly CMIP fluxes to 6-hourly, the daily rain of
   UKESM) are in `fetch`; what the numbers mean is in `fix`.
2. **Step 4, stores and the new config** (981722e): the config has `raw_data`,
   `forcing_data` (source, store, overwrite, the forcing period, the layers) and
   `output_data`. Forcing data is composed from four small functions in
   `forcing/store.py`: `integrated`, `open_store`, `save`, `crop`. A store keeps the
   settings that made it in its attributes; another config is an error that names the
   differences (a warning with `strict_input_checks: false`). `save` writes whole days
   under a temporary name, so tracking with a store fills it as it goes, and a second
   run needs no raw data. `wam2layers preprocess config.yaml` is one command;
   `download-from-config` went (a store URL as source and a local store do the same).
   **A v3 config still loads**, with a warning: the example data on 4TU comes with a v3
   config, so the quickstart would otherwise break. That is also the start of a path
   from v3 to v4. `trailblaze/upgrade_config.py` rewrites files and keeps comments; all
   configs in the repository are converted.
3. **Step 6, module moves and `solvers/`** (b7dc86d): `datasets/`, `forcing/`
   (integrate, store, interpolation), `model/` (grid, state, step, vertical,
   `solvers/` with `SOLVERS`), `conventions/`, and `simulation.py`, `tagging.py`,
   `output.py`, `workflows.py` at the top. `move` no longer has an `if` on scheme
   names. The modules form layers without cycles: see the new module graph at the top
   of "How the code fits together". `docs/callgraph.py` now follows calls through
   tables (`DATASETS`, `SOLVERS`), so the graphs show the plugin structure.
4. **Forcing data as code** (`docs/userguide/forcing.md`): fetch, fix, integrate (two
   and four layers), forcing data as a function of time, a store, and the error for a
   store made with other settings. The page asserts what it explains (dp sums to the
   surface pressure, the layers hold all water vapour), so the build fails when that
   stops being true.
5. **A config form in the docs** (`docs/userguide/config_form.md`): about 250 lines of
   JavaScript, no libraries, drawn from `Config.model_json_schema()` that the page
   puts in at build time, so it follows the config without any step to remember. Help
   texts are the field docstrings (pydantic's `use_attribute_docstrings`), with a
   "more" link to the reference. Tried in Chromium: it flags wrong values per field,
   and WAM2layers reads the YAML it writes. Writing it found two bugs: the schema let
   dates without a time through (now a test checks that schema and config agree), and
   the docstring of `tracking_end_date` said "Start date". I chose this over
   react-jsonschema-form and JSON Forms: those need React and a bundle, and handle our
   types (a path or a bounding box, `"all"` or a list of levels) with clumsy
   drop-downs. Checks across settings (date order) are not in the schema; Pyodide
   could run the real `Config` in the browser, at about 10 MB.
6. **Structurizr** (your suggestion): `trailblaze/architecture.dsl` describes the new
   structure as a C4 model (context, containers, components), to paste into
   structurizr.com/dsl. Not validated: I wasn't allowed to pull the Structurizr Docker
   image. The call graphs show the structure from the code; this is the place for
   what code doesn't show (external systems, stores, front ends).

## Knowingly broken or left out
- `trailblaze/latitude_order.py` uses functions that are gone; `on_the_fly.py` was removed (`test_on_the_fly` replaces it)
  (they were broken before this round too).
- The preprocessing domain: the forcing period is in the config, a forcing domain is
  not; a store always gets the whole domain of the raw data (or of the source store).
- Copying a store from 4TU now goes through OPeNDAP, with retries; the old
  `download-from-config` used plain HTTP, which was more stable.
- `CLAUDE.md` (on `develop`) still describes the v3 layout.
- Zarr (step 5) not started, as planned.

# Findings of the fourth round: clean input, more schemes, architecture, 21 December 2026

All on branch `trailblaze`, pushed after each commit. Nothing upstream was read or
changed. All tests pass (196). Two layers give the same results as before, except where
noted. Plan: `trailblaze/NEXT.md`. Some work ran in parallel in agents (MPDATA, module
review, CMIP7, literature); I checked their results before committing them.

## In short
1. **Your comments on PR #26 are done** (step 0): outer faces explained and tested
   (`test_outer_faces`; it fails if the masks are removed), limiters stay a separate
   function (with the reason in its docstring), costs per limiter (Eiffel: upwind 35 s,
   limiters 45 to 48 s), the comma shape, and a section on numerical vs physical
   diffusion. **Your assumption needs a nuance:** at the grid sizes we use, numerical
   diffusion of upwind (about u dx / 2: 140 000 m2/s at 0.25 degrees, 5 000 m2/s at
   1 km) is 100 to 10 000 times the turbulent diffusivity that FLEXPART uses in the free
   troposphere (50 m2/s, Stohl et al. 2005). Turbulence only matters at tens of metres.
   What does get worse at high resolution are the two-layer assumptions and hourly input
   (Li et al. 2024 recommend resolution in time over space).
2. **Negative humidity is fixed** (step 1). ERA5 has it in 0.001% of the cells, mostly
   at model level 80. With one layer per model level it created 4.3% of the tracked
   moisture in four days; moving it to the level below in preprocessing (column total
   kept) brings that to 0.3%. Layers that end up exactly empty are now handled (0/0
   gave NaN). The input check names the layers with negative moisture. Documented in
   the preprocessing guide.
3. **A second, bigger cause of gains, found on the way: the vertical flux limit.** With
   ten layers that follow a moisture profile, 64% of the tracked moisture over two weeks
   came from layers that went negative over the Pyrenees, the Alps and central Spain.
   A diagnosis per term showed the vertical exchange took 1.2 times what the thin
   middle layers held: the limit was per interface, but a middle layer loses through
   both. Now it offers each side half (two layers unchanged). Gains: 0.04%.
4. **Near-dry spots below 700 hPa look like artefacts, but are too rare to smooth**
   (step 2): at most 0.015% of the cells per level, 40 to 60% of them single cells, up
   to 13 times more often over mountains than elsewhere, and they last one hour. Real fronts
   would be lines that last. My advice: no smoothing option. Your call.
5. **Layers from a moisture profile** (step 3) are cheaper than even pressure splits
   and converge much faster: ten of them are 4.7% away from one layer per model level
   (even splits: 12%). **Two layers are 21% away**, so the number of layers matters
   more than anything else we tried.
6. **MPDATA** (step 4) is an option, `advection_scheme: mpdata`, with the literature
   scan in the commit (PPM with the Lin-Rood split is the next candidate).
7. **Architecture** (step 6): after your comments, a proposal around one joint, the
   layer source, that handles all five ways to get data into a run:
   `trailblaze/ARCHITECTURE.md`, with `solvers/` as you suggested. Call graphs made from
   the code are on a new docs page (`docs/how_it_works.md`).
8. **Also done, at your request:** a CMIP7 feasibility study (`CMIP7.md`: UKESM1-3-LL
   has 6-hourly model levels to 2021, readable without login; go, but it is model
   weather), and a list of 99 papers that use WAM2layers (`PAPERS.md`).
9. **4TU:** OPeNDAP works again, and tracking straight from the global preprocessed data
   works (3 days in 68 s, no retries). But `wam2layers download` still fails: the
   catalog of the Eiffel and Volta examples lists 113 files that all give 404. That is
   on the 4TU side.

## Negative humidity and the vertical limit

ERA5 model levels in the Eiffel example, 1 to 7 July:

| level | q < 0 | q < 1e-6 | min |
|---|---|---|---|
| 80 | 0.02% | 0.08% | -1.6e-4 |
| 90 | 0.00% | 0.06% | -2.0e-4 |
| others | 0 | at most 0.04% | |

With one layer per model level (22 layers), 11 to 15 July, gains after four days:

| | gains |
|---|---|
| raw | 4.29% |
| negative moved down, s floored at 1e-6 (diagnosis copy) | 0.17% |
| the fix in preprocessing | 0.28% |

Why so few cells do so much harm: the tracking moves the tracked fraction
`s_track / s`. Where `s` is negative or almost 0, that fraction is huge, and moving it
creates moisture. Setting negative values to exactly 0 crashed the run (Courant number
0/0), hence the second commit: an empty layer has nothing tracked, a Courant number of
0, and nothing leaves it.

The vertical limit: with ten layers, per term, where tracked moisture went negative
during one day (11 to 10 July), summed over cells, kg/m2:

| layer | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|
| tracked at the start | 53 | 182 | 298 | 271 | 165 |
| horizontal transport | -5 | -19 | -35 | -32 | -22 |
| vertical exchange | -57 | -221 | -360 | -345 | -175 |

After the fix, nothing went negative in that day.

## Layers from a typical moisture profile

Boundaries where the mean moisture profile over the Eiffel domain and two weeks reaches
k/n from the surface: three layers [0.907, 0.769], five [0.948, 0.886, 0.804, 0.682],
ten [0.975, ..., 0.581]. So half the moisture is below 0.85 ps. Against even splits in
pressure. Eiffel, 14 days, all with the fixes above, upwind. The runs went seven at
once, so the times are rough. Scripts: `trailblaze/round4/` (`setup.sh` has the
boundaries, `compare.py` makes the table, `diagnose_gains.py` the per-term table).

| setup | e_track vs 2 layers | elsewhere vs 2 layers | elsewhere vs per level | gains | losses | calculating |
|---|---|---|---|---|---|---|
| 2 layers, as now | +0.0% | 0.0% | 20.8% | 0.00% | 0.00% | 40.9 s |
| even3 | -1.8% | 5.4% | 24.6% | 0.00% | 0.00% | 125.4 s |
| moist3 | +2.8% | 5.9% | 15.3% | 0.00% | 0.00% | 78.5 s |
| even5 | +1.5% | 3.5% | 18.3% | 0.00% | 0.00% | 214.4 s |
| moist5 | +6.7% | 11.8% | 10.0% | 0.00% | 0.00% | 147.8 s |
| even10 | +6.9% | 10.8% | 11.9% | 0.00% | 0.00% | 764.0 s |
| moist10 | +13.5% | 18.9% | 4.7% | 0.04% | 0.00% | 522.2 s |
| one per model level (22) | +15.0% | 20.8% | 0.0% | 0.00% | 0.00% | 1634.5 s |

- Moisture layers need fewer substeps: steps that needed more than 10 parts, three
  layers 0 vs 6, five 5 vs 90, ten 414 vs 886. Even splits make dry upper layers with
  strong wind. So they are cheaper (ten layers: 522 vs 764 s).
- **Moisture layers converge much faster** towards one layer per model level: five of
  them end up 10% elsewhere (even splits: 18%), ten 4.7% (even: 12%). Ten moisture
  layers are 3 times cheaper than one per model level, and 5% away from it.
- **Two layers, as now, put 21% of the tracked evaporation elsewhere** than one layer
  per model level, and 15% less in total. The per-level run is not the truth (1406
  timesteps needed more than 10 parts, so fluxes were reduced there), but it is the
  finest we have. After both fixes it has no gains (before: 0.8%).
- Not done: Courant numbers per layer as a map, and limiting how thin a layer may be.

## Open questions for you
1. Smoothing near-dry spots: I'd say no (point 4). Agree?
2. The architecture proposal: is this the direction? Then steps 1 and 2 (reading apart
   from interpolation, Simulation gets forcing and gives output) come first, and the
   control centre (step 5 of this round, not started) builds on them.
3. CMIP7: which target (a model extreme over the Eiffel region, a climatology, or a
   model with 3-hourly rain)?
4. The literature list: as a docs page, and which cases as new examples? The INSPIRE
   cases (Pakistan 2022) and Fohrmann et al. 2026 (the same July 2021 event, with ICON)
   look best.
5. 4TU: can you ask them about the 404s in the example datasets?

# Findings of the third round: more layers, and other schemes, 21 December 2026

All on branch `trailblaze`. Nothing upstream was read or changed. All tests pass (183).
With two layers, all results are bit for bit the same as before this round (six test
cases and Eiffel), unless an option below is set.

## In short
1. **The core works with any number of layers**, and it did not get more complicated.
   Every array with layers is [L, M, N] and L is never written in the code. The flux
   between layers lives on the L - 1 interfaces; `calculate_fz` is a cumulative sum from
   the bottom up. Only reading and writing know about `_lower` and `_upper`.
2. **More than about three layers needs a different face flux.** Thin upper layers have
   sharp contrasts in moisture, and the flux through a face is the average of the fluxes
   in the two cells. A dry cell next to a moist one then loses more than it holds: with
   ten layers the Courant number reached 770 (two layers: 1.2), and the run stalled on
   hundreds of substeps. The average wind at the face times the moisture upwind brings
   it back to 2.1, but only forward in time: backward, the cell that loses moisture is
   the other one, and the worst case becomes 863. So that is no solution; see the
   correction at the end of section 1.
3. **Other schemes are one setting**: `advection_scheme: upwind | minmod | van_leer | mc
   | superbee`. Only the value of the tracked fraction at each face changes, so nothing
   above `move` knows about it.
4. **The scheme matters more than the timestep.** On Eiffel, 4 to 5% of `e_track` ends up
   elsewhere with a limiter (the timestep: 0.2%), and the spread is 7% smaller.

## 1. Layers
- `core.py`: `surface` (rain and evaporation enter the bottom layer), `vertical_convergence`
  (the change of each layer from the fluxes between them, with zero flux at the surface
  and the top), a cumulative sum in `calculate_fz`, and a limit on fz per interface from
  the two layers next to it. 105 lines changed, +23, mostly docstrings.
- Excess tracked moisture now goes to all layers in the column that have room, in
  proportion to their room; the rest is lost. With two layers this is exactly the old
  swap. No loop over layers, and simpler than pushing it up and then down.
- `utils/layers.py` (45 lines): `from_two_layers` and `to_two_layers`. Files with two
  layers are converted per input time when they are read, and back when output is
  written, so the file formats and the CLI stay as they are. `Simulation.output` has a
  `layer` dimension (`s_track_restart`, `p_track`). The input checks have one entry for
  `s`, `fx` and `fy` instead of six, and run per input time.
- Preprocessing: `layer_boundaries: [0.9, 0.6]` (fractions of the surface pressure, from
  the bottom up) gives n + 1 layers and files with a `layer` dimension. Without it,
  nothing changes.
- First try: each level in the layer that holds its middle. Over mountains the levels
  then jump between layers, because their pressure is not a fixed fraction of the
  surface pressure, and thin layers were empty in some cells (s = 0: the run crashed).
  Now each level is split over the layers by its pressure range, so the layers change
  smoothly. With [0.8], two layers end up 0.6% elsewhere than with level 111.
- Found on the way: the interpolated fields of every substep stayed in memory until the
  next input hour; with many substeps, 5 GB. Fixed: only the last two times are kept.

| Eiffel, 14 days | e_track | elsewhere | effective cells | calculating | fz limited |
|---|---|---|---|---|---|
| 2 layers, as now | | | 6509 | 16 s | 0% |
| 2, `[0.8]` | -0.2% | 0.6% | 6498 | 16 s | 0% |
| 3, `[0.9, 0.6]` | +0.7% | 3.1% | 6562 | 34 s | 0.01% of cells |
| 5, `[0.95, 0.87, 0.73, 0.53]` | +4.0% | 9.6% | 6772 | 89 s | 0.01% |
| 10 | stalled, see 2 above | | | | |

- No convergence yet, and part of the change in 5 layers may be the face flux problem:
  5 layers split some steps into more than 30.
- Cost: mostly the extra substeps, not the layers themselves.
- The limit on fz hardly acts, so `kvf` is not a problem for thin layers yet. With only
  22 model levels in the Eiffel data, ten layers is about the most it can resolve.
- Correction, after your question: the worst Courant number for ten layers, forward and
  backward, with the face flux as now (average of the two cells) 770 and 441, and with
  the wind at the face times the moisture upwind 2.1 and 863. Two layers: 1.2 in all
  cases. The problem is a cell that holds little moisture in a thin layer, with a
  large flux through it: a conduit. Which side is upwind depends on the direction of
  tracking, so no choice of face flux from the layer totals fixes both directions.
- Open: the face flux (point 2), and then the experiment again with 10 layers. Then
  decide whether n layers is worth a PR, or stays a branch. The core changes are small
  and keep two layers identical, so the core part could go upstream either way.

## 2. Numerical schemes
Your questions, in short:
- **Upwind is the first member of the family.** It is Godunov's first-order scheme, and
  van Leer's series extended it to second order with limited slopes. In flux-limiter
  form, the face value is upwind + 1/2 phi(r) (1 - C) (downwind - upwind), where r
  compares the slope upwind with the one downwind. phi = 0 is upwind, phi = 1 is
  Lax-Wendroff, and minmod, van Leer, MC and superbee are TVD choices in between. In the
  code they differ by one line.
- **Upwind is first order**, with an error that acts as diffusion (u dx (1 - C) / 2).
- **Fourth order without a limiter doesn't exist in a useful form**: Godunov's theorem
  says that a linear scheme that makes no new extremes is at most first order. A higher
  order without limiter oscillates, which gives negative or more than total tracked
  moisture, and clipping turns that into gains and losses. Higher order is possible
  with a limiter (PPM, WENO): wider stencils, the same place in the code.
- **Conservation is never the problem**: in flux form, what leaves a cell enters the
  next, whatever the order. Boundedness is.
- **Suitable**: flux limiters (done), MPDATA (fits inside `horizontal_advection` too: an
  upwind pass, antidiffusive face fluxes from that result, a second upwind pass; about 25
  lines, not done yet). **Not suitable**: plain Lax-Wendroff (oscillates), semi-Lagrangian
  (not conservative, different structure), pseudo-compressible methods (for solving the
  flow itself; we get the flow from the data). Time and operator splitting are possible
  inside `move`, but need the total moisture between the sub-steps, which the data
  doesn't give; not worth it now.

Round trip, 24 hours there and back (as in `test_round_trip`), added variance in cells²:

| | upwind | minmod | van Leer | MC | superbee |
|---|---|---|---|---|---|
| smooth blob, wind east | 13.0 (theory 13.0) | 2.8 | 0.77 | 0.15 | -0.96 |
| sharp blob, wind east | 13.0 | 4.7 | 2.8 | 2.1 | 1.5 |
| sharp blob, diagonal | 9.7 | 3.7 | 2.4 | 1.9 | 1.6 |

- All conserve mass and make no new peaks (gains below 1e-15). Superbee makes a smooth
  blob narrower: it turns smooth slopes into steps, as it is known to do. MC looks like
  the best all-round choice; van Leer is a safe one.
- Cost: `move` takes twice as long (Eiffel: calculating 24 instead of 16 s, total 40
  instead of 31 s). Fine for comparing against; with JAX it would matter less.
- Eiffel, compared with upwind: van Leer 4.2%, MC 4.5% and superbee 5.1% of `e_track`
  ends up elsewhere; total `e_track` +0.8 to 1.0%; effective cells 6043, 6014, 5951
  (upwind 6509). Superbee gains 0.02%, the others 0.
- New test: `test_limiters_spread_less`, for each limiter: mass, position, no new
  extremes, and at most a third of the spread of upwind. It fails without the limiter,
  and with the wrong sign in y.

## 3. Rust
My advice: drop it from the plan. JAX was as fast, runs `core.py` unchanged, and needs no
second copy of the algorithm, nor packages for each platform. The one argument left is
the GPU: JAX only uses NVIDIA GPUs (Apple's Metal plugin is experimental), while Rust with
wgpu runs on any GPU and in a browser. That matters only for live animation on an
ordinary laptop, and the plan already says not to write the solver again for the GUI.

## 4. Also
- The input checks accepted evaporation down to -0.001; all sources put dew in the
  precipitation, so evaporation is never negative. Now it warns (your remark).
- The colour bar of the forward figure says `p_track` (it said only the units).

## 5. After your questions: cap, face fluxes, more layers
- **Cap on substeps** (`MAX_SUBSTEPS = 10`, 1ba65e2): beyond that, the flux limit takes
  over, and the log tells how often. A warning beyond 80° latitude. With the cap, ten
  layers finish in 7 minutes (two layers: 30 s); 575 of the 2520 timesteps needed more
  than 10 parts.
- **Face fluxes from preprocessing** (`face_fluxes: true`, 8902569): wind and moisture are
  averaged to the sides per model level, and then summed over the levels of a layer. The
  files hold `fx_east` and `fy_south`. With two layers the difference with the average of
  the layer fluxes is 0.1% (largest 1%); Eiffel: `e_track` -0.1%, 0.2% elsewhere. With
  ten layers it changes nothing either: the worst Courant numbers stay 775 forward and
  432 backward. So it is cleaner, but it is not the cure.
- **The cause is in the data, not in the face flux.** The worst cells (107 of 38841, all
  over Europe) are single cells at 700-900 hPa where ERA5 has almost no humidity (q =
  6e-8 at levels 95-100 above the Alps, 2e-4 just below), next to cells with 1000 times
  more. A layer of 0.0001 kg m-2 then has to pass on the flux of its neighbours. More
  layers means thinner layers, and more of these cells.
- **Ten layers vs two** on Eiffel: `e_track` +8%, 16% elsewhere, gains 0.13%. Three
  layers: +0.7%, 3%; five: +4%, 10%. The trend goes on, so the number of layers matters
  more than the scheme (5%) and the timestep (0.2%).
- **One layer per model level** (22 levels, 21 min): `e_track` +39%, but with gains of
  36%, so not to be trusted. ERA5 has slightly negative humidity on some model levels
  (layers down to -0.05 kg m-2); summed into wider layers, that cancels out. Tracking
  per level would first need a fix for negative values in preprocessing (e.g. move them
  to the level above, like the tracking does with excess moisture).
- **Splitting by direction** (4078148): the limiters first applied both directions at
  once, and a round blob in a diagonal wind came back stretched across the wind
  (covariance -1.24 cells², as upwind). Now they move east-west first, then north-south.
  Eiffel with mc: +1.0%, 4.8% elsewhere (before: +0.9%, 4.5%), 33 s instead of 24.
- **Independent solvers** (1aef1cf, your comment on 88ecc66): `horizontal_advection` is
  the original upwind code again; `limited_advection` holds the limiters.
- **Docs page** (6945b7a): a 2D movie of the blob with four schemes, and Eiffel with
  upwind and mc and the difference.

# Findings of the second round, 20 December 2026

All on branch `trailblaze`, on top of the first round (below). Nothing upstream was read
or changed. All tests pass (175), the docs build without warnings, and pre-commit passes.
Since the first round, `src/` has 350 lines less, with more features; since `develop`, 930
less.

## In short
1. **The solver has its final shape.** `core.step(state, forcing, tagging, grid, dt)` holds
   the whole algorithm, for both directions (dt < 0 is backward). `State`, `Forcing` and
   `Grid` are named tuples of numpy arrays. `Simulation.step` reads the forcing and calls
   `step`. Results are the same as before.
2. **One set of fluxes, no special cases at the boundary** (your idea). Every array has the
   size of the grid. `face_fluxes` gives the flux through the east and south side of each
   cell; `Grid.create` makes static masks of the open sides and of the boundary cells; all
   neighbours come from `np.roll`. Advection, the vertical flux, the Courant number and the
   flux limit use the same face fluxes. `stagger_x`, `stagger_y` and all padding are gone.
   The test cases give the same results: in the interior, the divergence of these face
   fluxes is exactly the centred difference that `calculate_fz` used (`np.gradient`).
3. **Stabilisation: split the timestep instead of reducing the wind.** This changes results,
   and makes them much better (table below). Near the poles, the flux limit still takes over.
4. **JAX runs `core.py` as it is**, with `jax.numpy` in place of numpy, on CPU and GPU, and
   agrees within 1e-7. Rust is about as fast, but needs a rewrite.

## 1. State, Forcing and one complete step
- `InputData` returns the `Forcing` between two times, and keeps only the two surrounding
  input times in memory. It replaces both LRU caches. Eiffel: 12 instead of 22 s, with
  identical results (before the stabilisation change).
- `Simulation.output` is now a property that turns the `State` into a dataset with the
  names of the output files, so the docs page and plotting still work.
- The stability warning is checked when output is written, not every step.
- Log files are named after the command (`wam2layers_track_...log`), because tracking and
  plotting now fit in one second and overwrote each other's log.

## 2. Profiling
Every run ends with one line, for preprocessing and for tracking:

    Time: reading 7.0 s, calculating 12.3 s, writing 0.6 s, other 2.9 s.
    Peak memory: 268 MB (at the start 138 MB; reading +60 MB, calculating +7 MB, ...)

The peak memory per part comes from the operating system (`ru_maxrss`, or `peak_wset` on
Windows), so it costs nothing and catches short peaks. What it showed:
- Preprocessing Eiffel spent 18 of 40 s writing, because of compression level 8. Level 1
  takes 7 s and the files are 2% larger. Changed.
- Preprocessing global data at 0.25 degrees (ARCO-ERA5, 37 levels) peaks at 4.8 GB, mostly
  in the vertical integration. 45 s per hour, of which 23 s reading from the cloud.
- Tracking Eiffel is now about one third reading. Global tracking is mostly calculating.

Where the time goes in more detail (cProfile, two days of Eiffel, 5.4 s):

| part | time | of which |
|---|---|---|
| `core.step` | 2.2 s | `move` 0.9, flux limit 0.45, `calculate_fz` 0.4, face fluxes and outflow 0.55 |
| forcing | 1.8 s | reading and decompressing 0.7, interpolating and stacking the rest |
| writing | 1.0 s | mostly netCDF encoding |

- Better data loading can save at most about a third for regional runs, and little for
  global runs, where calculating takes 80%. Interpolating each field once per time
  (committed) saves 0.3 s of the 1.8 s. The preprocessed files are chunked per hour, so
  nothing is decompressed twice. Reading the next day in a background thread would hide
  the remaining 0.7 s; not tried.
- The calculation has no single hot spot: it is many array operations on the whole grid.
  Fusing them is what JAX does (section 7).

## 3. Stabilisation
Global case: 11 hours of ARCO-ERA5 (31 August 2022), backward, 0.25 degrees, timestep 600
s. Three tagging regions. The table gives the part of `e_track` that ends up in another
place than with a timestep of 60 s.

| | Rhine | Arctic | Southern Ocean | Eiffel (14 days, 480 s) |
|---|---|---|---|---|
| current stabilisation | 1.0% | 3.4% | 12.4% | 2.3% |
| no stabilisation | 1.0% | unstable | unstable | |
| split steps, current limit | 0.25% | 0.15% | 0.34% | 0.9% |
| split steps, limit at 1 (now) | 0.25% | 0.15% | 0.18% | 0.20% |

- At 600 s, 16% of the global cells have a Courant number above 1: 3 to 16% at
  mid-latitudes (jets), and up to 80 near the poles. Without a fix, global runs blow up.
- The current limit reduces the wind in 40% of the cells; it is far too strict.
- Now: where the Courant number (what leaves a cell through all sides, divided by what it
  holds) exceeds 1, the timestep is split into enough parts. Between 80S and 80N that took
  3 parts here; Eiffel splits 1153 of 2520 steps in two. Beyond 80 degrees the cells are too
  narrow, and the limit takes over; it now only reduces the fluxes out of a cell that would
  lose more than it holds (it was half).
- It costs time: Eiffel 23 instead of 12 s. The global case took twice as long, not three
  times, because reading takes the same time.
- I found and fixed a mistake of my own on the way: the Courant number looked at the
  outflow forward in time, also when tracking backward.

### The timestep, after your questions
- **"Closer to 60 s" is not "more accurate".** Shorter steps cause more numerical
  diffusion (upwind: about u dx (1 - C) / 2), so the 60 s run is the most diffusive of
  all. The table above shows that splitting removes the instability and the wrong
  transport of the old limit, not that it is closer to the truth.
- **The number of substeps is now an upper bound for the whole step**, from the fluxes and
  the moisture at its start and end (they change linearly between input times). Without
  splitting, `fixed_timestep: true` gives the old behaviour, with a warning that says to
  use a shorter timestep.
- **Starting from whole hours gains nothing.** One step for the whole domain is set by the
  fastest wind: in 54 of 56 samples the upper-layer jet between 42 and 58N, not the narrow
  cells near the poles. Everywhere else the step is far below the limit. After splitting,
  the median Courant number is 0.15 whether the timestep is 480 or 3600 s, and the spread
  of `e_track` differs by 0.2%:

| Eiffel, 14 days | steps | e_track elsewhere than at 60 s | effective cells |
|---|---|---|---|
| fixed 60 s | 20160 | | 6514 |
| fixed 480 s | 2520 | 0.32% | 6503 |
| split, at most 480 s | 3867 | 0.18% | 6509 |
| split, at most 900 s | 3170 | 0.24% | 6508 |
| split, at most 1800 s | 3179 | 0.24% | 6507 |
| split, at most 3600 s | 3853 | 0.20% | 6508 |
| fixed 3600 s | 336 | 1340%, gains 275% | |

  (effective cells: (sum e)^2 / sum e^2, weighted by area; more is more spread.)
- So most numerical diffusion comes from the grid (u dx / 2), not from the timestep. Less
  diffusion needs a better scheme (e.g. a second-order limiter scheme), not a better
  timestep. A different step per region or per layer would mostly save time.
- A fixed timestep that is far too long still blows up: the limit keeps the outflow of a
  cell below what it holds, but not the inflow, so cells overflow into `gains`. The log
  warns, and the output says so (gains 275%).
- Your point about other grids stands: on an equal-area grid (healpix), or a rotated one,
  the cell size no longer sets the step, and with face fluxes the stencils only need
  other neighbours and masks.

## 4. Sturdier tests
- New unit tests for the limit on the vertical flux and for moving excess moisture to the
  other layer. Each fails when that part of the code is removed.
- I broke the code on purpose in 15 ways. Every one is now caught by at least one test.
  The regression tests still miss 5 (no stabilisation, the limit on the vertical flux,
  excess not moved, excess not limited, negative values kept); each of these has a unit
  test.
- A coarse version of Eiffel (1 degree, 3 days, 4.5 MB) misses exactly the same 5, because
  nothing comes near the limits. So it adds nothing to CI. Not done.
- New tests: a split timestep equals three small ones; the Courant number for uniform wind;
  the input checks; dates in another calendar; loading a config writes nothing; regions on
  regional and global grids; periodic advection; the animation.

## 5. Input checks, config and regions
- **Input checks** (`checks.py`, 72 lines): one table with the usual range per variable,
  and one function that reports everything in one message. A wrong structure (missing
  variables, coordinates in the wrong order or with unequal steps, missing values) stops the
  model; `strict_input_checks: false` turns that into a warning. Unusual values only warn.
  Runs once per day when tracking (0.1 s for Eiffel, 1.4 s for a global day) and after each
  preprocessed time. No false alarms on Eiffel and global ERA5.
- **Config:** one `Date` type reads and writes itself, so `convert_dates` and the lists of
  dates in `to_string` are gone. Dates can now be set as text after loading. Folders are
  made when something is written, not when the config is loaded.
- **Regions:** `region_mask(region, grid)` (one function, 40 lines) makes the mask from a
  shapely shape, a shapefile (all shapes in it) or regions from regionmask. It uses
  regionmask's fractional masks, which sample 10 by 10 points per cell, so values at the
  edge are accurate to 0.1; it agrees with the old shapefile mask within 0.03 per cell and
  is 4.5 times faster. It replaces `shapefile_mask.py` and `tagging_region.py` (650 lines),
  and the three notebooks become one docs page with a shapefile, an AR6 region, a circle
  and a moving region. `pyshp` is no longer needed.

## 6. Movie and GUI
- `wam2layers animate config.yaml [--every 1h] [--output movie.gif]`: runs the simulation
  without writing output, and saves a GIF (Pillow, no ffmpeg). The Rhine example takes 8 s
  for 69 frames.
- `trailblaze/gui.py`: a server from the standard library and one page with play, step
  and a map. Each request takes a few steps and returns the tracked moisture as a PNG, so
  it works through an SSH tunnel, without new dependencies. Tested with curl; I couldn't
  open a browser here. No coastlines yet. Replaced by `trailblaze/control_centre`.

## 7. Faster solver
| 11 global hours, 0.25 degrees | total | of which calculating |
|---|---|---|
| numpy | 33 s | 27 s |
| JAX, CPU | 16 s (5 s compiling) | about 4 s |
| JAX, GPU (laptop, 4 GB) | 12 s (5 s compiling) | about 3 s |

- For Eiffel the grid is small: calculating takes 11 s with numpy, 4.5 s with JAX on the
  CPU, and 7 s on the GPU, where copying the data costs more than it saves.
- JAX runs the step asynchronously, so its times per part are approximate.
- JAX on the CPU uses 2.7 instead of 1 GB for the global case. JAX must not reserve the
  GPU memory up front on a 4 GB GPU (`XLA_PYTHON_CLIENT_PREALLOCATE=false`).
- Rust (`trailblaze/rust_move`, 140 lines, no dependencies): `move` for one global step
  takes 31 ms on one thread and 10 ms on 4 to 8, against 76 ms with numpy; it agrees within
  3e-10. It was written before the new layout, which would make it simpler. It only covers
  `move`, and still needs packages for all platforms.
- My advice: JAX as an optional backend, later. It needs no second copy of the algorithm.
  Rust only if JAX turns out to be a problem.

## Where we want to go
**Structure** (the four boundaries in the plan):
- Reader: `preprocessing/era5.py`, `cmip.py`, `arco.py` give standard variables.
- Integration: `integrate_two_layers(input_data, attrs, config)` gives the two layers;
  `preprocess` only loops, measures and writes.
- Solver: `core.py`, about 370 lines: `Grid`, `State`, `Forcing`, the stencils on face
  fluxes, `calculate_fz`, `limit_fluxes`, `courant_number`, `step` and `move`. Numpy only;
  runs in JAX unchanged.
- Simulation: `simulation.py` (160 lines) and `InputData` in `io.py`: time, substeps,
  tagging, output, logging. The CLI, `animate` and the GUI only talk to `Simulation`.

**Clean PRs, in this order** (each identical results unless it says otherwise):
1. CMIP fixes, with the CMIP test (changes CMIP results; first round).
2. Packaging (deadline 18 February; first round).
3. Bug fixes from the first round, one commit each.
4. Regions: `region_mask`, the docs page, and removing `tagging_region.py`, the notebooks
   and `shapefile_mask.py`. Includes the fix for two regions.
5. Config, all in one: `~`, `levels`, unknown settings, `Date`, folders when writing.
6. Input checks (#384).
7. Log file names, and the time and memory report. Compression level 1.
8. One step for both directions (first round).
9. `Simulation` instead of `run_experiment`.
10. `State`, `Forcing`, `Grid` and `InputData`, with the whole algorithm in `core.step`.
11. Face fluxes and masks.
12. New unit tests (could go earlier, they pass on the old code too).
13. Split timesteps (changes results; release note).
14. Rain half an hour off, #360 (changes results; first round).
15. `wam2layers animate`.
Later: the GUI as an add-on, JAX as an optional backend, zarr (v4).

## Decisions for Peter
- **Substeps**: the cells beyond 80 degrees are left to the limit, and that number is
  fixed in the code. Alternatives: a maximum number of substeps, or a setting.
- **Stability warning**: it now only fires near the poles in global runs, but then at every
  output. Keep the debug file, or only log it?
- Removing `tagging_region.py` and the notebooks changes what users can import. Fine, or
  keep the old functions for a release with a deprecation warning?
- Shapefiles now use all shapes (was: only the first), with cell fractions accurate to 0.1.
- The name `strict_input_checks`, and the usual ranges in `checks.py`.
- The log file records debug messages of all packages (e.g. matplotlib, Pillow): 550 kB
  for a movie. Limit the file to our own messages?

---

# Findings of the trailblazing session, 20 December 2026

Everything is on the local branch `trailblaze`, which starts at `develop`. Nothing was
pushed, and nothing upstream was read or changed. All tests pass on Python 3.12 and 3.15.
This branch is for learning: take commits from it, but don't merge it as a whole.

## New problems, not in the plan yet
1. **CMIP: moisture moves in the wrong north-south direction.** CMIP6 files run from south
   to north, our solver assumes north to south, and nothing turns them around. The model
   doesn't give an error. On the Rhine case with reversed latitude, the
   correlation of `e_track` with the right answer is 0.85 after one day
   (`latitude_order.py`). Confirmed with artificial files, not with real CMIP files.
2. **OPeNDAP can return random numbers without an error.** If a response is cut off, the
   netCDF library only prints a line, and the model continues. This may explain strange
   errors in #506, and perhaps the corrupt days (#515), but I couldn't test against 4TU.
3. `mask_with_regionmask` with two regions gives a mask of 0.5 instead of 1 (with three
   0.33), so too little moisture is tagged.
4. `wam2layers visualize input` always stops with an error.
5. Gained moisture has the wrong sign in the closure in the log.
6. In CMIP, the setting `levels` is ignored. Not fixed.
7. `cmocean` uses something that matplotlib removes in version 3.13. Not fixed.
8. Our files store time as 64-bit integers, which OPeNDAP 2 doesn't support.

## What was done per theme
- **Packaging:** done; builds without warnings. `seaborn` and `distributed` are never
  imported, and could go as well.
- **Docs:** the documented build command now succeeds (it had 57 warnings). All to-dos are
  done, except the 4TU download.
- **Known bugs:** confirmed and fixed, with tests that fail without the fix (except for
  the deprecated xarray calls, which have no test of their own).
  Not done: #310 and #495, because I didn't look at upstream issues. On a grid of 1 by 2
  degrees, cells were a factor 2 too large. Dew in CMIP was indeed subtracted from rain.
- **Rain half an hour off (#360):** measured with `rain_half_hour.py`, not fixed. For
  hourly data, `e_track` changes by 0.2% and 0.5% of it moves. For 6-hourly data, as CMIP,
  the shift is 3 hours: 5% and 2.3%. The fix is small: use the total of the period we are
  in, instead of interpolating. It works for both, because both label the end of a period.
- **OPeNDAP:** one read per day takes 12 requests instead of 400, and 5 s instead of 36 s
  on a local server. I also ran it 7 times with a server that cuts off 2 to 3% of the
  responses: 5 runs were right, 1 stopped with an error (I added a check for that, after
  which it worked), and in 1 run damaged data went unnoticed (difference of 0.01%).
- **One simulation object:** works. One `step` for both directions, plain arrays in and
  out, and one small class. Results are equal within 4e-7 (rounding), also for Eiffel.
  `src/` has about 580 lines less. Percentages after a restart are right. There is a docs
  page that steps through a simulation.
- **Pluggable input:** CMIP has a test. Calculating and writing are separate, and tracking
  without preprocessing first works in a script of 50 lines. ARCO works with real data.
  Not tried: CMIP7 and NextGEMS, as I have no data.
- **Faster solver:** Eiffel went from 89 to 26 s, only by reading data once per day and by
  removing xarray from the calculations. Numba makes `step` 3 times faster (7 times with 8
  threads), but `step` is only about 15% of the time for Eiffel, and half for global data.
- **Numerical diffusion in the log:** possible, and cheap. The estimate for Eiffel is 240
  km, where the sources are spread over 1220 km. My check was not conclusive: the right
  order of magnitude for other timesteps, but 4 times too high for a coarser grid.
- **Plots:** `plot_map` accepts any field and returns the axes. To do: the colour bar of
  the input still shows the unit of the flux.
- **Zarr:** appending works, also backward, and the store can be read during the run. But
  time then decreases, and there are many small files (106 instead of 4).

## Roadblocks
- 4TU still refuses connections, so the example downloads and OPeNDAP can't be tested.
- No real CMIP or NextGEMS data here.
- We can't fully detect damaged OPeNDAP data. Options: download everything twice and
  compare, or advise `download-from-config` first. I would do the latter.
- Several commits build on each other, especially after "Use the same calculation for
  forward and backward tracking". The bug fixes before it can be taken one by one.

## Suggested updates to the plan
1. **Put the CMIP fixes first** (direction, dew and cell area, with the CMIP test), in one
   release. Check the direction with a real file, then warn people who used CMIP.
2. Then Packaging, because of the deadline of 18 February.
3. Then the region masks, `visualize input`, and the smaller bugs.
4. Change "Reliable OPeNDAP": one read per day plus the check, and recommend downloading
   first. It no longer depends on 4TU, except for a last test.
5. "One simulation object" is feasible as four PRs: `step`, `Simulation`, plain arrays, and
   the log. It removes `run_experiment`, which our docs mentioned; decide if that is fine
   in v3.x or needs a short deprecation.
6. Fix #360 together with CMIP: for hourly data it hardly matters, for 6-hourly it does.
7. Move "Faster solver" to "Later". Reading and interpolating data is the larger part.
8. Keep the diffusion estimate out of the log until it has a better check.
9. Add: replace `cmocean` or wait for a new version; remove `seaborn` and `distributed`;
   `levels` in CMIP.

## Decisions for Peter
- May wrong latitude in existing files stop the model, as it does now, or only warn?
- May typos in the config give an error in v4? Now it is a warning.
- Is it fine to delete `analysis/checks.py` (#384)? It is a separate commit.
