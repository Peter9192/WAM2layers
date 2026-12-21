# Round 4 plan: clean input, state-of-the-art schemes, a control centre, module structure

Saved on 21 December 2026, after round 3 (see FINDINGS.md, section 5). Nothing started yet. Everything is on branch `trailblaze` (draft PR #26).

## 0. Peter's comments on PR #26 (first, small)
- Limiters: you've withdrawn your comment on 88ecc66. Decide whether `limited_advection` stays separate or merges back into `horizontal_advection` with upwind as the default.
- Edge of the domain (core.py:356): explain in the `face_fluxes` docstring what happens at the outer faces (closed, so M-1 and N-1 interior faces), and test it.
- Docs, costs (numerical_schemes.md:306): say which scheme each time is compared with. All limiters take about the same time, about twice upwind.
- Docs, Eiffel figure (line 236): describe the typical comma shape, first towards the east and then towards the south-west.
- Docs (line 316): WAM2layers assumes all relevant transport is advection, and that breaks down at higher resolution, where turbulent diffusion matters. Add rules of thumb for numerical vs turbulent diffusion per grid size, with references.

## 1. Negative and near-empty humidity in the input
- Measure how often ERA5 has q < 0 or almost 0 per model level, and where (Eiffel model levels, and pressure levels too).
- Fix in preprocessing: per column, move negative q to a neighbouring level, keeping the column total. Log how much was moved.
- Add an input check that warns about negative s per layer. Document the fix in the preprocessing docs, with a why-comment in the code.
- Rerun one layer per model level: the gains (now 36%) should drop to almost 0.

## 2. Gradients in near-dry layers
- First check whether the dry spots are artefacts (isolated cells, steep orography) or real (fronts, lines). Fronts must stay sharp.
- Only if they're artefacts: an optional, logged and capped smoothing, e.g. a minimum per layer relative to its neighbours, keeping the column total.
- Compare with limiting how thin a layer may be.

## 3. Layers from a typical moisture profile
- Boundaries that give each layer an equal share of a climatological moisture profile. Test with 3, 5 and 10 layers against even pressure splits: e_track, Courant numbers, time.

## 4. Schemes beyond the book (Cushman-Roisin & Beckers)
- MPDATA (Smolarkiewicz): an upwind step plus an anti-diffusive corrective step, as its own option.
- A short literature scan of current tracking and chemistry-transport models: PPM and Lin-Rood (FV3), semi-Lagrangian, WENO. Pick one or two that fit inside `move`.
- Same physics tests as the limiters, and add them to the docs page.

## 5. A control centre in the browser (replaces trailblaze/gui.py)
- Look at upstream PR #201 ("Movies", closed): how the README movie makes tracked moisture show up where it came from.
- The backend keeps a live Simulation: play, pause, step forward, step back (snapshots of the state), reset/restart.
- Real background map (MapLibre or Cesium), the whole tagging region, fields on top. Later: three.js for a 3D cloud of moisture with layers.
- Also show the input data: s, fluxes, precip, evap per layer and time.
- Inspect the config, and change safe settings (scheme, timestep, kvf), then restart.
- Keep only what makes Simulation and State cleaner (snapshots, reset). Stop where it needs complicated machinery.

## 6. Module structure: are the boundaries right?
Current state: cli, config, checks, download, download_preprocessed and example_cases sit at the top level. There are also preprocessing/, tracking/, analysis/, reference/ and utils/.
- Knowledge of the preprocessed file format is spread over five modules: utils/layers.py, reference/variables.py, checks.py, preprocessing/input_validation.py and tracking/io.py. Idea: one shared module for the format (names, attributes, layers, checks), used by both stages.
- checks.py (preprocessed data) and input_validation.py (raw input) are both data contracts. Should they sit together or next to their stage?
- download.py, download_preprocessed.py and example_cases.py could form one `data` or `examples` package, or move out of the core package.
- cli.py and config.py: probably fine at the top level as shared entry points; packages only if they grow.
- preprocessing/shared.py mixes the pipeline (dates, dispatch, writing) with the physics (slabs, integrate_layers). Split it? Also check whether xarray_append.py and utils.py still earn their place.
- tracking/core.py (numerics) vs io.py (reading, interpolation, writing): is InputData io or forcing? Should output writing be shared?
- utils/profiling.py mixes profiling and progress reporting.
- Write down a proposed layout with reasons, judged by fewer cross-imports and clearer boundaries. Only move code where that helps, as small renames with no behaviour change.

## Order
0, then 1 (it unblocks per-level tracking), then 6 (cheaper before the GUI grows), then 3 and 2, then 4, then 5. At the end, write findings and update PLAN.md.

## Local setup
- config-eiffel-local.yaml (repo root, git-excluded) points to /home/peter/wam2layers/example-input-eiffel.
- Scratchpad runs may be gone in a fresh session. Rerun with the scripts in trailblaze/ when needed.
