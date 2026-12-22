# Next: wrap up the trailblazing (see `WRAPUP.md`)

Peter decided on 22 December 2026 to stop trailblazing after round 6. The next
session follows `WRAPUP.md`: a new `PLAN.md` from `main` (v3.x, then v4), and this
page rewritten as the closing page.

# Before: Peter reviews round 6 (three kinds of data), then Zarr

Round 6 (22 December 2026) implemented `STRUCTURE.md`; see the top of `FINDINGS.md`.
Start with "How the code fits together" in the docs, and `STRUCTURE.md` for the
decisions. Open: the names (`raw_data` in the config vs `AtmosphereData`), then Zarr
(step 5 of `REVIEW_NEXT.md`). Everything below is from before round 6.

# Before: Peter reviews `STRUCTURE.md`, then implement it

Saved on 21 December 2026, after round 5 (see the top of `FINDINGS.md`). Steps 3, 4
and 6 of `REVIEW_NEXT.md` are done, with the forcing data page and the config form.

1. **Peter reviews the structure**: the module graph and call graphs on "How the code
   fits together" (build the docs, or the Read the Docs preview of PR #26),
   `trailblaze/architecture.dsl` in the Structurizr playground, and the config form
   ("Write a config file" in the user guide). Read his commit comments first
   (`gh api repos/Peter9192/WAM2layers/comments`).
2. **Open questions** in `REVIEW_NEXT.md`: 1 (`source: raw_data` as a keyword) and 4
   (the exact limit per side on the vertical flux).
3. **Step 5, Zarr**: the experiment with sharding and region writes, then Zarr for
   stores and output. `forcing/store.py` is the one place that reads and writes
   stores, and `output.py` the output.
4. **Smaller things left from this round**: a forcing domain for `preprocess` (a store
   now always gets the whole domain); copying a store from 4TU over plain HTTP again;
   the config form could load an existing file, and check across settings; validate
   `architecture.dsl` (Structurizr CLI, needs Peter's OK for Docker); update the
   architecture section of `CLAUDE.md` once the structure is settled.
5. **BMI** (`REVIEW_NEXT.md`): a thin `Wam2layersBmi` around `Simulation`, after the
   data side is done.

## Earlier: the big refactor, fast (done in round 5)

Saved on 21 December 2026. Peter's instructions, in his words where possible:

- **Start the big refactor now, and go fast.** "I want that in fast now, because I want
  to reassess the call graphs in the docs and the overall code structure." We're still
  trailblazing: try things out, even if stuff breaks. Version control lets us roll
  back, and anything worth keeping gets redone properly from `main` later.
- The design is `REVIEW_NEXT.md` (Peter answered its questions 2 and 3; 1 and 4 are
  still open, don't wait for them). Steps 1 and 2 of its order are done
  (`Simulation(forcing_data, config)`, `workflows.track`, integration on the fly).
  Continue with 3 (`fetch`/`fix` per dataset: ERA5, ARCO-ERA5, CMIP6, UKESM as the
  test), 4 (`open_store`/`save`, self-documenting stores, new config and CLI) and 6
  (module moves, `solvers/`). Breaking the config and CLI is allowed. Leave 5 (Zarr)
  until the structure stands, unless it simplifies things.
- Regenerate the call graphs in the docs after each step, so Peter can judge the
  structure. Keep the tests passing, or mark what is knowingly broken.
- **Documentation as code, and the other way around.** `docs/userguide/simulation.md`
  explains the model by stepping a `Simulation`. Do the same for the forcing data: a
  page that builds forcing data step by step (fetch, fix, integrate, a look at the
  layers), so the code and its explanation are the same thing.
- **A web form for config files, in the docs.** Peter really likes this: validators,
  help messages, links to the longer explanations elsewhere in the docs. It must
  regenerate automatically when the config changes. `Config.model_json_schema()`
  already works; for the classmodel, jsonschema2ts and similar were not ideal. Look
  for what exists around pydantic now (JSON Schema form renderers such as
  react-jsonschema-form or JSON Forms, a Sphinx extension, or a small custom page fed
  by the schema at docs build time). Do this after the new config of step 4, so the
  form shows the new config. A quick prototype is fine; check it with Peter.
- The control centre ideas stay in `control_centre/README.md` ("Ideas for later").

## Earlier: round 5 plan (largely superseded by REVIEW_NEXT.md)

### Round 5 plan: architecture refactor and control centre in parallel

Saved on 21 December 2026, after round 4 (see FINDINGS.md, section 4, and Peter's
comments on its commits). Nothing started yet. Everything is on branch `trailblaze`
(draft PR #26). The control centre (round 4, step 5) was not started in round 4.

## How to run it
- Two tracks in parallel: the architecture in the main session on `trailblaze`, and the
  control centre in an agent working in a worktree on branch `trailblaze-gui`, started
  from `trailblaze`.
- The control centre only uses the `Simulation` interface that track A defines first
  (step A3): step, snapshots of the state, output. Merge it into `trailblaze` per step,
  and test the two merged together.
- Read Peter's commit comments between steps
  (`gh api repos/Peter9192/WAM2layers/comments`), and verify agents' results (claims,
  references, diffs, a deliberate test failure) before committing.
- Run `uv run pre-commit run --all-files` before pushing: pre-commit pins its own ruff.

## Track A: architecture (rewrite ARCHITECTURE.md first, then code)
Peter's comments on `ARCHITECTURE.md` (round 4): `Integrated(raw)` is unclear; origin
(ERA5, UKESM), location (MARS, ARCO, ESGF, 4TU, a USB stick) and format (raw,
preprocessed, output) are mixed up; the store and the `source:` setting are too
complicated; `--keep` is vague; he likes the UKESM fetch and adapter scripts for their
simplicity.

A1. Data model, following his suggestion: three formats, `RawData`, `InputData` (layered,
    preprocessed) and `OutputData`, each with `from_disk` and `from_url`. Keep origin,
    location and format apart; no "source" or "preprocessed" values that mix them.
A2. Support for a dataset means writing a `fetch` and a `fix` step, as in
    `trailblaze/cmip7/fetch.py` and `ukesm_adapter.py`, so that the default integrator
    can use it. A plugin of two functions, not a class hierarchy. Check that ERA5 files,
    ARCO-ERA5, CMIP6 and the UKESM adapter all fit.
A3. The integrator turns `RawData` into `InputData` with the layer settings (n layers,
    boundaries from a moisture profile, see round 4). Fluxes may already be at the
    faces, and then they stay there (C-grid winds such as UKESM, the `face_fluxes`
    setting). No conversion to midpoints and back.
A4. Storing intermediate data: `--store-intermediate-data`, with naming that includes
    origin and settings. Simpler than in the first proposal.
A5. Call graphs of the proposed design (from a skeleton with stubs, using
    `docs/callgraph.py`, or written by hand), next to the current ones in
    `docs/how_it_works.md`, to judge whether it makes sense. Show them to Peter before
    coding.
A6. Then code it in small steps, without changing results: reading apart from
    interpolation (`InputData` and a forcing provider); `Simulation` takes its data in
    and gives its output back (this is the interface for track B); on-the-fly
    integration, tested against preprocess-then-track; `solvers/`; moving modules.

## Track B: control centre (agent, worktree `trailblaze-gui`)
B1. Read upstream PR #201 ("Movies", closed): how the README movie shows tracked
    moisture appearing where it came from.
B2. Backend: a live `Simulation` with play, pause, step, step back (snapshots of
    `State`) and reset/restart. Only what makes `Simulation` and `State` cleaner.
B3. Frontend: a real map (MapLibre), the whole tagging region, tracked moisture on top,
    and the input fields per layer and time (s, fluxes, precip, evap). Later: three.js
    for a 3D view of the layers.
B4. Show the config, and let safe settings be changed (scheme, timestep, kvf) before a
    restart. Stop where it would need complicated machinery. Replaces
    `trailblaze/gui.py`.

## Also this round
- Vertical flux: Peter once worked out the algorithm for the vertical flux, like section
  4.1 of the WAM2layers v3 paper (GMD 18, 4335, 2025,
  https://gmd.copernicus.org/articles/18/4335/2025/), for N layers. Check the n-layer
  `calculate_fz` against it, and write down the maths (with the round 4 limit fix).
- Examples page from `PAPERS.md` in the docs: highlights first, the full list as an
  appendix. Short walkthroughs in three groups: extreme events, climatologies (e.g. the
  Amazon), recycling (e.g. the Tibetan Plateau). Start with the INSPIRE cases (Peter's
  group contributed). Scan the wider moisture tracking literature for often-studied
  events. Each walkthrough: description, how to reproduce, main results.
- CMIP7 follow-up (Peter's comments on `CMIP7.md`): which experiments have hourly data,
  and at what grid resolution; literature on extremes in CMIP data; a climatology as the
  main use. Leave out asking CEDA. Peter sees CMIP7 support as substance for a new
  major release, and maybe a publication.
- For a future release: the impact of fixed bugs on published studies (`PAPERS.md`).

## Order
A1 to A5 first (proposal and call graphs, for Peter to comment on); start B1 and B2 in
parallel. Then A6 step by step, with B3 and B4 on top of the new `Simulation`
interface. The other items fit in while agents run. At the end, write the findings at
the top of FINDINGS.md, update PLAN.md and the memory notes.

## Local setup
- `config-eiffel-local.yaml` (repo root, git-excluded) points to
  /home/peter/wam2layers/example-input-eiffel.
- Scripts of round 4 are in `trailblaze/round4/`; scratchpad runs may be gone.
- The MPDATA agent's worktree in `.claude/worktrees/` can be removed: its commits are on
  `trailblaze`.
