# Round 5 plan: architecture refactor and control centre in parallel

**Under review:** `REVIEW_NEXT.md` proposes changes to this plan. Wait for Peter's answers
before starting.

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
