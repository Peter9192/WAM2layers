# Wrap-up of the trailblazing: instructions for the next session

**On hold** (22 December 2026): first a second round, see `NEXT.md`. Use these instructions
after that, with `COMPARISON.md` as an extra source.

Written on 22 December 2026, after round 6. Trailblazing stops here. The next session
turns what we learned into a plan that starts from `main`. It writes no new code.

## What to produce

1. **`PLAN.md` (on `develop`), rewritten.** It starts from `main` as it is upstream
   and reaches the state of `trailblaze` in logical steps, each one a small PR. It
   has two parts:
   - **v3.x, ending in a last minor release.** Bug fixes, and everything that doesn't
     break users. Prepare v3 for v4, so that the breaking step is as small as
     possible (as Python did with the free-threaded build: first optional, then the
     default). For example:
     - add the new functions (`forcing.open_folder` etc.) next to the old ones, and
       turn the old ones into thin wrappers that give a `FutureWarning`;
     - read both config layouts, with `upgrade_v3` and a warning;
     - make the new store settings attribute optional when reading;
     - give each deprecation a message that tells what to use instead.
   - **v4.0.** Only what really has to break: the new config layout, the new file
     formats (Zarr), the removal of the deprecated names, and the package layout as
     far as it is public API.

   For each step, say what it changes for users, whether results change, which
   trailblaze commit or `FINDINGS.md` section it comes from, and what it needs
   first. Keep the code style rules and "How we work" from the current `PLAN.md`,
   updated where we learned better (e.g. "no classes" became the numpy style).
2. **`trailblaze/NEXT.md`, final.** Rewrite it as a closing page: what trailblazing
   produced, where each idea went in the new plan, what was dropped and why, and
   what stays open. Drop the old "Before:" sections; they are in git.
3. **`trailblaze/FINDINGS.md`:** the main source for the plan. Don't rewrite it, but
   add a short index at the top (round, theme, and where it ended up in the plan).
4. **`CLAUDE.md`:** update the architecture section to the target structure, and
   say that `PLAN.md` is the plan from `main`.
5. **Memory notes:** `trailblaze-branch.md` and `improvement-plan.md`.

## Sources

- `trailblaze/`: `FINDINGS.md` (rounds 1 to 6), `STRUCTURE.md` (decisions of
  round 6), `REVIEW_NEXT.md`, `ARCHITECTURE.md`, `MODULES.md`, `EVENTS.md`,
  `CMIP7.md`, `PAPERS.md`, and the experiment scripts.
- `git log main..trailblaze` and `git log main..develop`.
- Peter's comments on commits: `gh api repos/Peter9192/WAM2layers/comments`.
- Upstream: the status of #542 to #548 (`gh pr list -R WAM2layers/WAM2layers`), and
  review comments there. The plan's first steps depend on what got merged.
- The session logs, read by agents (below).

## Checking the plan against the session logs

There are 9 logs in `~/.claude/projects/-home-peter-wam2layers-claude-fork-WAM2layers/`
(19 to 22 December). The raw files are 1 to 11 MB, but without tool output each one
is only 5 to 95 kB. Extract that first, so that the agents read only the conversation:

```sh
d=~/.claude/projects/-home-peter-wam2layers-claude-fork-WAM2layers
out=/path/to/the/scratchpad
for f in $d/*.jsonl; do
  jq -r 'select(.type=="user" or .type=="assistant") | "\(.type): " + (.message.content |
    if type=="string" then . else (map(select(.type=="text") | .text) | join("\n")) end)' \
    "$f" > "$out/$(basename "$f" .jsonl).txt"
done
```

Then, with one agent per log (the smallest one can share an agent):

1. **Before writing the plan**, each agent lists from its log: Peter's decisions and
   preferences, ideas he rejected and why, insights that changed during the
   session, promises that were made but not kept, and open questions. Each item gets
   a date and a short quote. Collect these in the scratchpad, not in the repo.
2. Write the plan from the sources and these lists.
3. **After writing it**, send the draft to the same agents (`SendMessage`, so they
   don't have to read again). Each one reports what from its log is missing, wrong,
   or contradicted by a later decision. A later session overrules an earlier one;
   say where they disagree.
4. Check their reports yourself before changing the plan, as with any agent output.

## Open questions to put in the plan (from Peter, 22 December)

- **The grid.** `forcing/data.py` imports `Grid` and `face_fluxes` from `model/`,
  because `ForcingData.during` and `fields` give the model arrays on cell faces.
  Probably better: forcing gives xarray only, and `track/` turns it into model
  arrays. Then forcing doesn't depend on the model, and `model/` could move under
  `track/` after all.
- **`stores.py`** is not a clear name for a new researcher. It holds reading and
  writing files, local or by URL, the settings check, and the 4TU download.
  Options: `files.py`, `io.py`, or splitting it by data kind.
- **Names:** `AtmosphereData`, `ForcingData`, `OutputData`, and the config section
  `raw_data`, which should get the same name.
- What was left from round 6: negative humidity is only fixed for ERA5; a forcing
  domain for `preprocess`; copying a store from 4TU over plain HTTP;
  `architecture.dsl` is not validated.
- Zarr (step 5 of `REVIEW_NEXT.md`) and BMI were never tried; mark them as
  experiments to do in v4, not as known steps.
