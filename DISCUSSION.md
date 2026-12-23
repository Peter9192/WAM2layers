# Discussion: researcher

I read the reports in the other clones; some already had corrections "after the discussion", so I'm not fully
independent of those. I didn't open anyone's DISCUSSION.md.

## What I'd steal

1. **The error budget of right-answer.** "Which choice matters?" is the question of my third notebook, and
   that table answers it with a converged solution. Cost: documentation only.
2. **Substeps, from right-answer** (`substeps_needed` in `scheme.py`). My `best_timestep` picks one step
   for the whole run from 12 moments, and accepts 0.1% of cells that go wrong. Cost: a small loop.
3. **The storm test of five-packages** (`make_storm` in `tests/test_tracking.py`): wind, rain and evaporation times 50.
   My tests miss excess water that doesn't move up. Cost: 10 lines and two files of 50 kB.
4. **Several regions in one run, from scale.** Ten regions cost me ten runs. Cost: an extra dimension in regions and output.
5. **Click on a place, see its sources, from control-room**, as a separate page. Cost: somebody who owns it.

## Where I disagree

1. **linear-jax: "Report the unexplained water", first on the list.** Not as a percentage yet. It gives
   20.5% for Eiffel, and 15% with half the time step (its own correction). right-answer gets 16.5% or 72% with other
   bookkeeping, and shows that the residual falls from 13.5 to 4.5 mm/day if you average over a day. A
   number that depends this much on settings will be copied into papers as a property of the flood. *What would change my mind:* one
   definition that stays within a few points for 240 and 60 s, and for hourly and 3-hourly data.
2. **simplify: "The record of an experiment is now the script".** The output holds a title, the version and the data source
   (`wam2layers.py`, `attrs` in the results), but not the region, period, time step or `kvf`. Files get
   separated from scripts. `kvf` 0 instead of 3 changes "other land" from 27 to
   33%, and nothing in the file shows it. *What would change my mind:* if users never share output files.
3. **control-room: the small Eiffel case differs because it is simplified.** It finds 37% instead of 42%.
   The main cause is not the resolution but the period, 7 days. My example is coarser (1°, 3-hourly): with two weeks
   it finds 43%, and from 8 July on 38%, with 37% still in the air instead of 3%
   (`discussion/small_example.py`). Make examples coarser, not shorter. *What would change my mind:* a case where
   1° does change the answer. I have only this flood.
4. **Round one: classes for three kinds of data** (`AtmosphereData`, `ForcingData`, `OutputData`). My notebooks needed
   `coarsen`, `sel` and a few checks on the forcing. A plain xarray dataset has these; a class must pass them on. simplify
   chose the same. *What would change my mind:* a notebook that needs preprocessing on
   demand, which a class does and my datasets don't.

## What I give up

- **My own OPeNDAP reader.** My report says that reading 4TU through xarray was a dead end. I measured again
  (`discussion/opendap.py`). Plain xarray, in a new process per day, failed for 3 of 28 days. Single requests by my
  reader were cut off in 72 of 224 cases, so it only works because it asks again. All 82 variables that both had
  were identical. simplify was mostly right that this needs no code.
- **"The model now chooses 240 s" as an improvement for the percentages.** right-answer shows that the map gets better, but the
  land fraction gets worse (29.3 instead of 30.1%, converged 30.5%), unless the vertical flux is corrected too.
- **One sentence with one number.** `sentence()` should give the range for `kvf`, as that matters more than the numerics.
- **Removing the command line and YAML.** My notebooks don't need that.

## What we found independently

- **Speed comes from leaving xarray out of the time step**, not from a language or framework: simplify, five-packages,
  bmi and rust.
- **One time step serves both directions**: nearly everybody, and round one.
- **The existing tests don't reach the limits**: bmi, five-packages, rust, linear-jax, right-answer and control-room.
- **`kvf` matters more than the numerics**: right-answer and I both find 5.5 points more from land with `kvf` 0, with different
  code.
- **480 s is too long at 0.25°**: scale, right-answer and I.
- **Rain is used half an hour late**: right-answer, round one and I.

The vertical flux bug doesn't count here: it was in our fact sheet.

## If only three small PRs came out of all nine

1. **The storm test** (five-packages), on the current code. Results stay the same.
2. **Correct rain and evaporation in the vertical flux**: one line, new reference data, a release note (+1.9% for Eiffel).
3. **240 s in the examples for 0.25°, and a warning that says what to do** (right-answer, scale). Together with 2 in one release.

None is mine. My first would be number four: settings in every output file.

## Open choices for Peter

- Which `kvf`, or which range, should a paper report?
- Is unexplained water a result, or a diagnostic for experts?
- May results change in a 3.x release, or only in version 4?
- Are the users people who write Python, or people who edit YAML? None of us asked one.
