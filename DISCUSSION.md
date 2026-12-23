# Discussion: simplify

Experiments and output: `discussion/`.

## What I'd steal

1. **The storm of five-packages** (`make_storm`, `tests/test_tracking.py:82`): made-up weather, 50
   times too strong. It needs every limit in the model; my tests need it. Cost: 40 lines and
   100 kB of reference data.
2. **Settings inside every result and figure, from researcher** (`settings.py`, 107 lines). I called
   the script the record, but scripts change after a run. Cheap: the settings are the arguments.
3. **Several tagging regions per run, from scale.** The fluxes are the same for each.
   Cost: one more dimension, so harder to read.
4. **Unexplained water as a term of the balance, from linear-jax and right-answer.** A few
   lines, same results. First agree on a definition (below).
5. **Compression level 1, from rust and scale.** One number, 14 s less for Eiffel.

## Where I disagree

**1. researcher and right-answer: warn or stop when the wind is limited in many cells.** The number of
cells is a poor measure: researcher warns above 2% (`checks.py:233`), `main` above 5%. I compared it
with the part of the movement of *tracked* water that the limit takes away:

| Case | Cells limited | Tracked movement withheld | Misplaced, against 60 s |
|-|-|-|-|
| Rhine, one day, 600 s | 46% | 0.3% | 0.8% |
| Eiffel, 480 s | 8% | 3.3% | 2.3% |
| Arctic, one day, 240 s | 21% | 5.5% | 2.1% |
| Eiffel, 1200 s | 54% | 33% | 27% |

Counting cells rates the Rhine far worse than Eiffel at 480 s, while it is better. So judge by tracked
water. The Rhine and Arctic are single days; *I'd change my mind* if longer runs show the opposite.

**2. scale: a numba walk down the column for pressure levels.** It is fast: one global hour with 20
levels takes 5.1 s in `main`, 1.5 s in my numpy and 0.08 s in scale's version. But my numpy also needs
a fifth of `main`'s memory without a new dependency, and with ARCO an hour takes 11 s, mostly
downloading. *I'd change my mind* for years of global data stored nearby: then scale is right.

**3. linear-jax: "a fifth of the rain is linked to water that ERA5 doesn't explain".** The 20.5% depends
on the definition: right-answer finds 16.5%, or 72% with all noise. right-answer also shows that most
of the residual cancels: 13.5 mm/day per cell and hour, 1.9 per day and 2°. So part of it is
probably hourly noise. *I'd change my mind* if averaging the input
over some hours doesn't lower it.

**4. Round one: classes for forcing data** (`STRUCTURE.md:77`). `crop`, `save` and `at` exist in xarray
as `sel`, `to_netcdf` and `interp`. A dataset with eight agreed variables did all my cases, also over
OPeNDAP and across the date line. *I'd change my mind* for long runs over a bad connection: I have no
place for retries and half-filled stores.

## What I give up

- **No config and no command line, as advice for WAM2layers.** I have no evidence from users. What
  remains is a function `track` that the command line calls.
- **Copies of `two_layers` in three scripts.** One bug would need three corrections.
- **"The same with less" was not fully tested.** My tests miss the limit on the vertical flux and
  excess water that should change layers. The code is right: the storm agrees with `main` within 2e-6.
- **An unreported change.** `main` uses the longitude spacing for the height of a cell (found by
  scale), my model the latitude spacing. That is right, but I didn't report it.
- **I printed the percentage of limited cells, without advice.**
- **Memory.** My tracking takes 605 MB, five-packages 274 MB.

## What we found independently

- Rain and evaporation are divided by the cell area in the vertical flux (nearly everybody).
- Integer pressure levels lose decimals (nearly everybody).
- One step for both directions, in numpy, gives the same results and most of the speed (nearly
  everybody).
- The tests of `main` never reach the limits (at least five of us).
- 480 s is too long at 0.25° (scale, right-answer, researcher).
- Forward and backward are not each other's mirror image (linear-jax, right-answer).
- bmi, rust and five-packages advise against their own extreme as the basis. So do I.

## If only three small PRs came out of all nine

1. **Storm test** (five-packages). Only tests, no results change, and it protects what follows.
2. **A clear warning about the time step** (scale, right-answer, researcher), based on tracked water,
   with the advice of 240 s at 0.25°. Results stay the same until users follow it.
3. **Right units for rain and evaporation in the vertical flux** (many of us). One line and new
   reference data. Eiffel: 1.9% more tracked evaporation. Release it together with 2: right-answer
   shows that the two errors partly compensate in the land fraction.

## Open choices for Peter

- May results change by 2% in a minor version, if it corrects a mistake?
- Time step too long: warn, stop, or take substeps?
- Do users write Python, or edit a config?
- Water that doesn't balance: like its surroundings, or a separate term? The same in
  both directions?
- Which range of `kvf` is defensible? It moves more water than all our numerical corrections.
