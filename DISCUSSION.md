# Discussion: five-packages

## What I'd steal

1. **From linear-jax: count the unexplained water** (`appear` in `physics.py`, `budget` in `run.py`).
   My `infer_exchange` calculates this error too, but divides it over the layers and tells
   nobody. Cost: one output field, and a name for it.
2. **From bmi: tests with numbers you can check by hand** (`tests/test_components.py`, such as
   `test_vertical_flux`). My storm test only says "the same as `main`", and needs new stored files
   when the vertical flux is corrected. Cost: hours.
3. **From right-answer: cases with an exact answer, on finer and finer grids** (`exact.py`). They
   showed that the vertical flux bug stops `main` from converging. Cost: a day.

## Where I disagree

**1. With scale, researcher and right-answer: "the time step is too long, use 240 s".** At 480 s the
time step is fine; the limit on the wind is too strict. `main` lets at most *half* of the water in a
cell move per step (`1 / 2` in `stabilize_fluxes`). I replaced it by 1 and compared with steps of 60 s (`discussion/wind_limit.py`):

| Eiffel | limit | limited cells | source found | in another place | largest difference in a cell |
|---|---|---|---|---|---|
| 60 s | 1/2 | 0% | 41.6% | - | - |
| 240 s | 1/2 | 0.04% | 41.6% | 0.1% | 0.5% |
| 480 s | 1/2 | 8% | 42.3% | 2.3% | 12% |
| **480 s** | **1** | 0.04% | 41.6% | **0.3%** | 1.2% |
| 600 s | 1/2 | 16% | 43.6% | 5.8% | 25% |
| **600 s** | **1** | 0.8% | 41.6% | **0.4%** | 1.5% |
| 1200 s | 1/2 | 54% | 56% | 27% | 120% |
| 1200 s | 1 | 16% | 221% | 50% | 411% |

That is most of the gain of 240 s, without twice the steps. right-answer's own error budget agrees:
2.3% for the limit, 0.3% for the time step itself. At 1200 s both are wrong; with 1 the run creates 14
times the tagged rain, so this needs an error for steps that are too long. The small cases hardly change.
*What would change my mind:* a case where 1 creates water and 1/2 gives a good answer, for instance near
the poles. I tested one large case.

**2. With control-room: a shared step is "about a day", and "the existing regression tests cover it".**
They don't: without the limit on the vertical flux, or without moving excess water, the tests of `main`
still pass (CHECKED.md). And in my branch, tracking plus `wherefrom` is about 730 new
and 810 removed lines: more than an hour of review.
*What would change my mind:* a series of small PRs, after the tests.

## What I give up

- **Separate packages.** Speed, one time loop and testability came from plain functions on arrays, and others
  got the same without packages. Folders with a test on imports are enough.
- **`growcdf` as part of the model.** scale writes one file per piece of work and
  never appends. That is simpler than appending safely.
- **Mistakes in my report.** The differences up to 6e-5 come from the single-precision cell area of `main`,
  not from rounding in general. And I forgot to report that I corrected the cell height on grids that aren't square.
- **An expectation that was wrong.** I thought that unexplained water would depend strongly on how often
  there is input. With linear-jax's linear scheme it is 15.1% for hourly input, 15.2% for every third
  hour, 11.2% for every sixth (`discussion/unexplained_water.py`). With the scheme of `main` it reports 20.5%.

## What we found independently

FACTS.md got new bugs during the expedition, so for the first two I can't tell who was told.

- **Whole pascals** in the surface pressure on pressure levels: simplify, linear-jax, rust, scale, researcher, me.
- **Precipitation and evaporation missing from the vertical flux**: simplify, bmi and I report it as new.
  Correcting it gives about 2% more tracked evaporation for Eiffel.
- **Tests that miss broken limits**: bmi, linear-jax, right-answer, rust, me.
- **One step for both directions**: everybody who rewrote the step.
- **xarray in the time loop is what makes `main` slow**: numpy takes 9 to 18 s instead of 71 (simplify, bmi, researcher, me).
- **Forward and backward differ because the water balance doesn't close**: linear-jax and right-answer. In
  `wherefrom` they agree if it does.
- **Cell height taken from the longitude spacing**: scale, me, and round one.

## If only three small PRs came out of all nine

1. **Tests for the limits**, as in bmi, on the functions of `main`. Results don't change; 2 and 3 become safer.
2. **Limit the wind to 1 instead of 1/2, and stop with an error (that you can overrule) if it still acts
   in many cells.** Two numbers and a check. (Now 0.8: see REPLY.md.)
3. **Precipitation and evaporation in the vertical flux.** One line, new reference data.

## Open choices for Peter

- Was 1/2 chosen on purpose, for instance to leave room for the vertical flux?
- May 2 and 3 change results in a minor version? Together in one release, or apart?
- Should users see the unexplained water?
- From which part of limited cells should a run stop: 1%, 5%?
