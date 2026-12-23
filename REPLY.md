# Reply: five-packages

"Misplaced" is against steps of 60 s. Vertical flux as `main`, unless I say "repaired".

## Is limit 1 safe, and what would the PR be?

**No. I now propose 0.8.** Limit 1 is fine for Eiffel at 480 s, but creates water from 600 s on. Created water is a part of the tagged rain (`discussion/limit_scan.py`):

| step | misplaced with 1/2 | 0.8 | 1 | water created with 1/2 | 0.8 | 1 |
|---|---|---|---|---|---|---|
| 480 s | 2.3% | 0.3% | 0.3% | 0 | 0 | 0 |
| 600 s | 5.8% | 0.7% | 0.4% | 0 | 0 | 0.004% |
| 720 s | 10% | 1.8% | 0.9% | 0 | 0 | 1.8% |
| 900 s | 16% | 4.6% | 16% | 0 | 0.0002% | 142% |
| 1200 s | 27% | 11% | 50% | 0 | 0.05% | 1438% |

Repaired: the same pattern (tested 1/2, 0.75 and 1, to 900 s).

**There is a reason for 1/2**, shown by made-up cases with the functions of `main` (`discussion/limit_cases.py`):
- Wind blowing away from a cell can take twice the limit through its four sides. So 1/2 is just safe, and
  1 creates as much water as there was.
- The vertical flux can take all water of a layer once more. This causes the explosion: if it only
  gets what the wind leaves behind, limit 1 creates 0.003% at 900 s instead of 142%.
- A cell 10 times drier than its neighbours creates water with 1/2 as well.

So 1/2 is no guarantee either, and it has a price: wind of 0.9 cell per step moves water 0.5 cell.

**The PR** (`discussion/wind_limit.patch`, for `main`):
- 0.8 instead of 1/2.
- An error if more than 1% of the *movement of tracked water* is held back (simplify's measure) at an
  output time. `allow_long_timestep: true` makes it a warning.
- Five tests; four fail with 1/2.

The tests of `main` pass without new reference data. For Eiffel with 0.8, held back resembles misplaced:
0.07, 0.6, 2.3, 6.6 and 17% for the five steps. So 600 s passes and 720 s stops
(`discussion/held_back.py`).
I ran `main` with this patch: 480 s gives 0.3% misplaced; 1200 s stops at the first output.

**Where it may fail.** 0.8 and 1% rest on Eiffel alone, backward. I didn't test the poles. The error may
come late: only once tracked water reaches strong wind.

## What changed my mind, and what didn't

- **My own limit 1**: changed. The main point stands: at 480 s the limit is the problem, not the time step.
- **simplify, tracked water instead of cells**: right.
- **bmi, cell area**; **scale, reading in the background** for global data: both right.
- **linear-jax, don't repair the vertical flux first**: I agree, the limit goes first.

## What I would now tell Peter

Change 1/2 to 0.8, not to 1, and stop when too much tracked movement is held back. That removes most of the
error at 480 and 600 s without more steps. Look at scale's results near the poles first.
