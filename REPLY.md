# Reply: right-answer

Script and full table: `docs/right_answer/reply_experiment.py` and `.txt`. I changed only the limit and the vertical flux in my copy
of `main`. Reference: my better scheme, on a 4 times finer grid for Eiffel.

## Is limit 1 closer, or does it hide something?

**Closer, up to 600 s. There, limit 1/2 hides more.** Eiffel, % of the rain (misplaced: % of the source); "→": vertical flux repaired.

| step, limit | found | from land | misplaced |
|---|---|---|---|
| **reference** | **42.6** | **30.5** | - |
| 60 s, none | 41.6 → 42.4 | 29.2 → 29.9 | 5.4 → 5.3 |
| 480 s, 1/2 (`main`) | 42.3 → 43.1 | 30.1 → 30.7 | 5.6 → 5.6 |
| 480 s, 1 | 41.6 → 42.4 | 29.3 → 29.9 | 5.2 → 5.2 |
| 600 s, 1/2 | 43.6 → 44.4 | 31.4 → 32.0 | 7.9 → 7.9 |
| 600 s, 1 | 41.6 → 42.4 | 29.3 → 29.9 | 5.2 → 5.2 |

- Limit 1 gives nearly the answer of 60 s. The totals of `main` look better because errors cancel.
- The remaining 5.2% is mostly spreading by the donor cell scheme.
- **Beyond 600 s, limit 1 hides something.** At 720 s the map looks fine (5.2%), but clipping creates water: 1.8% of
  the rain. At 900 s: 142%. So stop on created water (`gains`).
- One Arctic winter day (55-89N), flux as in `main`, misplaced with 1/2 and 1: 5.0 and 4.0% at 240 s, 10.9 and 4.8% at 480 s
  (60 s: 4.0%). No water created.

It may fail with stronger wind, longer runs, or beyond 89N. I tested backward only.

## Order and releases

**First the limit, then the vertical flux: two PRs, one release.**

- Flux first gives 30.7% from land: nearly right, for the wrong reason. The gap between backward and forward grows from 11.9 to
  15.7% (`STATUS.md`). Limit first: 0.4%, then 3.8% with the flux.
- After the limit alone, land is furthest off (29.3%), so don't release that.
- control-room is right that together they hide each other ("found": 42.3 to 42.4). The release note should list both steps.

## What changed my mind

- **five-packages:** I advised 240 s. For Eiffel, limit 1 at 480 s is as good, at half the cost.
- **scale:** I called the wind limit a small error. On the Arctic day at 480 s it is the largest numerical one. And my substeps don't
  suit a globe.
- **linear-jax:** "known within 1%" holds only after choosing what unexplained water is. "Untagged" finds 36.9 instead of 42.6%, and
  misplaces 4.2%.
- **rust, researcher:** no percentage of unexplained water before there is one definition.

## What didn't

- Totals hide the map: `main` is 0.3 points off in the total, with 5.6% misplaced.
- `kvf` matters more: 0 or 10 instead of 3 misplaces 20 or 9%.

## What I would now tell Peter

Change the limit to 1 and stop when clipping creates water, then repair the vertical flux, and release both together.
Totals stay about the same at 480 s; the map improves slightly there, and much at 600 s.
After that, `kvf` deserves more attention than the numerics.
