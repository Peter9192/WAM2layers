# Reply: scale

## 1. What does limit 1 do on the globe and near the poles?
**Much better than 1/2, but not safe: at 480 s it creates water in the Southern Ocean. 0.9 keeps most of the
gain and creates almost nothing. Near the poles, no limit is enough at 480 s.**

ERA5, 0.25°, 12 hours of 14 July 2021, 11 regions. Reference: 20 s, limit 1. Units in the vertical
flux repaired. Misplaced in %, backward / forward:

| step, limit | N Atlantic 45-55 N | Greenland 72-78 N | S Ocean 50-60 S | 80-88 S | 88-90 N |
|---|---|---|---|---|---|
| 480 s, 1/2 | 8.9 / 5.3 | 6.1 / 3.7 | 8.1 / 9.7 | 47 / 29 | 29 / 46 |
| 480 s, 0.9 | 2.4 / 1.6 | 0.9 / 0.4 | 2.8 / 4.5 | 14 / 18 | 27 / 37 |
| 480 s, 1 | 2.3 / 1.6 | 0.9 / 0.4 | 2.0 / 3.0 | 11 / 16 | 26 / 35 |
| 240 s, 1/2 | 1.0 / 0.7 | 0.4 / 0.2 | 1.7 / 2.7 | 10 / 15 | 26 / 35 |
| 240 s, 1 | 1.0 / 0.7 | 0.4 / 0.2 | 0.5 / 0.7 | 2 / 3 | 21 / 24 |

- **Created**, in % of tagged water, at 480 s: none with 1/2. With 1: 3.3 in the Southern Ocean (forward), 1.0
  at the North Pole. With 0.95: 0.3; with 0.9: 0.01. At 240 s, 1 creates water only at the pole (0.25).
- **Lost:** 1-2% at the pole, where the outermost row counts as an edge; elsewhere mostly 0.
- **With the vertical flux of `main`** (backward only), much the same.
- **Why 1 fails:** all water may leave horizontally, and vertical exchange comes on top. On my coarse
  made-up globe (forward, 1200 s, near the poles) 1 creates 59%, but almost nothing with 0.98, or with 1 and
  `kvf` 1. Also, a face flux is the mean of two cells, so some real cells lose 1.2 times what they hold.
- **1/2 is no guarantee either:** on the made-up 1° globe at 1200 s, both create 5% at 40-55 N.

Where this may fail: it is one half day in one season, and created water could grow in longer runs. At the
pole, 60 s still differs 3-5% from 20 s, so that column has no reliable reference.

Script and all numbers: `discussion/wind_limit.py` and `.txt`. My model is unchanged.

## 2. What changed my mind, and what didn't
- **five-packages is right**: the limit does most of the damage, not the step. I no longer propose 240 s as the
  first repair.
- **bmi and rust are right**: `main` warns already, so another warning isn't enough.
- **Not changed:** one step for the whole globe doesn't work. Polar regions need shorter steps, substeps
  for those rows, or another grid.

## 3. What I would now tell Peter
Replace 1/2 by 0.9 in `stabilize_fluxes`: outside the polar areas, misplaced water at 480 s drops from at most 10%
to at most 4.5% here, at no cost. Don't take exactly 1, and log how much water is created. Don't trust
results near the poles at 0.25° and 480 s, whatever the limit.
