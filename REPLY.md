# Reply: linear-jax

## 1. Is there one robust definition of unexplained water?

**No.** One passes the test that others proposed, but another reasonable choice gives almost twice as much.

Eiffel, % of tracked rain, units of rain and evaporation repaired (`discussion/unexplained.py`). For 3 and 6 hours I took winds and moisture at that moment, and averaged rain and evaporation.

| water that appears is... | 60, 240 s | 480 s, limit 1/2 | 480 s, limit 1 | 3-hourly, 240 s | 6-hourly, 240 s |
|---|---|---|---|---|---|
| untagged, net | 15.1 | 21.2 | 15.1 | 14.0 | 8.9 |
| like its surroundings, net | 25.7–25.9 | 38.0 | 25.4 | 28.4 | 33.0 |
| untagged, all noise counts | 72 | 75 | 72 | 76 | 79 |

Without a limit mentioned: my own step. At 480 s it gives the same as `main` with limit 1.

- **A quarter of my 20.5% was the wind limit.** Limit 1 removes that.
- **"Untagged, net" survives 3-hourly input**, also for six other boxes (at most 1.5 points difference). It fails at 6 hours: Eiffel falls to 8.9%, Spain rises from 3.5 to 6.7%.
- **Gains and losses cancel in it**, so a low value doesn't prove good data.
- **"All noise" is stable, but mostly measures noise.**

More useful is what the choice does to the answer: found is 37.3% (untagged), 42.4% (surroundings) or 43.2% (winds corrected). The first two maps differ by 3.8% misplaced.

This is one fortnight, one domain and ERA5 only; it may fail elsewhere.

## 2. What changed my mind

- **bmi is right about rain that evaporates again.** My cascade ignored time and older soil water. With a store in every cell, in time order (`discussion/recycling.py`, winds corrected, 480 s), the extra rain is:

  | water in the store at the start | everywhere | land only |
  |---|---|---|
  | 0 | 11.5% | 8.5% |
  | 50 mm | 4.2% | 3.4% |
  | 300 mm | 1.0% | 0.8% |

  My cascade gave 16.6%, above all of these. The store decides, and I have no data for it. I corrected my report.
- **researcher, rust, control-room, simplify:** agreed, no percentage in every log. "Untagged, net" meets your condition for hourly and 3-hourly input, but the definition still matters too much.
- **right-answer:** correcting the winds is not a repair. Its total is stable (43.2, 43.6, 43.5% for 1, 3, 6 hours), but that doesn't make it right.

**What didn't change:** `main` treats this water differently forward and backward. That should be documented.

## 3. What I would tell Peter

For Eiffel, the balance of ERA5 leaves about 5 points of doubt in the part of the rain that we can explain. Show that as a range in an expert diagnostic, not as one percentage of "unexplained water". First fix the wind limit or the time step, because at 480 s that error looks like missing water.
