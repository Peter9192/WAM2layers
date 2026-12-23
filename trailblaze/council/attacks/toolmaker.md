# The toolmaker attacks A and B

I fed both prototypes ERA5 (1 January 2020), hourly, and as climate models give it: states every
6 hours, rain as the mean over the 6 hours before. Question: rain in a box, 6 to 18 h.

## A (the table)
**1. Rain falls at the wrong time.** `Flow.tables` takes rain and evaporation halfway between two input times. But the data gives the mean over the
interval that *ends* there. So rain is half an interval late. I changed only that line, and compared with A's own corrected hourly run:

| | tagged / rain in the input | misplaced |
|---|---|---|
| hourly, as designed | 0.89 | 4.6% |
| 6-hourly, as designed | 0.97 | **16.0%** |
| 6-hourly, corrected | 1.00 | 7.2% |

No budget check sees it.

**2. `reach` hides bad data.** With the south wind reversed, unexplained water goes from 8 to 44% without the repair, but only from 2 to 6% with
300 km.

**3. "A recipe converts times"** is harmful: a no-leap calendar written as standard dates gives one step of 30 hours in February. It's unnecessary too:
both prototypes read no-leap dates correctly.

## B (the ledger)
**1. The same mistake with rain** (`Weather.step`): 0.89 and 4.5% hourly, 0.97 and **15.9%** 6-hourly, 7.1% when corrected.

**2. The door is outside the house.** Units and signs of raw data live in `wam_wings`, and only ERA5 has an owner. CMIP6, ARCO and UKESM
"leave the release". With one shared reader, CMIP6 is a few lines, with a known answer (C, 0.46% misplaced).

**3. "Unexplained water is no alarm" is too strong.** It is right for half a wind. But a reversed south wind gives 14% instead of 3%, and a reversed east wind 45%.

## What held
- Near the poles I expected A to stop. It didn't: at 0.25°, up to 89.75° N (made-up wind, 15 m/s), it took 387 steps an hour, for the whole domain; up to 80°, 11.
  B took 60 and left 15% unexplained in the last five rows. Neither is ready for a globe. Nor is C, which splits at most 16 times.
- I didn't run a globe: the queue was full. B's prototype doesn't join east and west yet (`fields`).
- My disguised data and `Recipe` exist in neither prototype, so my script is a promise in both.

## Better than in C
1. A: the number of layers *and cells* is a choice made on the weather (`fewer_layers`, `fewer_cells`).
2. B: a process can't be registered without its equation and a sentence.
3. B: seven known answers and 17 broken lines, in 2 seconds.

## Veto
**No veto.** In B, my script needs the wings `recipes` and `regions`.

## One thing
- **Must have:** one reader for all sources, in the package. It knows units, signs, and *which interval each rain value covers*.
- **Must not have:** a repair that changes the weather by default, without showing how much.
