# Purist attacks B and C

I gave all three prototypes the same made-up weather with a known answer: two layers, 20 mm of water, and as much rain as
evaporation (8 mm/day). Then I spoiled the data in two ways. Each number is the part of the tagged rain.
Scripts: `attacks/purist/`; run in a scratch folder: `noise.py A`.

| | evaporation / unexplained: A | B ("net") | C ("apart") |
|---|---|---|---|
| Wind, 4 days, clean | 70 / 0 | 69 / 0 | 70 / 0 |
| Random error of 2% (0.4 mm) in the water, every hour | 70 / 1 | **69 / 0** | **52 / 35** |
| Still air, 10 days, clean | 98 / 0 | 98 / 0 | 98 / 0 |
| The rain in the data is half of what evaporates | 98 / 0 | **170 / -85** | 98 / 0 |
| ... a quarter | 98 / 0 | **246 / -184** | 98 / 0 |

## 1. Strongest objections

**B: its budget can say that 246% of the rain was found.** Water that vanishes leaves its tag behind, so with a one-sided error the
tag piles up. The four places still add up to 100%, because `unexplained` becomes -184%. B admits cells that are too full of tag, but not this. My own script misses it too: it only checks the sum. My biased case is extreme; for Eiffel, B's budget looks normal (37% and 15%).

**C: its default turns noise into an answer.** Random errors that cancel on average still wash out a third of the tags. C says that most of its
19% is noise, but keeps this default, and never ran Eiffel. B ("own") and A (`reach=0`) use the same rule there, and get **72% unexplained**
and 17% found. Its other choice survives the noise test, but then the two directions disagree.

*Held:* in clean weather all three agree, within 1% for evaporation.

**A isn't innocent.** `reach` survives both tests, but 300 km is a guess that moves Eiffel from 31 to 41%. My noise is
independent per cell, which suits a repair between neighbours.

## 2. Better than in my design

1. **B's exam**: 17 broken lines, each must be noticed, and it stops if a line no longer exists. A has five mistakes.
2. **C's `may_give` and `may_take`**: what a cell can't give or receive is held back, counted, and becomes unexplained. That may cure A's failure with 22 layers. (Not tried.)
3. **C's rain and evaporation over the interval that ends at `time`**, as ERA5 means it.

## 3. Veto

No veto. Both make my script possible, with 350 (C, `core/`) or 400 lines (B) instead of 300.

## 4. One thing

**Must have:** one table of moved water, filled once by named processes, and read in both directions by the same few lines.
All three teams arrived there.

**Must not have:** a rule for unexplained water that hasn't passed both tests above. It changes the Eiffel answer from 17 to 42%. Put `noise` and `bias` in the exam before choosing.
