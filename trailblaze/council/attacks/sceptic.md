# Sceptic: attack on A and B

**The test** (`sceptic_twin.py`). I made three days of weather whose books close, so each model's own clean run is the truth. Then
I put errors in the data, and ran all three prototypes. Truth: 66% found, 0% unexplained. One steady storm.

| Error in the data | A, 300 km | B, net | C, apart | C, like surroundings |
|---|---|---|---|---|
| Hourly noise in the water (0.28 mm): unexplained | 1.2% | **0.0%** | **21.3%** | hidden |
| ... found | 65.7% | 66.1% | **56.2%** | 66.2% |
| Half the evaporation missing (33% should be unexplained) | 32.7% | 32.6% | 32.7% | hidden |
| Too little evaporation in one region, too much in the next: unexplained | 2.0% | **-4.8%** | 5.8% | hidden |

**My own design loses.** C's default calls noise "unexplained".

## Design B
**Strongest objection: its total can be negative, and can hide errors.** In the last row, found + edge + air is 104.8% of the rain. The map of
unexplained water adds up to 18.6% without signs, the total to -4.8%. A place can't hold less than nothing. Remedy: always report
three numbers: appeared, vanished, and net per region.

Its exam held: it noticed five of my six new mistakes; the sixth is more a choice.

## Design A
**Strongest objection: the exam doesn't look at the repair.** In a copy, I turned the repair around, and made it
three times too large: all five checks still pass. They also pass with rain from the lowest layer only, without splitting steps, and without a limit on mixing.
That is five of my eight mistakes.

**The repair invents wind.** With the neighbouring evaporation errors, it cuts unexplained from 5.8% (reach 0) to 2.0%, while the map gets slightly worse
(13.8% misplaced instead of 12.7%). With noise it does help: 2.5% misplaced instead of 4.4%, but B gets 0.1% without
a guess of 300 km that moves Eiffel from 31 to 41% found.

## What is better there than in C
1. **B's net booking.** It survives noise, keeps the exact transpose, and has no parameter. C should drop "apart".
2. **B's exam**: known answers, broken lines that must still exist, in the core.
3. **A's record inside the figure**, with all settings, also the guesses.

## Veto
**No veto.** Both offer what `doubt` needs: mixing and layers as arguments. But a `doubt` wing without an owner (B) never arrives.
Neither has the smearing by the grid in its ranges; without it, C's range missed a known truth.

## One thing
- **Must have:** weather with a known truth and *errors added on purpose*, in the core's exam. Rhine and Eiffel can't decide this question,
  because nobody knows their truth.
- **Must not have:** one number called "unexplained", without saying how it was counted. The same Eiffel gives 15, 19 or 72%.

**What this doesn't show:** real ERA5 errors may be linked to the weather. Mine aren't.
