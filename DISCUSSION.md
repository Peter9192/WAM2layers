# Discussion: scale

`_shared/STATUS.md` contained a summary of points from other discussions, and I read it before writing
this. I left out what I knew only from there.

## What I'd steal
1. **Substeps instead of limiting the wind**, from right-answer (`numerics/scheme.py`,
   `substeps_needed`) and round one. My fixed 240 s is cruder. Cost: a loop around the step, and new
   reference data. On the globe the rule needs a change, see below.
2. **Refusing to mix settings**, from researcher (`track.py`, `_same_settings`): results in one folder must
   have the same settings and the same data. Cost: about 25 lines.
3. **The water balance as a check of the input**, from researcher: it finds wrong units and upside-down
   data. My checks find damaged files, not wrong ones. Cost: one pass over some of the data.
4. **Tracked water below 1e-20 mm becomes 0**, from rust (25% faster there). My long runs also became
   slower, and I couldn't explain it. Cost: one line, not tested in mine.

## Where I disagree
1. **right-answer: the wind limit is a small error (2.3%).** That is Eiffel. At 0.25° on the globe, 480 s
   moves up to 15% of the tracked water to another place within 12 hours (median of ten regions: 4.3%).
   Round one found 12% for the Southern Ocean at 600 s. So the order of the budget depends on the domain. *I'd change my mind if* longer runs, or a better scheme, bring this below 5%.
2. **researcher and right-answer: one automatic step for the whole domain.** I applied both rules to one
   hour of global ERA5 at 0.25° (`tools/global_steps.py`). Longest step in seconds:

   | | researcher | right-answer |
   |---|---|---|
   | whole globe | 10 | 9.5 |
   | 80S-80N | 139 | 187 |
   | 60S-60N | 188 | 252 |

   So the narrow cells near the poles decide for everyone. `best_timestep` would choose 10 s there: 48
   times the steps of 480 s. right-answer stops at 12 substeps and then limits the wind after all, which
   isn't tested there. Regionally both are fine. *I'd change my mind if* most users never go beyond 60 degrees.
3. **five-packages: reading in the background isn't worth it.** They measured 0.3 s on Eiffel, where
   reading is small. At 0.25°, reading takes 25-50 of every 125 ms. For
   `main` today they are right, also because of the crash they found.

## What I give up
- **40 years at 0.25° as the goal.** It takes a download of 127 TB. According to right-answer, input at 0.5°
  differs 2.4%, less than several other errors. researcher expects about 80 GB for Europe at 0.5°.
  Start there.
- **Zarr and numba as a first step.** Numpy arrays instead of xarray already give most of the speed for
  regional runs, without a new dependency.
- **60 s as the truth.** I called water "misplaced" compared with 60 s. Round one shows that short steps
  spread water slightly more. My numbers are differences, not errors.
- **2040 lines next to the old code.** Nobody can review that in an hour a month.

I still defend: many regions in one run (they share wind, reading and vertical flux: 5-7 ms per extra region
instead of 14-17 for the first), and output that proves how far a run got, so the same command
continues after a crash. researcher is the only other one who writes files under a temporary name.

## What we found independently
We are the same AI with nearly the same instructions, so agreement proves less than it seems.
- Rain and evaporation hardly count in the vertical flux of `main`: nearly everybody.
- 480 s is too long: right-answer, researcher, round one, scale.
- Leaving xarray out of the time loop gives most of the speed: simplify, bmi, five-packages, rust,
  researcher, round one, scale.
- Compression at level 8 costs much time and saves little space: rust, linear-jax, round one, scale.
- Several regions belong in one run: bmi, linear-jax, scale.
- The reference cases never reach the limits, so tests need made-up cases: almost everybody.

## If only three small PRs came out of all nine
1. **Compression level 1** (rust, round one). `complevel=8` occurs twice: `preprocessing/shared.py:231` and
   `tracking/io.py:212`. Writing a global time takes 432 instead of 1425 ms, for 2% larger files. No results
   change, so this can go first.
2. **The vertical flux, with a made-up case that fails without the fix** (simplify, bmi). In
   `core.py`, `calculate_fz` divides rain and evaporation by the cell area. A few lines, but new reference
   data: Eiffel gets 1.9% more tracked evaporation.
3. **240 s in the example configs and the documentation** (researcher, right-answer), with one sentence
   about the poles. Right after 2, because the two effects largely cancel for Eiffel: tracked
   evaporation is 42.3% with the old settings, 43.1% with only the fix, and 42.4% with both.

## Open choices for Peter
- Does anybody need 0.25° on the globe, or is 0.5° or 1.5° enough? This decides whether speed needs
  numba and Zarr at all.
- Does tracking beyond 80 degrees matter? If not, limiting the wind only there solves the time step.
- May results change twice (flux, time step), or should both go into one release with a new number?
- Who has a CMIP result to compare with? Without one, nobody can say that the CMIP path is right.
