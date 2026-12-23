# Dream of the performance geek

## My ideal WAM2layers

You ask where the rain comes from for **every pixel at once**, not for one region, and the answer is
there before you let go of the key. WAM2layers is a transport engine with a small Python front.

1. `prepare` works out all physics that doesn't depend on the tag: wind, limits, vertical flux. The
   result is a few numbers per cell and time step.
2. `forward` and `backward` only multiply and add. Backward is the exact transpose of forward. Any number of tracers goes
   through together, next to each other in memory.

I timed a bare version of the second part (numba, made-up numbers, no reading or budgets, laptop also in use):

| grid | tracers | threads | ms per step | ns per value |
|---|---|---|---|---|
| Eiffel | 1 | 1 | 0.57 | 7.5 |
| Eiffel | 16 | 1 | 0.68 | 0.56 |
| Eiffel | 429 | 4 | 6.8 | 0.21 |
| small, every pixel | 1681 | 4 | 1.0 | 0.20 |

**Sixteen regions cost 1.2 times one region.** Calculated from this, not run: a day of the small case for
every pixel takes 0.15 s, and Eiffel for all 38,841 pixels 26 minutes, in blocks of 429 (one state for all is 12 GB).

## What I gladly sacrifice

- xarray, cftime and Pydantic inside the engine. They may live at the door.
- `backtrack.py` and `forwardtrack.py` as separate physics; `s_track_*_restart` in the output.
- Clipping tracked water (`fit_in_column`, `gains`): it breaks the transpose.
- The choice of solver per run: flux limiters aren't linear in the tracer.
- Progress bars and debug files in the time loop.
- Readable loops in the fast engine, and a light install: numba is 190 MB.
- Agreement with version 3 to the last digits.

## What must be true of the package

1. **Weather once, tracers many.** Another tag repeats no weather calculation. Test: count them.
2. **The tracer dimension is in the core**, last in memory. Test: 16 tracers take less than 4 times the time of one.
3. **Backward is the transpose of forward.** Test: both routes agree within 1e-4. Water that the
   data don't explain is a separate output, not hidden.
4. **The time loop only sees arrays and allocates nothing.** No files, dates or labels. Test: memory
   doesn't grow with the number of steps.
5. **Two engines, one contract**: a fast one, and readable numpy as reference. Speed is tested too, with ratios.

## What my script must show

On the small Rhine data, within a minute:

- a table of 1681 x 1681 pixels: evaporates here, rains there;
- backward from the Rhine equals the forward table, added up over the Rhine, within 1e-4;
- the slow and the fast engine agree within 1e-4;
- 16 regions cost less than 4 times one region, and 1681 less than 400 times.

**It must fail** if each region repeats the wind calculation, or if backward isn't the transpose of forward. It
also changes the vertical mixing on purpose, and fails if the comparison doesn't notice.

Not shown: that the answer is right.
