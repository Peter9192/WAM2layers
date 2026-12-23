# Discussion: one engine in Rust

## 1. What I'd steal

1. **The real height of a cell** (scale). My `grid.rs` copies the mistake of `main`: areas are 50% too
   large on the grid of HadGEM3. Cost: a few lines.
2. **Substeps where the wind needs them, and the exact cases** (right-answer: `scheme.py`, `exact.py`).
   I only proved that I repeat `main`, not that `main` is right. Cost: days.
3. **Checkpoint after the output, tested by killing the run** (scale). Cost: a day.
4. **Messages for mistakes, and settings inside the result** (researcher). My engine silently ignores
   an unknown option. Cost: hours for the options, a day for the rest.
5. **Going down the levels in a plain loop** (simplify, `forcing/era5_pressure_levels.py`): 20 lines
   of readable xarray, without a compiler. Cost for `main`: a day.

## 2. Where I disagree

**scale: "a warning about the time step, or a shorter default".** `main` already warns: the reference
run with 480 s logs "stability correction applied to 9.2% of grid" (`track.log`, line 5), without
mentioning the time step. I ran Eiffel with seven steps (`rust/time_steps.py`, vertical flux corrected):

| step | rain found | source in another place than with 60 s |
|---|---|---|
| 240 s | 42.4% | 0.13% |
| 480 s | 43.1% | 2.2% |
| 600 s (example in `config.py`) | 44.4% | 5.7% |
| 1200 s | 57.0% | 26% |

So it must stop, as right-answer says, unless the user overrules it. *What would change my mind:*
users who shortened the step after this warning.

**linear-jax: "a fifth of the rain is linked to water that ERA5 doesn't explain", and reporting that is
"a few lines".** The bookkeeping decides this number: 20.5% there, 16.5% at right-answer
(`CHECKED.md`), and both get 72% when noise counts too. Most of the hourly error cancels (right-answer): from
13.5 mm/day per cell and hour to 0.7 per day and 10 degrees. A percentage in every log ends up in
papers before we agree what it means. The 12% between forward and backward is solid.
*What would change my mind:* one definition that gives nearly the same number for hourly and 3-hourly input.

**bmi: "swapping engines really work[s]".** Not for speed. Switching at each time step, Rust brings
tracking from 15 to 12 s. With reading and interpolating in the engine too, mine takes 1.6 to 2 s, partly because of
32-bit numbers and a faster step. *What would change my mind:* their engine with 32 bits below 5 s in total.

**simplify: drop the config and the command line.** The 950 lines are the cost of this
implementation: my `config.rs` reads the same files in 183 lines. It checks less, but one file runs in a
terminal, a notebook and a web page, and old experiments can be repeated.
*What would change my mind:* most users turn out to start runs from their own scripts.

## 3. What I give up

- **Speed as a reason for Rust.** Scale tracks Eiffel in 5 s with numba. The last three seconds aren't
  worth a second language.
- **My page as the best demo.** With a graphics card, control-room answers a click on Eiffel in 1 s;
  mine takes 5 to 7 s. What I still defend: no second version of the physics, and no graphics card
  (control-room then needs 31 s for its first result).
- **Mistakes in my report**, now corrected there: compression level 1 saves 14 s, not 22, and I didn't
  mention the height of cells. I expected 10 s for tracking in numpy; the others got 9 to 18 s.

## 4. What we found independently

- One step for both directions: at least eight of the nine.
- `main` is slow because of xarray in the time loop, not because of Python.
- The bug in the vertical flux: found by simplify, five-packages and bmi without a hint (the others
  got it in the fact sheet). All get 1.9 to 2.0% more tracked evaporation.
- The tests of `main` miss a removed limit on the vertical flux, and excess water that isn't moved:
  five-packages, bmi, linear-jax, right-answer.
- Nobody recommends their own technique as the core: not BMI, JAX, shaders or Rust.

## 5. If only three small PRs came out of all nine

1. **The storm test** (five-packages, `tests/test_tracking.py`): made-up weather that reaches every
   limit. It changes no results.
2. **Precipitation and evaporation in the vertical flux**: one line plus new reference data. First a yes
   from the scientists.
3. **Stop if the wind is limited in too many cells**, unless overruled, and 240 s instead of
   600 s in the example.

One step in numpy is worth more, but it isn't small.

## 6. Open choices for Peter

- Was `kvf` = 3 chosen with the bug in the vertical flux? Then does it need another look?
- When should the model stop? Is 480 s acceptable (9% of the cells limited, 2% elsewhere)?
- Water that the input doesn't explain: untagged, or like its surroundings? The same choice in both
  directions?
- Does anybody use, or plan to use, grids with cells that aren't square? Then the area comes first.
- Who would own a web page for teaching? Without an owner, adopt neither page.
