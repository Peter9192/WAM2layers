# Linear and differentiable: are forward and backward really two models?

## Demo

```sh
uv run --extra linear python -m linearwam.demo
```

This takes about 15 seconds on a CPU, after installing. It uses the small ERA5 case in `tests/test_data`, prints
six results and draws `tmp/demo.png`. With `--eiffel <folder>` it does the same for the Eiffel
case (2.5 minutes on the GPU). Your own config files work too:
`python -m linearwam track config.yaml --method linear` (or `main`). For an NVIDIA GPU, also install `jax[cuda13]`.

## The idea

**No, they are one model, as soon as the water balance closes.** With given weather, tracking one step ahead
is a sparse matrix times the tagged moisture. Backward tracking is the transpose of
that matrix. JAX derives it from the forward step, so there is no backward code to write.

The two directions of `main` look like each other's transpose, and on paper they are, except for one
term: the change in moisture that rain, evaporation and transport don't explain. ERA5 has such
changes everywhere. Forward tracking treats this water as untagged. Backward tracking
of `main` divides it over the other sources, without telling.

So I close the balance first: every time step gets the smallest correction of the horizontal fluxes
(least squares) that explains the change in moisture. That is a Poisson equation, which a Fourier transform
solves directly. After that:

| Evaporation in box A that rains out in box B (Eiffel) | backward compared with forward |
|---|---|
| scheme of `main` | +12% |
| scheme of `main`, closed balance, rain and evaporation in the right units | +0.09% |
| linear model, double precision | 2e-15 |

For two other pairs of boxes in the small case, `main` differs by 3.6% and 5.5%.

## Structure

```mermaid
flowchart LR
  E[ERA5] --> P[preprocess] --> W[(two layers)]
  W --> C["prepare<br>weather to coefficients<br>all limits, not linear"]
  C --> S["step<br>linear"]
  S -- jax.linear_transpose --> T[transposed_step]
  C --> R["reverse + clipped_step<br>as main"]
  S --> F[forward]
  T --> B["adjoint<br>exact backward"]
  R --> M["backward<br>as main"]
  B --> X["many regions, repeated cycle,<br>steady state, sensitivities"]
```

Everything is in `src/linearwam`; start with `physics.py`. `main` is untouched, next to it.

## Results against the reference

Largest difference, relative to the maximum of the field, with the scheme of `main` in JAX:

| | tracking | preprocessing |
|---|---|---|
| Small, backward (Rhine) | 2e-7 | 7e-7 |
| Small, forward (West Africa) | 3e-7 | |
| Small, pressure levels | not tracked | 6e-3; 2e-6 if I imitate the integer bug of `main` |
| Eiffel (all 14 output files, all 15 days) | 6e-7 | 0 |

The area must be calculated in the same order as in `main`, otherwise rounding gives 1e-5. The stored
preprocessed Rhine file has slightly different rain than what `main` makes now (sum: 2e-5).

What the changes do to the Eiffel result (parts of the tagged rain):

| | evaporation | edge | still in the air | unexplained | pattern differs from `main` |
|---|---|---|---|---|---|
| `main` | 42.3% | 54.3% | 3.4% | hidden | |
| + right units for rain and evaporation | 43.1% | 53.5% | 3.4% | hidden | 2% |
| + closed balance | 44.3% | 52.1% | 3.6% | 0 | 12% |
| transpose of forward tracking in `main` | 36.7% | 40.2% | 2.6% | **20.5%** | 15% |
| **linear model** | 43.2% | 53.4% | 3.5% | 0 | 11% |

The pattern difference is the sum of absolute differences, divided by the sum. `main` gives a neat
100% too, but a fifth of the rain is linked to water that ERA5 doesn't explain.

**Where linearity breaks.** In the tagged moisture, only the clipping in `main` isn't linear, and it hardly acts: adding up two
halves of the Eiffel region gives an error of 7e-6. Tagging all rain in the domain gives 0.6%.
The limits on fluxes are not linear in the weather, but that doesn't matter for tracking. The linear model
needs no clipping: values stay between 0 and 1 by construction.

**Checks.** Dot-product test and forward/backward pairs (1e-12), finite differences for
all inputs, matrix against step, and single steps against the functions of `main` with random
extreme weather. I broke the physics in 16 ways. The first version of the tests missed several,
because ERA5 never reaches most limits. In the end, each of the 16 made at least one test fail.
**The reference output alone doesn't notice if the limit on the vertical flux or the exchange of excess water is removed.**

## Speed and memory

Eiffel, seconds. `main` as given in the fact sheet; mine measured once, including start and compilation.

| | `main` | CPU | GPU |
|---|---|---|---|
| Preprocessing | 48 | 17 | 18 |
| Tracking, scheme of `main` | 71 | 6.4 | 5.3 |
| of which reading / stepping / writing | | 1.7 / 3.0 / 0.7 | 2.0 / 0.6 / 0.8 |
| Tracking, linear model | | 9.8 | 6.2 |
| 429 regions together | (429 runs) | not measured | 48 |
| Derivative to 105 million inputs | impossible | not measured | 25 |
| Memory, tracking | 233 MB | 1.1 GB | 1.1 GB, and up to 2.2 GB on the GPU |

Preprocessing is mostly faster because it reads each file once, and compresses less (level 1
instead of 8; the files are 2% larger). Many regions gain about a factor 4 per region on the GPU, not more: memory speed is the limit.

## Size and dependencies

- Model with preprocessing for ERA5: about 790 lines (physics 318, time loops 164, files 147, preprocessing 155).
  The same parts of `main`: about 2200, but these also do CMIP, progress logs and more checks.
  Extra: running and command line 146, matrices and derivatives 155, demo 202, tests 380.
- Added, optional: `jax` and `lineax`. That's about 1 GB with all of `main`, and 5 GB with GPU support.
- `splineax` is only used in one optional test. It works, but see dead ends.

## What got easier

- One step function instead of two modules. Even without JAX: `main` backward is `main` forward with
  reversed fluxes, and rain and evaporation swapped. One function reproduces both.
- A complete budget: evaporation, edge, atmosphere and unexplained water add up to 100%, by derivation.
- Testing: exact identities say more than reference files.
- Of the known bugs, restart, periodic boundary, zero wind, units and integer pressure levels are gone (the units bug is kept on purpose in `--method main`).

## What got harder

- JAX asks for another way of thinking: no changes in place, `scan` instead of a loop, long error messages.
- Bugs can be subtle. My first transpose was 2% wrong, because it was per m2 instead of per kg. And
  derivatives were wrong on the CPU only, because rounding noise decided between two branches. Only independent tests showed this.
- Not included: CMIP and ARCO, regions that change in time, other calendars, downloading, figures of `main`.
  Global data wasn't tested; the periodic boundary only with a rotated small case.

## Dead ends

- **A stored matrix per day.** Numerical diffusion fills it: 1.1 GB per day for Eiffel, even after dropping
  small values (which loses 0.3% per day). Running the model for that day takes 0.01 s per region. Storing results for many
  boxes (429 here) does work: any region made of boxes is then a sum.
- **Letting unexplained losses take tagged water along**, without closing the balance. Correct on paper, but ERA5 noise then
  "explains" 72% of the Eiffel rain.
- **Steady state with average winds.** Solving takes under a second, but it gives 33% from evaporation for a box around eastern France,
  where the real sequence of weather, repeated forever, gives 38%. Averages lose the link between wind and rain.
- **splineax.** KLU and scipy give the same answer; scipy was as fast. `uv` installs a combination
  that fails on import with JAX 0.12, KLU is CPU only, and its Hippocratic licence is not a standard open source licence.
  **lineax** is good for GMRES without a matrix: 3 iterations for the repeated weather. For this domain, simply running a few more cycles also works.
- One GPU call of about a minute crashed on this computer. One call per day of data works.

## Answer to my question

*Correction after the discussion: at Eiffel's 480 s, most of the 12% difference and about 6 of the 20% unexplained water come from the wind limit in `main`, not from ERA5; with 240 s they are 3.8% and 15% (`discussion/timestep.py`).*

Forward and backward are one linear map, and `main` has it almost right. The difference between them
is not numerical noise. It measures how badly the water balance of the input closes. What this offers that
the current model can't do:

1. **Say how much of the answer rests on water that the data don't explain** (20% for Eiffel, with the forward scheme of `main`).
2. **Sources and destinations that agree exactly**, so that maps for all regions together form one consistent table, also for
   rain that evaporates and rains out again (14.0% of the evaporation rains out in the domain, 16.4% with repeats; a rough estimate for two weeks). *Correction after the discussion:* 16.4% is too high. With a store of water that keeps track of time, it is 14.2 to 15.7% (`discussion/recycling.py`).
3. **Sensitivity to every input at once.** 1% more evaporation gives 0.31 percentage points more from evaporation, not 0.43,
   because the corrected winds respond. More mixing (kvf 3 to 4) lowers it by 0.26 points (derivative: 0.33). This could
   turn uncertainty of ERA5 into uncertainty of the sources in one run, instead of an ensemble. I expect that, but didn't do it.
4. **Results without spin-up**, for weather that repeats.

What I can't say: that the closed result is *better*. The corrections are 5% (east-west) and 12%
(north-south) of the fluxes for Eiffel, 8% and 15% in the small case. The least-squares choice is a mathematical one, and nothing here compares with
observations or with a model that has a closed balance. That is the experiment to do next.

![Eiffel](docs/linear_eiffel.png)

## What I'd take to WAM2layers

1. **Report the unexplained water**, per run. A few lines in numpy; no change in results. A day.
2. **Test single steps with random extreme weather**, since the reference data can't protect the limits. Half a day.
3. **One step function for both directions**, in numpy. Removes the "mirror" work. A day or two; results stay the same.
4. **Close the balance** as an option in preprocessing: about 40 lines with `scipy.fft`. Changes results by about 12% in pattern,
   so it first needs a scientific check. A few days, plus that study.
5. **Several regions in one run.** Little work after 3.
6. **JAX as an optional engine**, for sensitivities and hundreds of regions. Most power, but also a heavy dependency that changes fast,
   for maintainers with little time. I would keep it as a separate package until someone needs it.

The days are guesses for a person who knows the code.
