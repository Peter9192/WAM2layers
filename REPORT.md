# The right answer: how wrong are we, and why?

## Demo

```sh
uv run --python 3.12 python -m wam2layers.numerics      # about a minute, from a plain clone
```

It tests four models on two cases with an exact answer, and runs all experiments on the small Rhine case. Optional, with the Eiffel data (add `--refine --layers` for everything, about 45 minutes):

```sh
uv run python -m wam2layers.numerics eiffel <folder with config-eiffel.yaml and preprocessed_data>
```

## The idea

Start from the equations ([equations.md](docs/right_answer/equations.md)) and keep three questions apart: does the code do what the scheme says, does the scheme solve the equations, and do the equations describe the atmosphere? Three models read the same input:

- **main**: a copy of its scheme with a switch for each ingredient. It gives the reference within 1e-5.
- **better scheme**: third-order transport, as many substeps as the wind needs instead of a wind limit, implicit vertical exchange, no clipping, any number of layers.
- **parcels**: a Lagrangian model with its own code, exact paths within a cell and exact random jumps between the layers.

Measures: the part of the rain with a known source, the part from land, the distance to the source, and **misplaced**: the part of the source that has to move to turn one map into the other.

## Structure

```mermaid
flowchart LR
  input[config + preprocessed data] --> case[case.py<br>everything in memory]
  exact[exact.py<br>known answers] --> case
  raw[raw ERA5] --> layers[more_layers.py] --> case
  case --> main[main_scheme.py<br>main, with switches]
  case --> scheme[scheme.py<br>better scheme]
  case --> parcels[parcels.py]
  case --> balance[balance.py]
  main & scheme & parcels --> budget[budget.py<br>one change at a time] --> measures[measures.py, figures.py]
```

All of it is in `src/wam2layers/numerics`. The normal command line is unchanged, except that zero wind no longer gives NaN.

## Results against the reference

**Code against scheme.** The copy of `main` differs at most 8e-6 (Eiffel) and 1.1e-5 (Rhine) from the reference, relative to the largest value; West Africa 1e-6. In a constant wind the functions of `main` give the exact answer of the donor cell scheme (a binomial distribution) to 1e-12. The code does what the scheme says.

**Scheme against equations.** Error on the finest of three grids, and the order of convergence:

| exact solution | main | main, vertical flux corrected | better scheme |
|---|---|---|---|
| solid-body rotation, tilted axis (0.5°) | 12% (0.9) | 12% (0.9) | 0.11% (2.7) |
| shear, exchange, rain, evaporation (0.25°) | **133% (0)** | 4.4% (1.0) | 0.009% (2.6) |

`main` does not converge in the second case, because of the known bug that divides E and P by the area. (That case has 20 mm/day of rain, much more than usual.) We expected order 3 for the better scheme in x alone; taking turns between x, y and vertical, and the limiter at the top of the blob, bring it to about 2.6.

![Convergence](docs/right_answer/convergence.png)

**Eiffel** (percentages of the tagged rain; misplaced is relative to the better scheme):

| | source found | from land | distance | leaves domain | misplaced |
|---|---|---|---|---|---|
| main, 480 s | 42.3 | 30.1 | 1051 km | 54.3 | 5.4 |
| main, 600 s (example config) | 43.6 | 31.4 | 1030 km | 52.8 | 7.7 |
| **main, 1200 s** | **56.1** | **38.2** | 990 km | 28.2 | **26.5** |
| better scheme | 42.6 | 30.5 | 1039 km | 54.1 | 0 |
| better scheme, cells divided in 4 x 4 | 42.6 | 30.5 | 1038 km | 54.1 | 0.6 |
| parcels, 2 million | 42.7 | 30.6 | 1038 km | 54.1 | 0.9 |

**Parcels and the better scheme agree.** We wrote down beforehand what we expected (section 7 of the equations) and tuned nothing. On the finest grid the difference is 0.56%, and sampling noise alone gives 0.53%. On finer grids donor cell also moves towards the parcels: 5.0, 3.0, 1.8% misplaced. So `main` is the one that is off, and for these equations the answer is known within about 1%. That says nothing about the equations themselves: both models share them.

![Maps](docs/right_answer/eiffel_maps.png)

### Error budget

Each row changes one thing on Eiffel. Changes are in percentage points of the rain.

| source of error | misplaced | from land | how measured | cheapest improvement, and its cost |
|---|---|---|---|---|
| **vertical mixing: `kvf`** 0, 1, 10 instead of 3 | 20, 9, 9% | +5.5, +1.7, −1.1 | better scheme | report a range of `kvf`: a few extra runs |
| **two layers** instead of 8 | 17–30% | +4 to +12 | raw ERA5 in 8 layers, 4 kinds of mixing | more layers: 10 times the computing time |
| what doesn't close: untagged instead of like its surroundings | 4.2% | −3.5 | better scheme | report it as a separate term: small |
| numerical diffusion (donor cell) | 4.6% | −0.7 | order 1 against 3 | third order: about 30 lines |
| wind limit at 480 s | 2.3% | +0.8 | main at 60 s, with and without | time step of 240 s: twice the steps |
| wind limit at 1200 s | 27% (all errors together) | +8 | main against better scheme | substeps, or an error instead of a warning |
| input every 6 h, or every 3 h | 5.3, 2.6% | −0.4, +0.1 | hourly input thinned out | use hourly data |
| input on 1°, or 0.5° | 5.4, 2.4% | +0.2, 0 | input averaged | none |
| rain from one layer only | 2.1–2.4% | ±0.3 | better scheme | none |
| E and P missing in vertical flux | 0.6% | −0.6 | switch in main | one line |
| rain and evaporation half an hour late | 0.5% | +0.1 | switch in main | a few lines |
| time step itself | 0.3% | +0.1 | main at 60 s, same wind limit | none needed |
| length of a degree | 0.1% | 0 | switch in main | one line |
| clipping; limit on vertical flux | 0% | 0 | switch in main | none needed here |

![Error budget](docs/right_answer/eiffel_budget.png)

- **Errors compensate.** Numerical diffusion, the wind limit and the vertical flux change "from land" by 0.6 to 0.8 points each, but all numerical errors together only by −0.4. The sum of the separate effects is also −0.4, so they add up well. But `main` is partly right by luck: if we only shorten the time step to 240 s, the map gets better (5.0% misplaced), while "from land" gets worse (29.3, against 30.5 for the converged answer).
- **Clipping** does nothing here, but it is close: the tagged fraction gets up to 0.98. With a tagged region that covers most of the domain and two weeks of rain, it removes 0.7% of the tagged water.
- **More than half of the rain (54%) leaves the domain**, so its source is unknown. For the land fraction, that matters more than any numerical error.

### Water balance

The input doesn't close: the residual is 13.5 mm/day (rms) per cell and hour, against 8.1 for rain and 3.0 for evaporation. Most of it cancels: 4.5 per day, 1.9 per day and 2°, 0.7 per day and 10°, and 0.15 on average over the domain. It is 3–4 times larger **from 9 to 10 and from 21 to 22 UTC**. That fits the start of a new 12-hour assimilation window in ERA5, when the analysis jumps; we did not verify this in other ways.

The vertical flux hides the part that differs between the layers: on those two hours it is 40% larger, and because mixing is `kvf` times this flux, noise in the input becomes mixing. It can't hide what doesn't close in the column. There we have to choose what water that is, and `main` chooses differently forward and backward: **its two directions are not each other's mirror image**. Between two regions in the Rhine case they differ 3% (with the vertical flux corrected). With the same choice they agree within 0.3%, on a fine grid.

### Do the tests notice mistakes?

`tests/numerics/break_the_code.py` makes 12 mistakes in a copy of the code. The new tests notice all of them. The existing tests of `main` miss two of the four in `main`: removing the limit on the vertical flux, and no longer moving excess water to the other layer. They do notice wind or vertical flux that is turned around.

## Speed and memory

Eiffel, preprocessing not changed (48 s). Wall time, one thread unless noted:

| | reading | stepping | memory | misplaced |
|---|---|---|---|---|
| main | 71 s together | | 233 MB | 5.4% |
| copy of main (numba) | 2.4 s | 22 s | 1.0 GB | 5.4% |
| better scheme | 2.2 s | **15 s** (10 s with 4 threads) | 1.0 GB | 0.6% (against its finest grid) |
| parcels, 100 000, 4 threads | 2.2 s | 13 s | 1.0 GB | 2.5% |
| parcels, 2 million, 8 threads | 2.8 s | 120 s | 1.0 GB | 0.9% |

So at equal cost, the better scheme is about nine times more accurate than `main`: donor cell on a 4 x 4 finer grid is still worse (1.6%) and takes 40 times longer. It takes larger outer steps (1200 s) and does substeps only as needed. The memory is all input at once; reading it bit by bit, as `main` does, is possible. Other programs were running, so expect these times to vary by some tens of percents.

## Size and dependencies

`numerics` has about 1800 lines, of which `scheme.py` 400 and `parcels.py` 260; tests 700. The tracking code of `main` has 950. Added: `numba`. Removed: nothing.

## What got easier

- Saying how large an error is: one switch, one row in the table.
- Tests with a known answer, instead of stored output only.
- Arbitrary time steps: no wind limit, no clipping, nothing to tune.

## What got harder

- A better scheme is harder to read than donor cell, and needs numba to be fast.
- The equations now ask for explicit choices (`kvf`, the residual) that used to be hidden.

## Dead ends

- Booking all water that appears in the balance as "unknown source": 72% of the rain. That mostly counts noise.
- We first thought that `main` forward and backward were mirror images if the tagged *fraction* ignores the residual in both. Both models showed the same 3% difference, which pointed to the mistake: it is the *amount* in one direction and the *fraction* in the other.
- One almost dry cell asked for 700 substeps with 8 layers. What leaves such cells is now limited (a millionth of all fluxes).

## Answer to my question

For a study like Eiffel, **the numerics of `main` are not the largest problem, unless the time step is too long**. They put about 5% of the source in the wrong place and change the land fraction by less than half a point, partly by luck. The vertical is the largest: `kvf` and the number of layers move 9–30% of the source, and the land fraction between 29% and 43%. All eight-layer runs give more rain from land and closer to the source than two layers with `kvf` = 3; two layers with `kvf` 0 to 1 come closer to them.

How sure are we?
- *Very sure*: the numbers for the numerics. Two independent codes, exact solutions, refinement.
- *Fairly sure*: vertical mixing dominates. It would take an equally large error elsewhere, in another season or region, to change that; this is one summer case.
- *Not sure*: that `kvf` should be lower. Eight layers did not converge either (4 to 8 layers still adds 2–3 points), use 22 of 137 model levels, and know nothing about convection. A 3D parcel model with the vertical wind of ERA5, or a model with tagged water, could change our mind.

## What I'd take to WAM2layers

1. **Do substeps, or stop, when the wind limit acts on many cells.** Now a step of 1200 s gives a wrong answer with only a warning. *Hours.*
2. **Correct E and P in the vertical flux, and advise 240 s for 0.25°**, together: they change the land fraction in opposite directions. *One line and some documentation, new reference data.*
3. **Advise a range of `kvf`**, and report the part that leaves the domain. *Documentation.*
4. **The tests with exact answers**, and the two for mistakes that nothing notices now. *A day; no dependency on the rest.*
5. **Third-order transport.** *Days: about 30 lines in numpy style, for the largest numerical error.*
6. **Report the residual**, and make the same choice forward and backward. *Days, and a discussion.*
7. **More layers as an option**, to study the largest uncertainty. *Weeks: file format and preprocessing.*
8. **The parcel model as a reference** for tests, not as a second product. *It has to be maintained.*

## What doesn't work, or wasn't tested

- The new models have no command line, output files, restart, shapefiles or moving regions. The periodic boundary is in the better scheme and the parcels, but not tested. Nor is anything global or near the poles.
- Forward tracking was compared on the small West Africa case only (23 hours): main is 5% misplaced, parcels 2.2%, mostly noise.
- The parcel model shares the equations and the reading of the input (section 5), so it can't reveal errors in those.
- Pressure levels and other data than ERA5 were not used. The finer grids were run just before a small simplification of the limiter, which changes 0.04%.
- Land comes from Natural Earth (public domain) at 0.25°, so coastal cells are land or sea.
- Correction after the discussion: like `main`, all models here tag one time step too many, just outside the event; and on grids that aren't square, the copy of `main` uses the right cell area, while `main` doesn't.
