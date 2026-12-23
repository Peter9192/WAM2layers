# Comparison of the second round: nine explorers, and round one as the tenth

Written on 23 December 2026. Nine agents each started from `main` (bf31f70) and took one question
to its extreme, isolated from each other. Then they read each other's work and that of round one,
and discussed. This page says what they agree on, where they differ, and what each choice costs.
**It has no verdict**: Peter draws the conclusions for `PLAN.md`.

Each branch has a `REPORT.md` and a `DISCUSSION.md`, and five have a `REPLY.md`. "Checked" means that
the main session repeated it, separately from the explorer. Percentages for Eiffel are one flood of
two weeks, unless stated otherwise.

## In short

1. **Something to decide before the next release.** The fix of the vertical flux (#542) is merged upstream.
   On its own, at 480 s, it makes forward and backward tracking differ *more*: 15.7% instead of
   11.9% (checked, one pair of boxes). The cause is another problem: the limit on the wind is too strict. Raising it from
   1/2 to 0.8 or 0.9 repairs that, without extra computing time. See "The wind limit" below.
2. **The model is slow because of xarray inside the time step**, not because of Python. Plain numpy
   tracks Eiffel in 8 to 18 s instead of 71.
3. **Nobody recommends their own extreme as the core**: not BMI, JAX, Rust, shaders or five packages.
   What they recommend is the same thing: one step on plain arrays, for both directions, that doesn't read or write.
4. **The numerics aren't the largest uncertainty.** `kvf` and the number of layers are.
5. **None of this shows that the model is right.** Everybody agrees with `main`, which shows that they
   copied it well. A comparison with a model that has tagged water would be needed.

## The ten, side by side

| | Question | Answer in one line | Eiffel: preprocess + track (`main`: 48 + 71 s) | Draft PR |
|---|---|---|---|---|
| simplify | the simplest code that does the same? | 230 lines for the model, if users write Python | 26 + 18 s | #27 |
| five-packages | what is useful to others? | only the tracking step; folders are enough | 38 + 18 s | #28 |
| bmi | what does a standard interface give? | coupling works; one thin class at most | (46) + 16 s | #29 |
| linear-jax | are forward and backward two models? | no, one, if the water balance closes | (17) + 6 s | #30 |
| rust | is a second language worth it? | not for speed | 3 + 2 s | #31 |
| control-room | what does a live front end need? | a step without side effects | - + (0.25 s on a graphics card) | #32 |
| right-answer | how wrong are we, and why? | numerics 5%, the vertical 9 to 30% misplaced | - | #33 |
| scale | what if the data is the bottleneck? | do less work first, then spread it | 19 + 6 s | #34 |
| researcher | which API do users want? | 15 functions around xarray, settings in every result | 25 + 8 s | #35 |
| round one | improve `main` step by step | one step, any number of layers, three kinds of data | - + 23 s (with split steps) | #26 |

Times come from my checks, or from the report (between brackets, and round one). They were measured at
different moments, so compare them roughly.

## What they agree on

**How strong is this?** Weaker than ten people agreeing. They are copies of the same AI with nearly the
same instructions. Several bugs were in their fact sheet, and I had asked them to break their code on purpose.
During the discussion, they had read each other's reports. The findings marked * had the least help.

- **One step for both directions, on plain arrays.*** Everybody who rebuilt the step did this.
- **xarray in the time loop costs most of the time.*** simplify, five-packages, bmi, rust, researcher, scale, round one.
- **The tests of `main` don't protect the limits.** You can remove the limit on the vertical flux, or
  stop moving excess water between the layers, and all tests still pass (checked). The same holds for the wind limit: with 0.8
  instead of 1/2, no test changes (checked).
- **The time step of the examples goes wrong at 0.25°.*** right-answer, scale, researcher, round one.
- **ERA5's water balance doesn't close, and `main` treats that differently in the two directions.***
  linear-jax and right-answer, with different methods.
- **`kvf` matters more than all numerics together.*** right-answer and researcher.
- **Compression level 1 instead of 8** gives files that are 2% larger, and saves about 14 s for Eiffel (checked). rust,
  linear-jax, scale, round one (already on `trailblaze`).

## The wind limit: where the discussion got furthest

`main` lets at most half of the water in a cell move per step (`tracking/core.py`, `1 / 2`). If the wind
is stronger, it is slowed down, so water moves too slowly. At 0.25° and 480 s this happens in 8% of
the cells for Eiffel. The effect on Eiffel, in water that ends up in another place than with a short step:

| step | 1/2 (now) | 0.8 | 1 | water created with 1 |
|---|---|---|---|---|
| 480 s | 2.3% | 0.2% | 0.2% | 0 |
| 600 s | 5.8% | 0.6% | 0.3% | 0.004% |
| 720 s | 10% | 1.8% | 0.9% | 1.8% |
| 900 s | 16% | 4.6% | 16% | 142% |

(The first two rows are checked with the original `main`, against 240 s. The others are from five-packages, against 60 s.)

How the opinions moved: most explorers first advised a time step of 240 s. five-packages showed that the limit
is the problem, not the step, and proposed 1. Then it found that 1 creates water, and went to 0.8. scale tested the globe
and advises 0.9. right-answer, linear-jax and simplify now also want the limit repaired first.

**Four ways to repair it:**

| | Change | For | Against |
|---|---|---|---|
| A | 1/2 becomes 0.8 or 0.9, and stop if the step is far too long | one number and a check; no extra computing time. There is a tested patch (five-packages, `discussion/wind_limit.patch`), checked on `main` | no guarantee: made-up cases can still create water. 0.8 rests on Eiffel, 0.9 on half a day of global data |
| B | Keep 1/2, advise 240 s | changes no code | twice the steps; users must act. `main` warns already, and we still used that run as our reference |
| C | Count what really leaves through the sides of a cell, and split the step where needed (round one, on `trailblaze`; right-answer does something similar) | any time step works | a larger change, after the shared step. Near the poles it needs an exception |
| D | Choose the time step automatically (researcher) | users needn't think | grids get different steps; on a whole globe the poles force 10 s |

A and C don't exclude each other: A can be in version 3, and C can come later.

**Not solved by any limit:** within 10 degrees of the poles, 11 to 47% is misplaced at 480 s and 0.25° (scale).

**When to stop.** simplify compared three signals in 159 runs. *Tracked movement that is held back*, more than 1%, works
best. The *number of limited cells*, which `main` uses, gives many false alarms. *Created water* alone misses most
wrong runs. The thresholds are choices, and the signal can come late in a run.

**The order matters.** Backward compared with forward, for the same two boxes (checked, 12 runs of the original `main`):

| | as it was | with #542 |
|---|---|---|
| 480 s, limit 1/2 | +11.9% | **+15.7%** |
| 240 s, limit 1/2 | +0.5% | +3.8% |
| 480 s, limit 1 | +0.4% | +3.8% |

I tested this with limit 1, not with 0.8 or 0.9. linear-jax and right-answer attribute the last 3.8% to the water balance of ERA5.
right-answer, simplify and linear-jax want both repairs in one release. control-room warns that the totals then
hide both: the rain that is traced goes from 42.3 to 42.4%, as if nothing happened. So the release note should list them separately.

## Where they differ, and the tradeoffs

**1. How do users start a run?** The largest difference, and a question about users, not code.

| | Who | Gains | Costs |
|---|---|---|---|
| Config file and command line | `main`, bmi, rust, scale, round one | old experiments can be repeated; no Python needed | about 950 lines in `main` (rust needs 183, with fewer checks) |
| Functions with arguments | researcher, simplify | notebooks; mistakes show up at once | old configs stop working |
| Both: functions, with a thin command line on top | what simplify and researcher now advise | both groups are served | two entrances to maintain |

None of the explorers asked a real user.

**2. Objects for data.** Round one has three classes (atmosphere, forcing, output). simplify and researcher use plain xarray
datasets with agreed names, and say that `sel`, `interp` and `to_netcdf` already do most of it. Classes may pay off
for preprocessing on demand, and for bad connections with half-filled stores.

**3. How to become fast.**

| | Eiffel, tracking | Extra | When it's worth it |
|---|---|---|---|
| numpy | 8 to 18 s | nothing | always |
| numba (scale) | 5 to 6 s | one dependency (190 MB) | years of global data, or a more accurate scheme |
| JAX (linear-jax) | 6 s | 1 to 5 GB of packages | derivatives, or hundreds of regions on a graphics card |
| Rust | 2 s | a second language, wheels for four platforms | a program without installation, or a web page |

scale and rust both moved towards "numpy first" in the discussion.

**4. How accurate should the transport be?** The present scheme spreads water: 4.6% of the source is misplaced.
right-answer's third-order scheme removes that, at the same computing time, but it needs numba and is harder to read. Round one
found about the same size with another scheme. Totals hide this: on a 1° grid the total is the same, while 12.6% is misplaced.

**5. Water that ERA5 doesn't explain.** Is it untagged (forward now), like its surroundings (backward now), or explained by
a correction of the winds (linear-jax)? The rain that is traced is then 37, 42 or 43%. There is no robust single
percentage of "unexplained water": it ranges from 9 to 79%, depending on the definition and the input. linear-jax gave up its correction of the
winds as a repair, because it invents wind at 9 and 21 UTC, where ERA5 probably jumps.

**6. Decades and the globe.** scale can do 40 years at 0.25° in about three days on a laptop, but this is extrapolated, and downloading 127 TB
takes a month. In the discussion it gave up that goal. What remains useful: many regions in one run (bmi, linear-jax and scale), and
output that proves how far a run got, so that it can continue after a crash.

**7. Something to show.** control-room (graphics card, a new region in a second) and rust (no server, 5 to 7 s) both work. Later,
control-room showed that 80 lines of plain JavaScript also do it, in 7 s. All of them repeat the physics in a second language,
or need Rust in the core. Both advise a separate demo with an owner.

**8. Coupling.** bmi can track rain that evaporates again. It gives up BMI as the spine, but keeps two rules that cost little:
the tagged region is an input that may change each step, and tracked rain is an output of each step.

## What each gave up

- **simplify**: no config and no command line, as advice. Its tests missed two mistakes.
- **five-packages**: separate packages; a wind limit of 1.
- **bmi**: BMI as the spine; 10% extra rain by recycling (0.6 to 6.6%).
- **linear-jax**: "the difference between forward and backward measures ERA5" (mostly the wind limit); JAX as the engine.
- **rust**: speed as a reason for Rust.
- **control-room**: the shader as the only way to be live.
- **right-answer**: 240 s as advice; its substeps on a globe.
- **scale**: 40 years at 0.25°; Zarr and numba as a first step; 240 s as the first repair.
- **researcher**: its own download code; one sentence with one number, without a range for `kvf`.

## Small PRs they would choose

Before the replies, each explorer chose three, from anybody's work:

| | Chosen by | Results change? | Status |
|---|---|---|---|
| Tests with made-up extreme weather | 8 as a PR of its own; scale together with the next one | no | not on `develop`. Examples: five-packages (`make_storm`), bmi (`tests/test_components.py`) |
| Rain and evaporation in the vertical flux | all 9 | Eiffel +1.9% tracked evaporation | **merged upstream** (#542), not released |
| Time step or wind limit | all 9: eight a shorter step, a stop or a clearer warning, and five-packages the limit | yes, unless only a warning | patch available, see above |
| Compression level 1 | scale | no | on `trailblaze`; still 8 on `develop` |

The next ones, often mentioned but not small: one step in numpy, and the settings inside every output file.

**Bugs that are still on `develop`:**
- **Cell area on grids that aren't square**: `main` uses the longitude spacing for the height of a cell. On the grid of HadGEM3
  (1.25 x 1.875°) the areas are 50% too large (seen in the code). Found by scale and round one; repaired on `trailblaze`.
- **Pressure levels stored as whole numbers** cut the decimals off the surface pressure. researcher finds up to 0.6% difference
  in the two-layer data. The code on `develop` still does this.
- **Tagging takes one time step too many** at the edge of an event (researcher, right-answer).
- **Rain and evaporation are used half an hour late** (right-answer, researcher, round one): 0.5% misplaced.

## What we don't know

- Whether any version is closer to the real atmosphere.
- Whether the Eiffel numbers hold elsewhere. Only the wind limit was also tried in other regions, for less than a day.
- What `kvf` should be. 0, 1 or 10 instead of 3 misplaces 20, 9 or 9%. Eight layers instead of two move 17 to 30%, and eight aren't enough either.
- CMIP: it runs in scale, but nobody has a result to compare it with.
- What real users want.

## Open choices for Peter

**For the next release (planned for the end of January)**
1. Does the wind limit go into the same release as #542? If not, forward and backward differ more than before at 480 s.
2. Which repair: 0.8, 0.9, a shorter step, or split steps right away?
3. Should a run with too long a step stop, unless the user overrules it, or only warn? From which value?
4. Was 1/2 chosen on purpose, for instance to leave room for the vertical flux? That is a question for Ruud, Imme or Chris.

**For the plan**

5. Which entrance do users need: a config, functions, or both? Can we ask a few of them?
6. Classes for the three kinds of data, or plain datasets with agreed names?
7. May results change in a 3.x release if that corrects a mistake? Which changes wait for version 4?
8. Is a more accurate scheme worth harder code? And numba?
9. Is 0.25° on the whole globe needed? This decides whether numba and Zarr are.
10. Does anybody want to own a web page, or a coupling with a land model? If not, both stay demos.

**For scientists**

11. What is `kvf` = 3 based on, and was it chosen while the vertical flux was wrong? Should papers report a range?
12. What is water that ERA5 doesn't explain, and should both directions treat it in the same way?
13. Who has a model with tagged water to compare with?
