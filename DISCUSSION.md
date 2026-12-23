# Discussion: bmi

## What I'd steal

1. **One set of winds, many regions** (scale, `kernel.winds` and `kernel.move`). A region costs
   5–7 ms extra per global step; I needed a second tracker and 11 links. Cost: a dimension
   "region" in state and output, which BMI can't describe.
2. **`flows.reversed()`** (five-packages, `wherefrom/flows.py`). The step doesn't know the
   direction; mine still has a `sign`. Cost: hours.
3. **Reading in blocks** (researcher, `track.py`): 1.5 s against my 4.0 s. Cost: about 20 lines.
4. **The error budget** (right-answer). I spent an evening on 5e-5, while `kvf` moves 9–20% of the
   source. Cost: none.
5. **Settings inside every result** (researcher, `settings()`). BMI has no place for them. Cost:
   half a day.

## Where I disagree

1. **scale and researcher: warn about the time step.** `main` warns already. In the log of our
   Eiffel reference that warning appears 12 times, for about 9% of the grid, and we still use the run
   as reference. With 1200 s it finds 56% instead of 42%, also with a warning. So take the other half of
   their advice: a shorter step, or stop unless the user overrules it.
   *Would change my mind:* users who acted on the warning.
2. **linear-jax: 14.0% of the evaporation rains out, "16.4% with repeats".** `operators.cascade`
   takes evaporation divided by rain, over two weeks, as the part that evaporates again. So only
   new rain evaporates, even before it fell, and older soil water doesn't exist. The size of
   those stores decides the answer. With my land model, a box around France and all 14 days
   (`demo/recycling_range.py`), the extra rain is:

   | only new rain evaporates, while it lasts | skin 3 mm, soil 50 | skin 1, soil 50 | no skin, soil 50 | no skin, soil 300 |
   |---|---|---|---|---|
   | 6.6% | 5.7% | 4.8% | 2.6% | 0.6% |

   Region and method differ from theirs, so the percentages can't be compared, but their assumption
   is at the high end. *Would change my mind:* a run with observed soil moisture that comes close to it.
3. **five-packages: differences up to 6e-5 are "most likely rounding: I calculate in double
   precision".** The cell area isn't in double precision there. `cell_sizes` uses the coordinates
   of the file, which are `float32`; the same formula on them is up to 3e-5 off. Their Eiffel output
   also differs from mine by 5e-5. *Would change my mind:* the same
   difference after converting the coordinates.
4. **simplify: no config and no command line, as simplification.** Their own report says that the model
   doesn't depend on this choice. It moves work to users. *Would change my mind:* users who don't
   need YAML.

## What I give up

- **BMI as the spine.** My report said so; the others reach a step without files or configuration
  and don't need a standard for it.
- **The coupler, the servers, and Rust behind BMI.** rust steps Eiffel in 1.1 s, mine in 4.3 s.
- **"10% more rain" by recycling.** That was for evaporation of the first days only. For the
  whole period it is 0.6 to 6.6%, depending on stores that I guessed.
- I called the bug in the vertical flux new. simplify and five-packages found it too.

I keep one thing: tagging is an input that may change every step, and tracked rain is an output of
every step. That is enough to couple a land model, with or without BMI.

## What we found independently

A warning: we are copies of the same AI with nearly the same instructions, and the later
explorers were told about several bugs. Our agreement is weaker than that of nine people.

- **One step for both directions, on plain arrays.** Four versions in numpy (simplify,
  five-packages, bmi, researcher) track Eiffel in 8–18 s instead of 71.
- **Rain and evaporation vanish from the vertical flux**: simplify, five-packages and bmi.
- **Integer pressure levels**: simplify and five-packages.
- **480 s is too long for 0.25°**: right-answer, scale and researcher.
- **The balance of ERA5 doesn't close, and the two directions treat that differently**: linear-jax and
  right-answer.
- **Not independent**: that tests never reach the limits. I was asked to try exactly those mistakes.
- **"Not as the core"**: rust, control-room, linear-jax and bmi advise against their own idea.

## If only three small PRs came out of all nine

1. **Made-up cases for the limits**: vertical, horizontal, and excess water. Tests only, no change in
   results. Examples: bmi `tests/test_components.py`, researcher `tests/test_model.py`.
2. **Rain and evaporation in the vertical flux.** One line and new reference data, after a scientist
   agrees.
3. **A shorter time step**: 240 s in the examples for 0.25°, and an error that users can switch off if
   many cells are limited. After 2, because they change the land fraction in opposite directions
   (right-answer).

One step in numpy is worth more to maintainers, but isn't small.

## Open choices for Peter

- Does anybody want to follow moisture over several cycles, with a real land model? If not, a clean
  step is all that is needed from my branch.
- Water that ERA5 can't explain: report it, spread it over the known sources (backward, now), or
  change the winds (linear-jax)?
- How many limited cells are too many?
- Do users write Python, or fill in a config file?
