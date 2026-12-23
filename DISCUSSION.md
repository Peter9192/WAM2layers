# Discussion: linear-jax

New numbers come from `discussion/timestep.py` (Eiffel, 3 minutes). "Misplaced" is the measure of right-answer.

## 1. What I'd steal

1. **right-answer: the choice "like its surroundings"** for water that doesn't close (`docs/right_answer/equations.md`). It makes
   forward and backward mirror images without touching the winds. Cost: values above 1 are then correct, so clipping must go.
2. **right-answer: the residual per hour** (`numerics/balance.py`). It showed me what is wrong with my idea, see 3. An hour of work.
3. **scale: the height of a cell from the latitude spacing** (`scale/grid.py`, line 17). I copied the mistake of `main`. Two lines.
4. **bmi: small cases with an answer you can check by hand** (`test_vertical_flux`, `test_keep_within_bounds`). They explain more
   than my random weather. Half a day.
5. **researcher: settings and a fingerprint of the data in each result.** With several schemes in one model you need this. Half a day.

## 2. Where I disagree

1. **right-answer: "for these equations the answer is known within about 1%".** Only after choosing what the unexplained water is.
   With the same donor cell scheme and steps of 60 s, that choice alone gives:

   | choice | source found | misplaced, against closed winds |
   |---|---|---|
   | winds corrected until it closes (mine) | 43.2% | 0 |
   | like its surroundings (`main` backward) | 42.4% | 4.7% |
   | untagged (`main` forward) | 37.3% | 2.8% |

   That is as much as all numerical errors of `main` together (5.4%), but it is number 6 on their list. I'd put the choice before
   third-order transport. *Changes my mind:* the same small spread between choices in a few other seasons and regions.
2. **simplify, five-packages and bmi: correct the vertical flux first.** Alone, it makes `main` less consistent: at 480 s, backward
   differs 15.7% from forward, instead of 11.9%. With 240 s it is 3.8%. right-answer also found that these errors compensate. So
   change the time step first, or both together. *Changes my mind:* another pair of boxes where this is the other way around; I only tried one.
3. **control-room: a live page needs a second version of the numerics.** JAX steps through Eiffel in 0.6 s on the same card, including
   compiling; their shader takes 0.25 s. A small Python server could answer a click without a mirrored step. I didn't build that. *Changes
   my mind:* if it must work without Python, or at 60 new frames per second.
4. **Round one: "JAX runs `core.py` as it is".** For tracking, yes. Not for derivatives, the only thing that numba can't give. There, rounding
   noise at a limit gave a derivative of 0.36 instead of 0, on the CPU only. *Changes my mind:* correct derivatives of `core.py`, checked
   with finite differences on CPU and GPU.

## 3. What I give up

- **"The difference between forward and backward measures how badly the input closes."** Mostly wrong for my own example. With steps
  of 240 s, the difference in `main` is 3.8%, not 11.9%. The rest comes from its wind limit at 480 s.
- **"20% of the rain rests on water that ERA5 doesn't explain."** It is 15%. The other 5 to 6 points are made by that same limit.
- **Closing the balance with winds only.** The north-south correction is 4% of the flux in most hours, but 44% from 9 to 10 and 42% from 21 to 22 UTC.
  If the ERA5 analysis jumps there, my model invents a wind for it. A separate source term is more honest at those hours.
- **"The linear model needs no clipping" sounded safer than it is.** It is right to 0.3% at 480 s, but at 1200 s 17% becomes unexplained,
  without any warning.
- My "12% other pattern" sounds twice as large as the 5% of others: theirs divides by two. On their scale it is 5.6%.
- **JAX as the engine of WAM2layers.** Numba (scale) is as fast on the CPU, uses a third of the memory, and is a smaller dependency. JAX is only
  worth it for derivatives.

## 4. What we found independently

- **Forward and backward are mirror images if the balance closes**: right-answer (on paper and in two models), five-packages (11 digits) and I.
- **The time step of the examples is too long**: right-answer, scale, researcher and round one.
- **One step for both directions**: everybody who rebuilt the model. Backward is forward with reversed fluxes, and rain and evaporation swapped.
- **`main` is slow because of xarray in the time loop**: simplify, five-packages, bmi, rust and round one, each with plain numpy.
- **The area of cells that aren't square is wrong**: scale and round one.
- **The stored Rhine input isn't what its reference was made with**: scale, control-room, researcher and I.
- **Reference data don't protect the limits**: at least six of us. Less independent: my instructions told me to try this.

## 5. If only three small PRs came out of all nine

1. **The storm test** (five-packages, `tests/test_tracking.py`). Only a test and two small files, and it makes every later change safer.
2. **240 s in the examples for 0.25°, and a clearer warning** (scale, right-answer, researcher). A few lines. Largest effect on results; runs take twice as long.
3. **Rain and evaporation in the vertical flux** (known bug). One line, new reference data and a release note. After 2, for the reason above.

## 6. Open choices for Peter

- What is water that the data don't explain: like its surroundings, untagged, or a source of its own in the figure?
- Must "from A to B" be the same number forward and backward? If yes, the first question has to be answered once, for both directions.
- Do the maintainers want to say something about published results with steps of 480 s or more at 0.25°?
- Is there a study that needs derivatives (which wind, which hour matters)? If not, JAX can stay in this branch.
