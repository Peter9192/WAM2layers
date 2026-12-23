# Discussion: right-answer

"Elsewhere" is the part of the source that has to move (half of the sum of absolute differences). New numbers: `docs/right_answer/discussion_experiments.py` (Eiffel, 3 minutes).

## 1. What I'd steal

1. **linear-jax: the transpose test and the budget with "unexplained".** Its forward and backward pairs agree to 2e-15, mine to 0.3%. Cost: a day in numpy.
2. **scale: the cell area on grids that aren't square** (1.5 times too large for HadGEM3). I didn't notice this in `main`. A few lines.
3. **five-packages: the "storm" case**, made-up weather that reaches every limit. Half a day.
4. **simplify: one time loop in numpy.** A few days, mostly review.
5. **researcher: always show what isn't known** ("54% came from outside the domain"). Hours.

## 2. Where I disagree

**linear-jax: "close the balance first", by correcting the wind.** I repeated that correction in my scheme. From 9 to 10 and 21 to 22 UTC it is 17% (east) and 43% (north) of the flux; in other hours 2% and 4.5%. The input jumps then, probably because ERA5 starts a new assimilation window. So in those hours the method invents wind. But that explains little of its result: if I leave those hours alone, 4.5% of the source still moves, instead of 5.1%. It is not shown to be better, as its report says too.
*What would change my mind:* a model with tagged water in which the closed version is closer.

**researcher: 1, 0.5 and 0.25 degrees agree "within 1 to 2 percentage points".** But totals hide the map. Compared with third order on 0.25°:

| grid | donor cell: found | elsewhere | third order: elsewhere |
|---|---|---|---|
| 0.25° | 42.2% | 4.6% | 0 |
| 0.5° | 42.1% | 8.2% | 2.4% |
| 1° | 42.4% | 12.6% | 5.4% |

One degree is fine to learn with, not for a map in a paper.
*What would change my mind:* small numbers at 1° for other events.

**scale and researcher: a shorter time step as a repair on its own.** The map gets a little better (5.4 to 5.0% elsewhere), but the part from land goes from 30.1 to 29.3%, away from the converged 30.5%. Now one error hides another. Together with the vertical flux it is 29.9%. Numerical diffusion (4.6%) and `kvf` (9 to 20%) stay larger.
*What would change my mind:* cases where 240 s alone improves both.

**Round one: "the number of layers matters more than anything else".** With 8 layers, other mixing than `kvf` = 3 moves another 7 to 15% of the source. Thinner layers with the same `kvf` also mix less, so its comparison may change two things at once.
*What would change my mind:* runs with mixing that doesn't depend on the number of layers.

## 3. What I give up

- **numba as a condition.** rust measured 2.7 ms per step in numpy and 1.0 in numba (donor cell). For regional studies numpy is probably good enough.
- **A second scheme next to the old one.** In one numpy step for both directions, third-order transport is a small addition.
- **"Surroundings" as a silent default.** Like `main`, it hides 16.5% of the rain. It should be reported.
- **"Forward and backward differ 3%".** That was one pair of boxes. linear-jax finds 12% for Eiffel.
- **Omitted in my report:** tagging takes one time step too many. I copied it without saying so; researcher did say it.

## 4. What we found independently

- **The existing tests don't protect the limits**: at least five of us, by breaking the code.
- **E and P missing in the vertical flux** costs about 2% of the tracked evaporation: everybody who corrected it.
- **Forward and backward differ because the balance doesn't close**: linear-jax and I, with different methods. If all noise counts as unexplained, we both get 72%.
- **The wind limit acts too often at 480 s**: scale, researcher and I.
- **A better scheme moves 4 to 5%, and more layers about 20%**: round one and I.
- **Rain is half an hour late, which moves 0.5%**: round one and I.
- **The slowness is xarray in the loop, not Python**: rust, bmi, five-packages.

All branches agree with `main` within about 1e-6. That shows that we copied it well, not that it is right.

## 5. If only three small PRs came out of all nine

1. **Tests that reach the limits** (the storm, or my two columns). No change in results.
2. **E and P in the vertical flux**: one line, with my convergence test as evidence, and new reference data.
3. **Stop when the wind limit acts on many cells**, unless the user overrules it. At 1200 s, `main` finds 56% instead of 42%, with only a warning.

Third-order transport and one time loop are worth more, but aren't small.

## 6. Open choices for Peter

- Is water that the analysis adds tagged, untagged, or explained by other winds?
- What is `kvf` = 3 based on? Should studies report a range?
- Is the map or the total the main result?
- May default results change in version 3?
- Who can compare this with a model that has tagged water? None of us can say which answer is right.
