# 3. How sure is the answer?

*How much of my result comes from choices in the model? And does another method give the same answer?*

```python
import wam2layers as wam

wam_input = wam.read_input(
    "input/{date}_fluxes_storages.nc", "2021-07-13", "2021-07-15"
)
region = wam.load_region("eiffel.shp", wam_input)
tags = wam.create_tags(region, wam_input, "2021-07-14", "2021-07-15")

runs = {
    "reference": wam.track(wam_input, rain=tags),
    "less mixing": wam.track(wam_input, rain=tags, mixing=1),
    "short steps": wam.track(wam_input, rain=tags, timestep=60),
    "less diffusion": wam.track(wam_input, rain=tags, scheme="mc"),
    "my own solver": my_solver.track(wam_input, rain=tags),
}
print(wam.compare(runs))
```

**Why this one.** It keeps the door open for other solvers, without making the main loop harder to read. There are two kinds:
- **Another scheme** only calculates `advect` in another way. That is a setting of `track`.
- **Another strategy** doesn't use our time loop at all: a precalculated matrix, parcels, or a graphics card. That is another function, that keeps to the same contract.

## Done when

1. The script runs as written. `my_solver` is an example of another strategy, on a page in the docs.
2. One set of tests runs for every solver, with one line to add a solver. Each has its own tolerance, written next to it:
   - all tagged water is somewhere, and there is never less than zero
   - a column without wind follows the exact solution (`test_column`)
   - a blob moves with the wind, and as far as it should (`test_distance`)
   - around the world, and across the edge of the grid (`test_around_the_world`)
   - one go is the same as two parts with `previous`
   - A back to B is the same as B forward to A
3. A new scheme is one function, one line where it is chosen, and one line in the tests.
4. Without `scheme`, results are identical to those of today, and tracking isn't slower.
5. `track_step` still reads as physics: no functions passed around, and no `if` for each scheme in the loop.
6. The docs say which schemes don't give the same answer in both directions, and how large that difference is.

## How far are we

Tried on 31 December 2026: two days of the Eiffel example, 14 July tagged, steps of 480 seconds. "Somewhere else" is the part of the origin that has to move to get the map of the reference.

| Run | Somewhere else |
|---|---|
| mixing 1, or 5, instead of 3 | 8.3%, or 3.8% |
| steps of 900 seconds | 7.1% |
| steps of 225 seconds, or 56 | 0.3%, or 0.5% |
| scheme `mc` instead of upwind, both with 225 seconds | 6.9% |

- **Settings work today.** Each run takes about a second.
- **Another scheme only works by overwriting `advect` in our module.** It took about a dozen lines, and was not tested any further. So the numerics are well separated, but there is no official way in.
- **Other strategies** exist on the branches `explore/*` and `council/*`, each with its own input and output.
- The tests of the physics call the command, not a function, so they can't run for another solver yet.

## Decide first

- **Which schemes?** Advice: upwind and one limited scheme (`mc`). More don't teach users much, and each has to be maintained.
- **Which strategy first?** Advice: the dynamic timestep. We want it anyway, it makes the limit on the flux unnecessary, and it is a small test of this contract. Then the matrix, that answers the question for every region at once.
- **May results in both directions differ with another scheme?** Advice: yes, if the docs say so. The default stays upwind.

## Steps

1. **The tests of the physics for any solver**, only for `track`. Point 2.
2. **Dynamic timestep**, if we choose it. See section 3 of `PLAN.md`.
3. **`scheme="mc"`.** Points 3 to 6.
4. **One other strategy as a page in the docs.** Point 1.

Needs `compare`, from step 1 of [workflow 2](2-several-reanalyses.md). Here all runs have the same grid, so this workflow adds a column to it: which part of the origin is somewhere else than in the first run.

## Not in this spec

More than two layers. Other solvers in the command line: who wants that, writes a script.
