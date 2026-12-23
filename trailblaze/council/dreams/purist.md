# The purist's dream

## My ideal WAM2layers

There is one idea: **a table of moved water**. For each time step it says how many kg went from place to place.
Places are the cells of the air, the ground, the edge, and "unexplained" (what the weather data can't account for).
Divide the table by the water at the start, and you follow evaporation forward. Divide it by the water at the end,
and you follow rain backward.

You see one function: `track(weather, rain=where)` or `track(weather, evaporation=where)`. What you tag decides the
direction. Weather and result are plain xarray datasets. An extra dimension of
`where` is an extra tracer. An experiment is a script of ten lines.

```
wam2layers.py    the model: table, track     (at most 300 lines)
sources/         one short file per dataset, returning the same five variables
```

I tried it in a throwaway prototype on the preprocessed Rhine test data (41 x 41 cells, 23 hours):
the table took 45 dense lines, and tracking 0.2 s. All 1681 cells, each its own tracer, took 7 s.
The origin map differs 3% from the stored result of `main` (last six hours). I didn't try Eiffel or a globe.

## What I gladly sacrifice

- The YAML config, pydantic, the command line, old configs.
- `backtrack` and `forwardtrack`; the option `tracking_direction`.
- Regions, dates, domain and periodic boundary as options: they are selections, or follow from the longitudes.
- The classes for atmosphere, forcing and output; the store layer; restart files (`air` is the restart).
- `losses`, `gains`, clipping, and the limits on wind and vertical flux. If too much leaves a cell, the step is split.
- MPDATA and the choice of solvers, although upwind spreads water.
- Log files, profiling, the figure and download commands, dask distributed.

## What must be true of the package

1. The model is one file of at most 300 lines, and needs only numpy, scipy and xarray.
2. The time step exists once. No code asks for the direction, except to choose by which water to divide.
3. All tagged water has an address: the places add up to 100% within 1e-9, without clipping.
4. The model never reads, writes or prints. A new dataset changes no line of it.
5. One layer or ten, one tracer or a thousand: the same code, without a branch.

## What my script must show

- Where the rain came from, as a map and a budget that includes the unexplained part (20% here).
- Box to Rhine: the same kg from both ends, within 1e-9.
- Three known answers in made-up air: water that stays, water that rains out, and the distance it travels.

**It must fail** if backward tracking divides by the wrong water, water is clipped, rain is halved, or the south wind
is halved. I tried each on the prototype, and it did.

**It doesn't notice** a halved east wind or missing vertical mixing. Agreement between both directions
follows from the shared table: it doesn't show that the model is right.
