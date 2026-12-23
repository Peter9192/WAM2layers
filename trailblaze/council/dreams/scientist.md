# The scientist's dream

## My ideal WAM2layers

A small library, no longer called WAM2layers, about one idea: **weather links the places where
water enters the air to the places where it leaves**. Two layers with `kvf = 3` is one guess about that link.

In a notebook I open the weather, pick some rain, and pass it to several *methods*: one well-mixed column, two
layers, eight layers, parcels, or my own mixing rule. Each gives the same kind of answer, in kilograms:
evaporation on a map, inflow through the edge, water already in the air, and **water that the data can't
explain**. Theory and results of tagged-water models go into the same table. My paper starts
with the spread between methods, not with one map.

Why: on Eiffel, `kvf` 0 instead of 3 misplaces 20% of the water, eight layers instead of two 17 to 30%, all numerics
about 5%. With `main`'s forward scheme, 20% of the rain comes from water that ERA5 doesn't explain; backward hides
it (linear-jax).

## What I gladly sacrifice

- The name, the command line, the YAML config and its upgrade.
- `backtrack` and `forwardtrack` as two models; `kvf` as a universal number.
- Preprocessing as a stage with its own files: layers belong to the method, not to the data.
- `losses` and `gains`, clipping, restart files, progress logs, downloads, and matching the old output.

## What must be true of the package

1. **A method is replaceable.** My own mixing rule takes at most 20 lines in my script, without
   subclassing or editing the package.
2. **The weather knows no method.** Its module imports nothing about layers or tracking, and keeps all levels.
   *Test: imports; one weather object serves one, two and eight layers.*
3. **One link, two directions.** Forward from A to B equals backward from B to A to 1e-9, without first
   "repairing" the weather. *Test: real ERA5.*
4. **Every kilogram has a name.** Origins add up to the rain, and unexplained water is one of them. *Test: sum to
   1e-9; unexplained above zero for ERA5.*
5. **Ideal weather is ordinary weather.** A few numpy arrays go through the same code as ERA5. *Test: no
   files, no config, a known answer.*

## What my script must show

- Rain on the Rhine (31 August 2022, 12 to 23 h), traced by five methods from the same raw data, one with my own mixing rule.
- Demands 3 and 4 for every method; for parcels, demand 3 within their own sampling error.
- Theory: with steady wind, and rain equal to evaporation, the share of rain that evaporated since the coast is
  `1 - exp(-E x / F)` (F is the moisture flux). The well-mixed column must match within 0.02 at 100 km. I
  calculated 0.009 for the donor cell scheme.
- One figure: a map per method, and the shares side by side.

**It fails** if evaporation has a wrong unit, unexplained water is hidden, the directions disagree, or my
mixing rule is silently ignored.

Nothing here shows that any method is right about the real atmosphere. That needs tagged water.
