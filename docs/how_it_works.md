---
file_format: mystnb
kernelspec:
  name: python3
---

# How the code fits together

This page shows which functions call which, for the two main stages: preprocessing and
tracking. The diagrams are made from the source code each time the documentation is
built (by `docs/callgraph.py`), so they show the code as it is. They only show functions
of WAM2layers; calls to xarray, numpy and other packages are left out. Each box is a
module.

The two stages only meet through the preprocessed files on disk, and the config. That is
why there are two separate diagrams.

```{code-cell} python3
:tags: [remove-cell]
import sys

sys.path.insert(0, ".")  # the docs folder, for callgraph.py
from callgraph import show
```

## Preprocessing

`wam2layers preprocess era5 config.yaml` calls `prep_experiment`. For each time, it gets
the raw data (`raw_data`): the dataset module (`era5`, `arco_era5`, `cmip6` or `ukesm`)
reads the variables as they are stored (`fetch`) and turns them into the variables that
the integration takes (`fix`). These are checked (`validate_input`), integrated into
layers (`integrate_layers`), checked again (`check_input`) and written to a file per
day. Each dataset module has the same two functions, so `raw_data` can call any of them;
the diagram shows all of them.

```{code-cell} python3
:tags: [remove-input]
show("preprocessing/shared:prep_experiment", depth=3, skip=["profiling", "calendar"])
```

## Tracking

`wam2layers track config.yaml` calls `track`. That gets the forcing data, gives it to
a `Simulation`, and writes the output that `run` gives back at each output time. `run`
takes one `step` after another. A step gets the forcing for that time (`Interpolation`,
which interpolates between the input times), and splits the timestep where the wind is
strong (`substeps`).

```{code-cell} python3
:tags: [remove-input]
show("workflows:track", depth=3, skip=["profiling", "calendar", "__init__"])
```

## One timestep

All the numerics are in `step` in `tracking/core.py`, which uses only numpy. It limits
the fluxes, computes the vertical flux from the balance, and moves the tracked moisture
(`move`): horizontally with the chosen scheme, and between the layers.

```{code-cell} python3
:tags: [remove-input]
show("tracking/core:step", depth=3, skip=["__init__"])
```
