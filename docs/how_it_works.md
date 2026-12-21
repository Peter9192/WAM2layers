---
file_format: mystnb
kernelspec:
  name: python3
---

# How the code fits together

This page shows which functions call which. The diagrams are made from the source code
each time the documentation is built (by `docs/callgraph.py`), so they show the code as
it is. They only show functions of WAM2layers; calls to xarray, numpy and other packages
are left out. Each box is a module.

The data flows from the raw data to the forcing data, and from the forcing data through
a `Simulation` to the output. Forcing data is a function of time that gives the
moisture and its fluxes in each layer; a workflow composes it from a few such functions.
On the fly, with a store to keep it in:

```{mermaid}
flowchart LR
    raw[(raw data: files, ARCO, ESGF)] --> fetch
    subgraph dataset[a dataset module]
        fetch --> fix
    end
    fix --> integrate
    integrate --> save
    store[(forcing store: folder or URL)] --> open_store
    open_store --> save
    save -.-> store
    save --> crop --> sim[Simulation] --> output[(output)]
```

```{code-cell} python3
:tags: [remove-cell]
import sys

sys.path.insert(0, ".")  # the docs folder, for callgraph.py
from callgraph import show, show_modules
```

## The modules

Which module calls which. The packages are `datasets` (raw data: `fetch` and `fix` per
dataset), `forcing` (making, keeping and reading forcing data), `model` (the numerics)
and `conventions` (names, the two-layer format and the checks), with the workflows,
the `Simulation`, the tagging region and the output at the top.

```{code-cell} python3
:tags: [remove-input]
show_modules(skip=["calendar", "monitoring", "analysis", "cli", "download"])
```

## The forcing data

`workflows.forcing_data` composes the forcing data as the config says. From the raw data
(`raw_data`), the dataset module (`era5`, `arco_era5`, `cmip6` or `ukesm`) reads the
variables as they are stored (`fetch`) and turns them into the variables that the
integration takes (`fix`). These are checked (`validate_input`) and integrated into
layers (`integrated`, `integrate_layers`). With a store in the config, `save` keeps
each day, or reads it from the store if it is there already (`check_settings` compares
the settings it was made with). Each dataset module has the same two functions, so
`raw_data` can call any of them; the diagram shows all of them.

```{code-cell} python3
:tags: [remove-input]
show("workflows:forcing_data", depth=4, skip=["profiling", "calendar"])
```

## Preprocessing

`wam2layers preprocess config.yaml` calls `preprocess`, which asks the forcing data
for the first time of each day (`fill_day`), so that `save` fills the store.

```{code-cell} python3
:tags: [remove-input]
show("workflows:preprocess", depth=2, skip=["profiling", "calendar"])
```

## Tracking

`wam2layers track config.yaml` calls `track`. That gets the forcing data, gives it to
a `Simulation`, and writes the output that `run` gives back at each output time. `run`
takes one `step` after another. A step gets the forcing for that time (`Interpolation`,
which interpolates between the input times), and splits the timestep where the wind is
strong (`substeps`).

```{code-cell} python3
:tags: [remove-input]
show("workflows:track", depth=3, skip=["profiling", "calendar", "__init__", "forcing_data"])
```

## One timestep

All the numerics are in `model/`, which uses only numpy. `step` limits the fluxes,
computes the vertical flux from the balance (`model/vertical.py`), and moves the tracked
moisture (`move`): horizontally with the chosen solver (`model/solvers/`, one module per
scheme, picked from the table `SOLVERS`), and between the layers.

```{code-cell} python3
:tags: [remove-input]
show("model/step:step", depth=3, skip=["__init__"])
```
