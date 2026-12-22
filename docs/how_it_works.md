---
file_format: mystnb
kernelspec:
  name: python3
---

# How the code fits together

WAM2layers works with three kinds of data, and does three things with them:

```{mermaid}
flowchart LR
    subgraph atmosphere [atmosphere data]
        direction TB
        ar[(server)] <--> al[(folder)] <--> am[AtmosphereData]
        ar --> am
    end
    subgraph forcing [forcing data]
        direction TB
        fr[(server)] <--> fl[(folder)] <--> fm[ForcingData]
        fr --> fm
    end
    subgraph output [output data]
        direction TB
        or[(server)] <--> ol[(folder)] <--> om[OutputData]
        or --> om
    end
    atmosphere -- preprocess --> forcing -- track --> output -- analyse --> fig[figures, numbers]
```

Each kind of data is kept in a folder, or on a server (the stores, the cylinders). Data
in memory is an object (the boxes) that gives the data at any time with `at(time)`. You
can read it from a server directly, or download it to a folder first, and read it from
there. For each kind of data, a module has the same functions to make such an object;
you never make one yourself:

|  | `wam2layers.atmosphere` | `wam2layers.forcing` | `wam2layers.output` |
|---|---|---|---|
| read a folder | `open_folder` | `open_folder` | `open_folder` |
| read from a server | `open_url` | `open_url` | `open_url` |
| copy from a server to a folder | `download` | `download` | `download` |
| as the config says | `from_config` | `from_config` | |
| made from the data before it | | `from_atmosphere` | `wam2layers.track.track` |
| write to a folder | (the dataset's own tools) | `.save` | `.save` |

The objects make their data when it is asked for, so `track(from_atmosphere(...))`
preprocesses on the fly, one input time at a time. With `.save` in between, each day
is kept, and read from the folder the next time.

The diagrams below show which functions call which. They are made from the source code
each time the documentation is built (by `docs/callgraph.py`), so they show the code as
it is. They only show functions of WAM2layers; calls to xarray, numpy and other
packages are left out. Each box is a module.

```{code-cell} python3
:tags: [remove-cell]
import sys

sys.path.insert(0, ".")  # the docs folder, for callgraph.py
from callgraph import show, show_packages

SKIP = ["monitoring", "calendar", "conventions", "is_url", "config/"]
```

## The packages

Which package calls which. The three kinds of data are `atmosphere`, `forcing` and
`output`; `track` and `analyse` are what you do with them. `model` has the numerics,
`stores` what the three kinds of data share about folders and servers, and
`conventions` the names, the file format and the checks.

```{code-cell} python3
:tags: [remove-input]
show_packages(skip=["calendar", "monitoring", "cli", "config/"])
```

## Preprocessing

`from_atmosphere` turns atmosphere data into forcing data. Each dataset is a module
with two functions: `fetch` reads the variables as they are stored, and `fix` turns
them into what preprocessing takes: the humidity and the wind at each level, with the
pressure at the top and bottom of the air it stands for. Everything that is special
about a dataset is in its `fix`, such as moving ERA5's negative humidity. What is left,
`to_layers`, is the same for every dataset: it adds up each level's share of each
layer. `AtmosphereData.at` calls the module of one dataset; the diagram shows all.

```{code-cell} python3
:tags: [remove-input]
show("forcing/__init__:from_atmosphere", depth=2, skip=SKIP)
```

## The forcing data that a run uses

`forcing.from_config` gets the forcing data as `forcing_data` in the config says: made
from the atmosphere data (above), or read from a folder or a server. With a store in
the config, `save` keeps each day, or reads it from the store if it is there already;
`check_settings` compares the settings that made it. `wam2layers preprocess` fills the
store without tracking: `preprocess` asks for each day (`fill_day`).

```{code-cell} python3
:tags: [remove-input]
show("forcing/__init__:from_config", depth=3, skip=SKIP + ["from_atmosphere", "select_subdomain", "forcing_variables"])
```

## Tracking

`wam2layers track config.yaml` calls `track.run`: it gets the forcing data, tracks the
moisture through it (`track`), and saves the output. `track` gives the forcing data to
a `Simulation`, which takes one `step` after another. Each step gets the forcing
during that step from the forcing data (`ForcingData.during`), and is split where the
wind is strong (`substeps`).

```{code-cell} python3
:tags: [remove-input]
show("track/__init__:run", depth=3, skip=SKIP + ["source", "ForcingData.crop", "add_time_bounds", "get_main_attrs", "file_name", "direction_of"])
```

## One timestep

All the numerics are in `model/`, which uses only numpy. `step` caps the fluxes where a
cell would run dry (`cap_outflow`), computes the vertical flux from the balance
(`model/vertical.py`), moves the tracked moisture horizontally with the chosen solver
(`model/solvers/`, one module per scheme, picked from the table `SOLVERS`) and between
the layers, and makes sure it fits in the column (`fit_in_column`).

```{code-cell} python3
:tags: [remove-input]
show("model/step:step", depth=2)
```
