---
file_format: mystnb
kernelspec:
  name: python3
---

# Forcing data, step by step

The model is driven by forcing data: at each input time, the moisture in each layer of
the atmosphere, the moisture fluxes in each layer, and rain and evaporation at the
surface. On this page we make it ourselves from raw ERA5 data, one step at a time, with
the same functions that `wam2layers preprocess` and `wam2layers track` use. The results
are calculated when the documentation is built, and the checks on this page fail the
build if they are not true.

We use the example that is included in the source code: ERA5 on 22 model levels around
the Rhine basin, on 31 August 2022. The [next page](simulation.md) tracks moisture with
it.

```{code-cell} python
:tags: [remove-cell]
import logging
import os
import tempfile
import warnings

os.chdir("../..")  # the paths in the example start at the base of the repository
logging.disable()
warnings.filterwarnings("ignore")
```

```{code-cell} python
import matplotlib.pyplot as plt
import numpy as np

from wam2layers.config import Config

config = Config.from_yaml("tests/test_data/config_rhine.yaml")
config.raw_data
```

The raw data settings say which dataset it is, and where it is. Each dataset that
WAM2layers knows has a module in `wam2layers.atmosphere` with two functions: `fetch` reads
the variables as they are stored, and `fix` turns them into the variables that the
integration takes. Supporting another dataset means writing these two.

## Fetch: the data as it is stored

```{code-cell} python
from wam2layers.atmosphere import era5

time = config.tracking_start_date.replace(hour=12)
native = era5.fetch(time, config.raw_data.location, config.raw_data)
native
```

These are the ERA5 variables with their own names and units: humidity `q` and wind `u`
and `v` on model levels, surface pressure `sp`, and precipitation `tp` and evaporation
`e` as accumulations in metres since the previous hour, with evaporation negative.

## Fix: what the numbers mean

```{code-cell} python
fixed = era5.fix(native, config.raw_data)
fixed
```

Now the surface pressure is `ps`, rain and evaporation are fluxes in kg m⁻² s⁻¹ that are
both positive (dew, negative evaporation, counts as rain), and each model level has a
pressure difference `dp`, from the coefficients of the ERA5 levels. Together, the levels
span the whole atmosphere:

```{code-cell} python
np.testing.assert_allclose(fixed.dp.sum("level"), fixed.ps)
```

In one column, the moisture is mostly close to the surface:

```{code-cell} python
column = fixed.sel(latitude=50, longitude=6)
pressure = column.dp.cumsum("level") - column.dp / 2  # at the middle of each level
fig, ax = plt.subplots(figsize=(4, 4))
ax.plot(column.q * 1000, pressure / 100, marker="o")
ax.set(xlabel="specific humidity (g/kg)", ylabel="pressure (hPa)")
ax.invert_yaxis()
```

## Integrate: from levels to layers

```{code-cell} python
from wam2layers.forcing.integrate import integrate_layers

layers = integrate_layers(fixed, config.forcing_data)
layers.s.isel(time=0).plot(col="layer", cmap="Blues", figsize=(8, 3));
```

The integration sums the moisture of the levels in each layer, `s` in kg m⁻², and the
moisture flux, `fx` and `fy` in kg m⁻¹ s⁻¹. With two layers, the boundary is at model
level 111 (`level_layer_boundary`), about 72% of the surface pressure. Layer 0 is the
bottom one. Together, the layers hold all water vapour in the column:

```{code-cell} python
g = 9.80665
water_vapour = (fixed.q * fixed.dp / g).sum("level")
np.testing.assert_allclose(layers.s.sum("layer").isel(time=0), water_vapour, rtol=1e-5)
```

More layers only need other settings. Here, boundaries at 90%, 70% and 50% of the
surface pressure give four layers; the column above is now split like this:

```{code-cell} python
config.forcing_data.layer_boundaries = [0.9, 0.7, 0.5]
four = integrate_layers(fixed, config.forcing_data)
in_column = four.s.isel(time=0).sel(latitude=50, longitude=6)
fig, ax = plt.subplots(figsize=(4, 3))
ax.barh(in_column.layer, in_column)
ax.set(xlabel="moisture (kg/m²)", ylabel="layer (0 is the bottom)");
np.testing.assert_allclose(in_column.sum(), layers.s.isel(time=0).sel(latitude=50, longitude=6).sum(), rtol=1e-5)
config.forcing_data.layer_boundaries = None  # back to two layers
```

## Forcing data as a function of time

The model doesn't need all forcing data at once. It asks for it one input time at a
time: forcing data is a function `forcing_data(time)`. The steps above become such a
function by composing a few others:

```{code-cell} python
from wam2layers.atmosphere import raw_data
from wam2layers.forcing import store

raw = raw_data("era5", config.raw_data.location, config.raw_data)  # fetch, fix, check
on_the_fly = store.integrated(raw, config)  # integrate when asked
on_the_fly(time)
```

That is all the model needs. `wam2layers track` makes this function from the config
(`workflows.forcing_data`), and with a `store` in the config it adds one more step,
which keeps each day it passes on, and reads it from the store next time:

```{code-cell} python
folder = tempfile.mkdtemp()
kept = store.save(on_the_fly, folder, config)
kept(time)  # makes the whole day, writes it, and gives this time
sorted(os.listdir(folder))
```

A store can be opened later, also by others or from a server, without the raw data. It
says which settings made it:

```{code-cell} python
import json
import xarray as xr

with xr.open_dataset(f"{folder}/2022-08-31_fluxes_storages.nc") as day:
    print(json.dumps(json.loads(day.attrs[store.SETTINGS]), indent=2))
```

and opening it with other settings is an error, because the forcing data would not be
what the config says:

```{code-cell} python
config.forcing_data.level_layer_boundary = 100
try:
    store.open_store(folder, config)(time)
except ValueError as error:
    print(error)
```

The page [](simulation.md) gives forcing data like this to a `Simulation`.
