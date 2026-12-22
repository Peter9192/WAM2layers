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
WAM2layers knows has a module in `wam2layers.atmosphere` with two functions: `fetch`
reads the variables as they are stored, and `fix` turns them into the variables that
preprocessing takes. Supporting another dataset means writing these two.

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
both positive (dew, negative evaporation, counts as rain), and each model level knows
the air it stands for: the pressure at its top and bottom, `p_top` and `p_bottom`,
from the coefficients of the ERA5 levels. That is the one thing preprocessing needs to
know about the levels, whatever kind they are. Together, the levels span the whole
atmosphere:

```{code-cell} python
dp = fixed.p_bottom - fixed.p_top
np.testing.assert_allclose(dp.sum("level"), fixed.ps)
```

`fix` also does what this dataset needs to be right: ERA5 has slightly negative
humidity here and there, which it moves to the level below. In one column, the moisture
is mostly close to the surface:

```{code-cell} python
column = fixed.sel(latitude=50, longitude=6)
middle = (column.p_top + column.p_bottom) / 2
fig, ax = plt.subplots(figsize=(4, 4))
ax.plot(column.q * 1000, middle / 100, marker="o")
ax.set(xlabel="specific humidity (g/kg)", ylabel="pressure (hPa)")
ax.invert_yaxis()
```

## From levels to layers

```{code-cell} python
from wam2layers.forcing.layers import to_layers

layers = to_layers(fixed, config.forcing_data, model_levels=True)
layers.s.plot(col="layer", cmap="Blues", figsize=(8, 3));
```

This sums the moisture of the levels in each layer, `s` in kg m⁻², and the moisture
flux, `fx` and `fy` in kg m⁻¹ s⁻¹. With two layers, the boundary is at model level 111
(`level_layer_boundary`), about 72% of the surface pressure. Layer 0 is the bottom
one. Together, the layers hold all water vapour in the column:

```{code-cell} python
g = 9.80665
water_vapour = (fixed.q * dp / g).sum("level")
np.testing.assert_allclose(layers.s.sum("layer"), water_vapour, rtol=1e-5)
```

More layers only need other settings. Here, boundaries at 90%, 70% and 50% of the
surface pressure give four layers; the column above is now split like this:

```{code-cell} python
config.forcing_data.layer_boundaries = [0.9, 0.7, 0.5]
four = to_layers(fixed, config.forcing_data, model_levels=True)
in_column = four.s.sel(latitude=50, longitude=6)
fig, ax = plt.subplots(figsize=(4, 3))
ax.barh(in_column.layer, in_column)
ax.set(xlabel="moisture (kg/m²)", ylabel="layer (0 is the bottom)");
np.testing.assert_allclose(in_column.sum(), layers.s.sel(latitude=50, longitude=6).sum(), rtol=1e-5)
config.forcing_data.layer_boundaries = None  # back to two layers
```

## Forcing data at any time

The model doesn't need all forcing data at once. It asks for it one time at a time, so
forcing data is an object that gives the data at any time: `forcing.at(time)`. The
steps above become such an object with two functions, one for each kind of data:

```{code-cell} python
from wam2layers import atmosphere, forcing

raw = atmosphere.from_config(config)  # fetch, fix and check, when asked
on_the_fly = forcing.from_atmosphere(raw, config)  # and into layers
on_the_fly
```

Between the input times, `at` interpolates linearly; this is halfway between two hours:

```{code-cell} python
halfway = on_the_fly.at(time + (time.replace(hour=13) - time) / 2)
halfway.s.sel(latitude=50, longitude=6).values
```

That is all the model needs. `wam2layers track` makes this object from the config
(`forcing.from_config`), and with a `store` in the config it adds one more step, which
keeps each day it passes on, and reads it from the store next time:

```{code-cell} python
folder = tempfile.mkdtemp()
kept = on_the_fly.save(folder, config)
kept.at(time)  # makes the whole day, writes it, and gives this time
sorted(os.listdir(folder))
```

A store can be opened later, also by others or from a server, without the atmosphere
data. It says which settings made it, so it opens without a config:

```{code-cell} python
import json

from wam2layers import stores

again = forcing.open_folder(folder)
print(json.dumps(stores.stored_settings(again.at(time)), indent=2))
```

and opening it with a config that has other settings is an error, because the forcing
data would not be what the config says:

```{code-cell} python
config.forcing_data.level_layer_boundary = 100
try:
    forcing.open_folder(folder, config).at(time)
except ValueError as error:
    print(error)
```

The page [](simulation.md) gives forcing data like this to a `Simulation`.
