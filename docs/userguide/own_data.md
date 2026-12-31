(own-data)=
# Use your own data

You can track with any data that has the wind, humidity, rain and evaporation. This page shows the
steps for a dataset that WAM2layers doesn't know yet. For these it does:

| | Levels | Time between two values | Account |
|---|---|---|---|
| `era5` | model levels, from the Climate Data Store (CDS) | 1 hour | [CDS](https://cds.climate.copernicus.eu/how-to-api) |
| `arco_era5` | pressure levels, from the cloud. Or model levels: `download_model_levels`, and then `era5.preprocess` | 1 hour | no |
| `merra2` | model levels | 3 hours | [NASA](https://urs.earthdata.nasa.gov) |
| `jra3q` | model levels | 6 hours | no |
| `cerra` | model levels, only Europe | 3 hours | [CDS](https://cds.climate.copernicus.eu/how-to-api) |

All of them work in the same way:

```python
import wam2layers as wam
from wam2layers.datasets import jra3q

period = "2021-07-10", "2021-07-15"
box = (-10, 40, 20, 60)  # west, south, east, north

jra3q.download(*period, box, "data/JRA-3Q")  # skips what is there
wam_input = jra3q.preprocess(*period, box, "data/JRA-3Q")

region = wam.load_region((5, 49, 8, 52), wam_input)
tags = wam.create_tags(region, wam_input, "2021-07-13", "2021-07-15")
output = wam.track(wam_input, rain=tags)
wam.plot_output(output, region)
```

The [scripts of the datasets](https://github.com/WAM2layers/WAM2layers/tree/main/src/wam2layers/datasets)
are examples to start from. Choose the one that is most like your data, and change it. For five of
them in one comparison, see
[`compare_reanalyses.py`](https://github.com/WAM2layers/WAM2layers/blob/main/scripts/compare_reanalyses.py).

## The steps

### 1. Read the data, with our names and units

You need the humidity `q` [kg kg-1] and the wind `u` and `v` [m s-1] on a number of levels, the
surface pressure [Pa], and the rain and evaporation [kg m-2 s-1]. Find out from the documentation of
your data:

- **Is a value for one moment, or an average over a period?** And is the time of an average the
  start, middle or end of that period? We need the end.
- **Is evaporation positive or negative?** We need it to be positive. If it is negative at night,
  that is dew: add it to the rain.
- **Is the rain a total or a rate?** Divide a total by the number of seconds. 1 mm is 1 kg m-2.
- **Is the wind to the east and north, or along the grid?** On a grid on a flat map, we need the wind
  along the rows and columns.

### 2. Add up all levels to two layers

Use `levels_to_layers` if your data has averages of levels that follow the terrain, with the
pressure at the top and bottom of each. Use `points_to_layers` for values at fixed pressures. Both
return the water in each layer, and its transport with the wind.

```python
from wam2layers.preprocessing import levels_to_layers

boundary = 0.72878581 * surface_pressure + 7438.803223  # Pa
layers = levels_to_layers(on_levels, top, bottom, boundary)
```

### 3. Take the average transport between two times

If the wind is for one moment, use the mean of the start and end of each interval. The transport
before the first time is then unknown. That's fine, because the tracking begins at the first time.

```python
fx = (layers.fx + layers.fx.shift(time=1)) / 2
fy = (layers.fy + layers.fy.shift(time=1)) / 2
layers = layers.assign(fx=fx, fy=fy, precip=rain, evap=evaporation)
```

### 4. Close the balance

Water also moves between the layers. That is not in your data, so it follows from the rest.

```python
from wam2layers.preprocessing import apply_conventions, close_balance, log_balance

wam_input = close_balance(layers)
```

### 5. Say where the data comes from

This goes with everything that you make from it: the output, the figures and the report. Look in the
licence for what it asks.

```python
credit = {
    "source": "My model, https://example.org",
    "references": "The paper to cite, with its DOI",
    "license": "CC BY 4.0, https://creativecommons.org/licenses/by/4.0/",
    "acknowledgement": "A text that you have to include, if the licence asks that",
}
wam_input = apply_conventions(wam_input, "My data", credit)
```

### 6. Check it

`check_input` finds many mistakes, such as a wrong unit. It gives an error if the tracking can't use
the data, and a warning for unusual values.

```python
wam.check_input(wam_input)
log_balance(wam_input)
```

`log_balance` shows how much water appears and vanishes without a cause in your data. If the wind or
the evaporation has the wrong sign, or the times are not right, this becomes larger. Try it: change the
sign of `fx`, `fy` or `evap` before step 4, one by one. If the balance then closes better, you found a
mistake.

It never closes completely, because we only know the wind at some times and places. This is how much
appears or vanishes for the reanalyses above, over Europe from 10 to 15 July 2021, in mm per day. It is
the average over all cells and intervals, without the sign. So water that appears in one cell and
vanishes in the next counts twice. For comparison, it rained 3.2 mm per day.

| | As it is | `fx` reversed | `fy` reversed | `evap` reversed |
|---|---|---|---|---|
| `era5` | 12.0 | 58.5 | 57.8 | 13.5 |
| `arco_era5` | 10.3 | 57.6 | 56.9 | 12.1 |
| `merra2` | 5.5 | 51.1 | 50.2 | 8.4 |
| `jra3q` | 8.7 | 42.6 | 42.9 | 10.3 |

## A grid on a flat map

Regional models often have a grid with rows and columns on a map, for example a Lambert projection.
You don't have to regrid them. Use `y` and `x` as dimensions, and give each cell its own `latitude`
and `longitude`. The first row is in the north, and the first column in the west. `cerra.py` is an
example.

The [report](./analysis) only works for grids with a latitude for each row.

## Choose the timestep

If the cells are small or the wind is strong, water moves too far in one timestep. The output has a
`flux_factor`: if it's below 1, the timestep was too long there, and we used only a part of the
transport. Choose a shorter `timestep` until it is 1 almost everywhere. In the example of the
reanalyses, 120 seconds is short enough for cells of 0.25 degrees.

## Add a dataset to WAM2layers

Is your data useful for others? Then make a script with `download` and `preprocess` with the same
arguments, and a small made-up sample in `tests/test_data/samples.py`. One line in
`tests/test_datasets.py` is enough to run all tests for it.
