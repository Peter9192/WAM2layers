(own-data)=
# Use your own data

You can track with any data that has the wind, humidity, rain and evaporation on a regular grid. This page shows the steps. The
[scripts of the datasets](https://github.com/WAM2layers/WAM2layers/tree/main/src/wam2layers/datasets)
that WAM2layers knows follow the same steps. Choose the one that is most like your data, and change
it. What the result should look like is on the page about [](./preprocess).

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

It never closes completely, because we only know the wind at some times and places. See
[](./preprocess) for what is normal for ERA5.

## A grid on a flat map

Regional models often have a grid with rows and columns on a map, for example a Lambert projection.
You don't have to regrid them. Use `y` and `x` as dimensions, and give each cell its own `latitude`
and `longitude`. The first row is in the north, and the first column in the west.

The [report](./analysis) only works for grids with a latitude for each row.

## Choose the timestep

If the cells are small or the wind is strong, water moves too far in one timestep. The output has a
`flux_factor`: if it's below 1, the timestep was too long there, and we used only a part of the
transport. Choose a shorter `timestep` until it is 1 almost everywhere.

```python
output = wam.track(wam_input, rain=tags, timestep=300)
print(output.flux_factor.min().item())
```

## Write it to a file

With a file for each day, the command line can also use your data:

```python
from wam2layers.preprocessing import write_day

write_day(wam_input.sel(time="2021-07-01"), "preprocessed_data")
```
