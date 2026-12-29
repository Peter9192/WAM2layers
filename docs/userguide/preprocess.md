
(pre-processing)=
# Pre-processing

During the pre-processing step we make sure to convert the raw data into
something that the tracking script understands. This typically involves
accumulating the data into two layers, deriving moisture fluxes (which are
typically not included in standard model output) from variables that are
commonly available, and converting the data to the right units and a regular
grid if that isn't the case already.

## Built-in preprocessing functionality

WAM2layers comes with built-in preprocessing functionality for ERA5, ARCO-ERA5 and CMIP
data. You can use the following commands:

```
# Preprocess data using the wam2layers built-in functionality
wam2layers preprocess era5 config_file.yaml
wam2layers preprocess arco-era5 config_file.yaml
wam2layers preprocess cmip config_file.yaml
```

where `config_file.yaml` is the path to your configuration file. This file
should have settings on the date range for which you want to run the
preprocessing, and also about the location where the raw data are stored and
what filename pattern they follow. For more information, see [](./config) or
have a look at the example config file
[here](https://github.com/WAM2layers/WAM2layers/blob/main/example_config.yaml).

### Scripts

These commands read your configuration file, and then call a script. There is one for each
dataset, in
[`src/wam2layers/scripts`](https://github.com/WAM2layers/WAM2layers/tree/main/src/wam2layers/scripts):

- `era5_model_levels.py`
- `era5_pressure_levels.py`
- `arco_era5.py`
- `cmip6.py`

A script shows all steps from the original data to the input for the tracking, and explains
what is special about the dataset. You can also run it without a configuration file. In a copy of our
repository, with [uv](https://docs.astral.sh/uv/) to install what the script needs:

```
uv run src/wam2layers/scripts/era5_model_levels.py 2021-07-01 2021-07-15 --output wam_input
```

Use `--help` to see the options. To change other settings, such as the levels, copy the script
and edit the values at the top.

### Preprocess on the fly

Each script has a function `prepare`, that returns everything the tracking needs at a given
time. The tracking can call it directly, so that you don't need to store preprocessed files:

```python
from functools import partial

from wam2layers.scripts.era5_model_levels import prepare
from wam2layers.tracking.run import run_experiment

files = "era5/ERA5_{year}-{month:02}-{day:02}{levtype}_{variable}.nc"
run_experiment("config_file.yaml", get_input=partial(prepare, files=files))
```

This is useful to try something. If you track more than once with the same data, it is faster
to store the files.

### ARCO-ERA5

[ARCO-ERA5](https://github.com/google-research/arco-era5) is a version of ERA5 hosted
publicly by Google.
When you use this input data for the preprocessor, you don't need to download any files
to your computer. The input data will be pulled in on-the-fly.

However, there are some limitation to this. Due to the way the dataset is stored, all
latitude/longitude values, as well as all pressure levels are retrieved at a time.
You cannot download subsets of this data.

For this reason the preprocessor will *always download data for the entire globe*.
The pressure levels you specify in your config will be kept, any others are still
downloaded but "thrown away". For this reason you should generally pre-process
all pressure levels, as they are aggregated to two levels anyway.

```{tip}
If you and other people in your group/institute make use of this data, it could be
useful to store it somewhere where all of you can have shared access, and preprocess
the entire globe once.
```

#### Configuration

The configuration for ARCO-ERA5 data is largely the same as for ERA5 data.
You can base your configuration file off the [ERA5 example config](https://github.com/WAM2layers/WAM2layers/blob/main/example_config.yaml).

However, there are three differences.
The `filename_template` config entry is not used by the ARCO-ERA5 preprocessor
as the raw data is retrieved from the internet and is not stored on disk.
Only ARCO-ERA5 pressure layer data is currently implemented, so you will have
to set this in the configuration file:

```yml
level_type: pressure_levels
levels: [100, 200, 300, 400, 500, 550, 600, 650, 700, 750, 775, 800, 825, 850, 875, 900, 925, 950, 975, 1000]
```

Lastly, the ARCO-ERA5 data is on the Proleptic Gregorian calendar,
which you have to set in your configuration file:

```yml
calendar: proleptic_gregorian
```

### CMIP6

The WAM2layers preprocessor supports some input data from [CMIP6](https://pcmdi.llnl.gov/CMIP6/).
Data currently needs to come from the following MIP tables:

- [CMIP6_3hr](https://github.com/PCMDI/cmip6-cmor-tables/blob/main/Tables/CMIP6_3hr.json)
  - variables `hfls`, `pr`
- [CMIP6_6hrPlevPt](https://github.com/PCMDI/cmip6-cmor-tables/blob/main/Tables/CMIP6_6hrPlevPt.json)
  - variables `hus`, `huss`, `ua`, `uas`, `va`, `vas`
- [CMIP6_6hr_Lev](https://github.com/PCMDI/cmip6-cmor-tables/blob/main/Tables/CMIP6_6hrLev.json)
  - variables `ps`

A bash script that downloads these variables from the MPI-ESMI1.2 model is
available [here](https://github.com/WAM2layers/WAM2layers/blob/main/scripts/download_MPI_cmip_data.sh).

```{tip}
To search through the Earth System Grid Federation (ESGF) for models in CMIP6
that can also be used, you can use tools like ESMValTool and our [ESGF searcher](https://github.com/WAM2layers/search-esgf).
```

#### Configuration
The configuration for ARCO-ERA5 data is largely the same as for ERA5 data.
You can base your configuration file off the [ERA5 example config](https://github.com/WAM2layers/WAM2layers/blob/main/example_config.yaml).

However, for CMIP6 data you can format the 'preprocessing' section of the
config file in the following way (note that the pressure levels can differ between
different CMIP models);

```yml
# Preprocessing
filename_template: ./input_data/{variable}_*.nc
preprocess_start_date: "2012-05-02T00:00"
preprocess_end_date: "2012-08-01T00:00"
level_type: pressure_levels
levels: [5000, 25000, 50000, 60000, 70000, 85000, 92500]

input_frequency: "6h"
output_frequency: "1D"
```

If the data you use is not on a standard calendar (which is often the case
for future scenario runs), you will also have to configure the calendar
in the configuration file:

```yml
calendar: standard  # or, for example, 'noleap'
```

## Does the water balance close?

Not all changes in the amount of water have a cause in the input. In some columns of air,
water appears that wind, rain and evaporation don't explain, and in others it vanishes. This
residual is divided over both layers in proportion to their water, by the vertical flux.

The variable `residual` in the preprocessed files shows where and when this happens. After
each day, the preprocessing writes to the log how much it is:

```
Water balance of 2021-07-13, average over the domain in mm per 1h: 0.175 appears,
0.161 vanishes, net +0.0135. For comparison: 0.0948 rain
```

With hourly ERA5 data in Europe, it is normal that more water appears and vanishes than there
is rain. The two nearly cancel, so that the net amount is much smaller than the rain.

The numbers are larger if something is wrong with the input. For the day above, a north-south
wind with the wrong sign makes 1.12 mm appear and 1.31 mm vanish. Evaporation with the wrong
sign gives a net amount of +0.21 mm. Not every mistake is this clear, so also look at the data.

### Example: two weeks of ERA5

This is where and when water appears and vanishes in ERA5 over Europe and the Atlantic Ocean,
from 1 to 14 July 2021:

![Four panels about water that appears and vanishes: by longitude and time, on a map, by hour of the day, and by the size of the area and period over which we average](../_static/water_balance_eiffel.png)

- Water appears and vanishes in patches that travel with the weather. Most of it cancels in a
  larger area or a longer period. So single grid cells and hours are less certain than totals
  over a region or a few days.
- At 10 and 22 UTC the amounts are almost four times as large, and they don't cancel. That
  fits with the times at which ERA5 starts with new observations.
- Over mountains, a part stays in the same place. We don't know yet if that comes from ERA5 or
  from our calculation.

## Preprocessing other datasets

If you want to use another dataset, you need to make sure that it follows the
same standards. To give you an impression, here is an example structure of a
preprocessed netCDF file:

```
Dimensions:    (time: 25, layer: 2, longitude: 321, latitude: 121)
Coordinates:
  * time       (time) datetime64[ns] 2021-07-01 ... 2021-07-02
  * longitude  (longitude) float32 -50.0 -49.75 -49.5 -49.25 ... 29.5 29.75 30.0
  * layer      (layer) <U5 'lower' 'upper'
  * latitude   (latitude) float32 60.0 59.75 59.5 59.25 ... 30.5 30.25 30.0
Data variables:
    s          (time, layer, latitude, longitude) float32 ...
    fx         (time, layer, latitude, longitude) float32 ...
    fy         (time, layer, latitude, longitude) float32 ...
    fz         (time, latitude, longitude) float32 ...
    evap       (time, latitude, longitude) float32 ...
    precip     (time, latitude, longitude) float32 ...
    residual   (time, latitude, longitude) float32 ...
```

The easiest way to get there is to copy the script that looks most like your dataset, and
change the function `read`. Also check whether your data has values at one time or averages.

This pre-processed dataset adheres to the following requirements:

- Data should be stored in netcdf files, one file per day.
- Precipitation and evaporation should both be positive. Dew counts as precipitation.
- The states (`s`) should be positive as well
- The lower layer comes first
- States are given in units of "kg m-2", horizontal fluxes in "kg m-1 s-1", and `evap`,
  `precip` and the vertical flux `fz` in "kg m-2 s-1".
- States are values at their time label. All fluxes are averages over the interval that
  ends at their time label: with hourly data, the value at 06:00 is the average between
  05:00 and 06:00.
- The vertical flux is positive downward, and closes the moisture balance of both layers.
  It is missing at the edges of the domain, where not all neighbouring cells are known.
  `wam2layers.transport.calculate_fz` calculates it from the averages, and also returns how well the balance closes.
- The `residual` is optional: the tracking doesn't use it. It is the water that appears
  without a cause in the input, in "kg m-2 s-1".
- Latitude should be decreasing (from north to south), time and longitude increasing.
  The tracking relies on this order, and does not check it: if latitude is increasing,
  moisture moves south where the wind blows north.
- Eastward and northward fluxes are positive.
- Longitude values are between -180 and 180 degrees. If your region crosses the
  antimeridian, calculate the vertical flux before you split the region there.

Older versions of WAM2layers stored a variable per layer, such as `fx_upper` and `fx_lower`.
They have the horizontal fluxes at their time label instead of averages, and no vertical
flux.
You can still use such files. Then the averages are calculated during tracking, which is a
bit slower, but gives the same results. That is also an easy way to start with another
dataset.

The average over the first hour of a day needs the last data of the day before. If that is
not in the input data, the first value is missing, and you can track from the first time in
the preprocessed data.

If you use a file for the tagging region, it should have the same grid, in the same order.

```{note}
If you need help in pre-processing your data, please don't hesitate to reach
out, for example through
[GitHub](https://github.com/WAM2layers/WAM2layers/issues/new). We would also be
very grateful if you are willing to [contribute your code](../develop.md) so
others can benefit from it as well.
```


<!-- TODO: update this and make it work and look nice(r) -->
<!-- ## Data checking utilities

To aid in pre-processing, WAM2layers comes with some basic data checking
utilities. Specifically, the function `check_input` takes a single input file
(opened with `xarray`) as input and checks it against most of the requirements
enumerated above. You can use this to get some reassurance (or detect issues). -->
