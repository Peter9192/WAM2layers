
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
data: set `dataset` under `raw_data` in the config. The tracking can integrate the raw
data into layers when it needs them (on the fly), so preprocessing is optional. To keep
the forcing data for next time, set a `store` under `forcing_data`; the tracking then
fills it as it goes. To fill it without tracking:

```
wam2layers preprocess config_file.yaml
```

where `config_file.yaml` is the path to your configuration file. It says where the raw
data are stored and what filename pattern they follow (`raw_data.location`), and for
which period to preprocess (`forcing_data.start_date` and `end_date`, by default the
tracking period). For more information, see [](./config) or
have a look at the example config file
[here](https://github.com/WAM2layers/WAM2layers/blob/main/example_config.yaml).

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
The `location` is by default the Zarr store of Google, and the raw data is retrieved
from the internet. Only ARCO-ERA5 pressure level data is currently implemented, and it
is on the Proleptic Gregorian calendar:

```yml
raw_data:
  dataset: arco-era5
  calendar: proleptic_gregorian
  input_frequency: 1h
  level_type: pressure_levels
  levels: [100, 200, 300, 400, 500, 550, 600, 650, 700, 750, 775, 800, 825, 850, 875, 900, 925, 950, 975, 1000]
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
The configuration for CMIP6 data is largely the same as for ERA5 data.
You can base your configuration file off the [ERA5 example config](https://github.com/WAM2layers/WAM2layers/blob/main/example_config.yaml).

However, for CMIP6 data you can format the `raw_data` section of the config file in
the following way (only the levels that humidity and both winds have are used):

```yml
raw_data:
  dataset: cmip6
  location: ./input_data/{variable}_*.nc
  calendar: standard  # or, for example, 'noleap'
  input_frequency: 6h
  level_type: pressure_levels
forcing_data:
  store: ./forcing_data
  start_date: "2012-05-02T00:00"
  end_date: "2012-08-01T00:00"
```

Future scenario runs are often not on a standard calendar; WAM2layers warns if the
calendar of the data differs from the one in the config.

### Negative humidity

Reanalyses and climate models sometimes have slightly negative specific humidity, a side
effect of their own numerics. In ERA5 it is rare and mostly in the upper troposphere: in
the Eiffel example, 0.02% of the cells at model level 80. Summed into two thick layers,
it cancels out. With thin layers (see `layer_boundaries`), a layer can hold negative
moisture, and the tracking then creates moisture from nothing: it shows up as large
gains in the log.

So the built-in preprocessing removes negative humidity before it sums the levels into
layers. In each column, going from the top down, a level with negative moisture is set
to 0, and the deficit is taken from the level below. The column total stays the same.
How much was moved is written to the log at the debug level. When you preprocess data
yourself, do the same, or use thick layers. The tracking warns about negative moisture
in the preprocessed data, with the number of cells in each layer.

## Preprocessing other datasets

If you want to use another dataset, you need to make sure that it follows the
same standards. To give you an impression, here is an example structure of a
preprocessed netCDF file:

```
Dimensions:    (time: 25, longitude: 321, latitude: 121)
Coordinates:
  * time       (time) datetime64[ns] 2021-07-01 ... 2021-07-02
  * longitude  (longitude) float32 -50.0 -49.75 -49.5 -49.25 ... 29.5 29.75 30.0
  * latitude   (latitude) float32 60.0 59.75 59.5 59.25 ... 30.5 30.25 30.0
Data variables:
    fx_upper   (time, latitude, longitude) float32 ...
    fy_upper   (time, latitude, longitude) float32 ...
    fx_lower   (time, latitude, longitude) float32 ...
    fy_lower   (time, latitude, longitude) float32 ...
    s_upper    (time, latitude, longitude) float32 ...
    s_lower    (time, latitude, longitude) float32 ...
    evap       (time, latitude, longitude) float32 ...
    precip     (time, latitude, longitude) float32 ...
```

This pre-processed dataset adheres to the following requirements:

- Data should be stored in netcdf files, one file per day.
- Precipitation and evaporation should both be positive
- The states (`s_upper` and `s_lower`) should be positive as well
- States are given in units of "kg m-2", fluxes in "kg m-1 s-1"
- `evap` and `precip` are given in units of "kg m-2 s-1"
- Latitude should be decreasing, time and longitude increasing.
- Longitude values are between -180 and 180 degrees.

```{note}
If you need help in pre-processing your data, please don't hesitate to reach
out, for example through
[GitHub](https://github.com/WAM2layers/WAM2layers/issues/new). We would also be
very grateful if you are willing to [contribute your code](../develop.md) so
others can benefit from it as well.
```
