# Changelog

All notable changes to this project will be documented in this file.
## Unreleased

### Added
- The preprocessing reports how well the water balance of the input closes, with a line per day in the log. A mistake in the input, such as a wrong unit or sign, often shows up there
- A page in the documentation about numerical diffusion, with a movie
- Tests for the physics of the tracking, with idealized cases where the answer is known, for moving tagging regions, and regression tests for all output variables
- The license is written in the new standard notation, because the old one stops working in 2027
- Support for Python 3.14 and 3.15. Python 3.11 is no longer supported
- `~` for your home folder works in all paths in the config file
- Locked dependencies and pinned GitHub Actions for CI, monthly checks of the newest dependencies and the links in the documentation, and a maintenance guide for core developers
- Ruff replaces black, isort and flake8, and CI checks the code style
- A script for each dataset (`wam2layers/datasets`) that shows all steps from the original data to the input for tracking. You can run it with or without a config file, and use it as an example for your own data
- You can do the tracking from Python without a config file: `from wam2layers.tracking import track`. It takes and returns xarray datasets, and all settings are ordinary arguments. What you tag decides the direction: `track(wam_input, rain=tags)` goes back to where the rain evaporated, and `evaporation=tags` goes forward. `wam2layers.io` reads and writes the files
- The output has a new variable `flux_factor`, that shows where the timestep is too long for the moisture flux. It replaces the files with the stability correction in the debug folder
- You can make the figures from Python, without a config file: `plot_input(wam_input, start, end, region)` and `plot_output(output, region)` in `wam2layers.analysis.visualization`. The first works as soon as you have some input, before any tracking. `read_output` in `wam2layers.io` reads an output file, as `track` gave it
- `wam2layers generate report` makes a web page about your results, that you can share as one file. It has an animation of the tagged water, maps to download, how much we found, and where the results come from. In Python: `create_report(outputs, "report.html", region)` in `wam2layers.analysis.report`
- Output files tell where they come from: the source of the input (it was "UNKNOWN"), the version and the settings, also without a config file. A new variable `lost` is the part of the `losses` that didn't leave the domain
- `check_input` verifies that preprocessed data follows our conventions, also if you made it yourself (`wam2layers.preprocessing`)
- Preprocessed CMIP6 files say which model, experiment and member they come from
- Preprocessed files say when values are valid, with `time_bnds` and `cell_methods`. They also have the `residual`: water that appears without a cause in the input. Files are about 10% larger

- `import wam2layers as wam` gives you all functions for a script, such as `wam.track` and `wam.load_region`
- All files and the report tell how they were made, and give credit to the makers of the data: `history` has a line for each step with all its settings, `references` what to cite, `license` the licence, and `acknowledgement` the text that it asks for. The report shows them too. `check_input` warns if they are missing
- `era5.download` in `wam2layers.datasets` gets ERA5 on model levels from the Climate Data Store, for a period and a box. Files that you have are skipped, so you can stop and continue. Install it with `pip install wam2layers[cds]`
- `arco_era5.download` and `arco_era5.preprocess` do the same for ERA5 on pressure levels in the cloud of Google, without an account
- `arco_era5.download_model_levels` gets ERA5 on model levels from the cloud of Google, in the same files as `era5.download`. Use `era5.preprocess` for them. It is a lot faster than the queue of the Climate Data Store
- `era5.preprocess` returns the input for the tracking in Python, without writing files: `wam_input = era5.preprocess(start, end, box, folder)`. The boundary between the layers can be a part of the surface pressure, also on model levels
- `jra3q.download` and `jra3q.preprocess` in `wam2layers.datasets` do the same for the Japanese reanalysis JRA-3Q, without an account
- `merra2.download` and `merra2.preprocess` in `wam2layers.datasets` do the same for the reanalysis MERRA-2 of NASA. You need an account
- `cerra.download` and `cerra.preprocess` in `wam2layers.datasets` do the same for CERRA, the regional reanalysis for Europe, on its own grid of 5.5 km
- A setting `clouds` for the preprocessing of ERA5 and ARCO-ERA5. Without it, only the water vapour counts
- You can track on a grid on a flat map, such as a Lambert projection, without regridding: then the dimensions are `y` and `x`, and `latitude` and `longitude` are maps. Only the report doesn't support it yet
- `wam.load_region` makes all tagging regions: from a box, a shapefile, a netCDF file, or any shape of shapely, such as a circle, or a region of the IPCC by name. A new page in the user guide has examples. It also works across the antimeridian. It warns if the region is not in your data, and stops if a shapefile has no latitudes and longitudes
- You can change any setting on the command line, without editing the config file: `wam2layers track config.yaml --timestep 300`. `--help` shows all settings of a command, with a description. A config file is no longer needed if you give all settings yourself
- `wam2layers visualize output` and `wam2layers generate report` only need the output folder: `wam2layers generate report output_folder`. They find the settings in the output files

### Changed
- The command line is made with cyclopts instead of click. All commands and config files still work, but the name of the config file should end with `.yaml` or `.yml`. The functions behind the commands are in `wam2layers.scripts`, with ordinary arguments instead of a config file
- Each command only needs its own settings in the config file. The figure of the input uses the calendar of the input instead of `calendar`, and the preprocessing of CMIP and ARCO-ERA5 no longer looks at `level_type`
- Paths in the output files and the report are as you wrote them, instead of always the full path. The settings in there are those of the tracking, no longer those of the preprocessing
- During tracking, there is one line about the progress for each output file. There is one warning at the end if the moisture flux was limited, instead of a new one each time it gets worse. The memory use is no longer reported
- The preprocessing now also calculates the vertical flux, and stores the average transport in each interval of the input. So the tracking only has to follow the tag. Files that were preprocessed with an older version still work and give the same results, with a warning. This may stop working in a future version, and tracking is faster with new files, so we recommend to preprocess your data again
- Preprocessed files have one variable for both layers, with a dimension `layer`: `fx` instead of `fx_lower` and `fx_upper`, and the same for `fy` and `s`. New is `fz`, the vertical flux. It is missing at the edges of the domain. Older versions of WAM2layers can't read the new files
- The preprocessing puts a region together that is split in two in the input, for example at the antimeridian, before it calculates the transport. It stops with an error if there are missing columns in the middle of the region
- If `preprocess_end_date` is only a date, that whole day is included. Before, it was only the first hour
- `wam2layers preprocess` uses the new scripts. Results are the same, except for rounding. They need hourly data for ERA5 and 6-hourly data for CMIP6, and warn if `input_frequency` is different. If you list all 137 levels of ERA5, the edges between them are now exact
- Tracking is more than twice as fast, with the same results
- The log tells the most memory used so far, after each file that the preprocessing and the tracking write
- The setting `kvf` is now called `mixing_factor`, in the config file, on the command line, in Python and in the output. Older config files, `--kvf` and older output still work
- Fewer dependencies: `dask`, `distributed` and `seaborn` are no longer installed with WAM2layers. If you use them in your own code, such as `xr.open_mfdataset`, install them with `pip install dask`
- `wam2layers download-from-config --protocol dap4` no longer stops. It warns that the files can have wrong values, so check them or use http
- `wam2layers track` warns if the input has missing values, unusual values (for example, in other units), or another order of the grid. Before, only the preprocessing did this. You get each warning once, also if it is the same every day
- The settings `input_frequency`, `calendar` and `periodic_boundary` are no longer needed, because they follow from the data. Older config files still work. If a setting is different from the data, you get a warning. Then we use the calendar and the interval of the data, but your setting for `periodic_boundary`. The preprocessing stops with a clear message if your data is not hourly (ERA5) or 6-hourly (CMIP6)
- `wam2layers.utils.tagging_region` and the notebooks that used it are gone. Use `wam.load_region` instead. Cells that are partly in a region now get a number between 0 and 1, instead of 0 or 1
- The outline of the tagging region in the figures and the report now goes around all cells that are at least partly in it. Small shapes didn't show before
- If a shapefile has more than one shape, all of them together are the tagging region. Before, it was only the first one, without a warning
- The last steps of the preprocessing need less memory for global data, with identical results: 2.3 instead of 3.6 GB at most for a day on a grid of 0.25 degrees, without reading the files
- If the file with the tagging region has another grid than the input, tracking stops right at the start, with a clear message
- If a tagging region moves, or if the tagging period starts or ends in between two times in the input, each interval of the input now has one tag. Before, it could change in every timestep. This changes results slightly
- Tracking with a moving tagging region is faster, because the file with the region is opened only once
- Forward and backward tracking now use the same code. In your own Python code, use `track` from `wam2layers.tracking`, or `run_experiment` from `wam2layers.scripts.track`
- The tracking gets the interval of the input from the preprocessed files, instead of from `input_frequency` in the config file. The figures don't use that setting any more either. The calendar also comes from these files, instead of from `calendar` in the config file
- The calculation of a timestep is split into short functions, such as `advect` and `redistribute`, that work with kg of water per grid cell. Results are the same, except for rounding
- The wind and the vertical flux are now averages over each interval of the input, such as an hour, instead of different in every timestep. Rain and evaporation already were. This makes the model easier to understand and to check. Results change slightly: in our example with hourly input, 0.8% of the sources end up elsewhere backward, and 0.3% of the rain forward. With 6-hourly input it is 2%
- The vertical flux now comes from the moisture flux before we limit it. Before, it was calculated again in every timestep, from the limited flux. This only matters where `timestep` is too long for the wind, but there it can be the largest change: with steps of 360 seconds on a global grid of 0.25 degrees, 5% of the sources end up elsewhere for three days of rain at middle latitudes
- If `timestep` doesn't fit in `input_frequency`, the timesteps become a bit shorter, so that a whole number fits: with hourly input, 480 seconds becomes 450 seconds. Before, a timestep could cover two intervals of the input. This changes the results slightly, but only if the timestep doesn't fit
- Tagging no longer includes one timestep before the start date (backward) or after the end date (forward). In our two test cases, 4 to 5% less moisture is tagged
- `wam2layers visualize input` shows four maps of the whole tracking domain: rain, evaporation, water and transport, with the outline of the tagging region. Before, it was one map of the rain or evaporation in the region
- The figure of the output fills the page, and its title says what it shows. `wam2layers visualize both` makes the figures of the input and the output, instead of a third one with both
- The figure of the output and the report use all output files in the folder, instead of those of the dates in the config file. If the files are from different runs, there is a warning, or an error if their periods don't follow each other. Choose the files with `--files`, such as `--files "backtrack_2021-07-*.nc"`
- There is a warning for settings in the config file that don't exist, for example because of a typing mistake. Older versions had `chunks` and `log_level`, that you can remove, and `event_start_date` and `event_end_date`, that are now `tagging_start_date` and `tagging_end_date`

### Removed
- The commands `backtrack` and `forwardtrack`, that only told you to use `track`
- The class `Config` (`wam2layers.config`), and pydantic. The settings are now ordinary arguments of the functions in `wam2layers.scripts`, such as `run_experiment` in `track.py`. Config files stay the same

### Fixed
- `write_output` stopped with an error if the times of your own input are those of numpy, such as in data that you just opened with xarray
- `close_balance` gave a wrong vertical flux for your own data if its first row is in the south. Our scripts already turned such data around
- `output_frequency: "1d"` works. It stopped with "Invalid frequency string provided", because xarray only knows `1D`
- If you stop `wam2layers download-from-config` halfway, it no longer leaves a file that looks complete but isn't
- The download scripts for ERA5 use the new name `total_evaporation` of the Climate Data Store. The old name still works now, but not for long
- `wam2layers visualize input` included one interval before the start of the tagging, so it showed more than we tag: 2% more rain in our example of the Eifel
- `wam2layers visualize output` couldn't find the output files if the tracking didn't start at a whole output period, such as at 1:00 with output every 6 hours
- A `tracking_domain` across the antimeridian now includes the columns exactly on its east and west edge, as other domains already did. So it can be up to two columns wider
- Tracking lost all moisture that reached the antimeridian (180°) if the input is a region that crosses it, unless you used a smaller `tracking_domain`. The grid cells also got the wrong size if the first column of the region was just west of the antimeridian. Output of such a region now has its columns from west to east, for example 179, 180, -179
- Rain and evaporation in preprocessed files no longer have the `standard_name` of the original variable, which called both an amount of evaporation
- A shapefile as tagging region now also works if the preprocessed data comes from a URL (OPeNDAP)
- If tracking started or ended between two times in the input, latitude and longitude could be swapped in the output. This only happened if longitude comes before latitude in the preprocessed files
- `wam2layers visualize input` always stopped with an error
- `wam2layers visualize output` stopped with an error if the tagging region moves, or if the tracking domain crosses the antimeridian
- `wam2layers visualize input` showed too little moisture for a moving tagging region if the file with the region has fewer times than the input, and a map of the whole globe if the tracking domain crosses the antimeridian
- Restarting from earlier output stopped with an error ([#309](https://github.com/WAM2layers/WAM2layers/issues/309))
- Two commands within the same second no longer overwrite each other's log file. The time in the name of the log file now includes microseconds
- If a download fails, the error page of the server is no longer saved as if it were data
- Broken links, commands, units and the interactive example in the documentation
- The setting `levels` was ignored for CMIP data, and all levels were used. If you use CMIP data, check that your config has the levels that you want, in Pa, or `All`
- Tagging regions made with `mask_with_regionmask` or `mask_with_shapefile` had the value 0.5 if you combined two regions, and could be the wrong region if the grid doesn't cover all of them
- `levels: All` stopped with an error for ERA5 on model levels and for ARCO-ERA5
- The tests no longer fail if the server of 4TU is down
- Outdated reference figures in the tests ([#535](https://github.com/WAM2layers/WAM2layers/issues/535))
- The tagging closure in the log added gained moisture instead of subtracting it, so it could be above 100%
- After a restart, the percentages in the log were wrong or infinite. They now include the tagged moisture that was in the atmosphere at the restart
- A grid cell without any wind made most of the output invalid (NaN)
- For ERA5 on pressure levels, the surface pressure was rounded down to whole pascals. This changes the preprocessed data by up to 0.6% in a grid cell
- Precipitation and evaporation were left out of the calculation of the vertical flux. This changes the results slightly ([#539](https://github.com/WAM2layers/WAM2layers/issues/539))
- Precipitation and evaporation were used half an input interval too late. With 6-hourly input, 6% of the rain was missing in our example of the Eifel; with hourly input 0.4%, but more if you tag only a few hours. You don't need to run the preprocessing again
- For CMIP data, dew was subtracted from precipitation instead of added. Preprocess the data again to correct this; for MPI-ESM1.2 it gives 1.5% more precipitation
- The figure of the output left out the last period of the simulation
- The time bounds in the output were wrong for periods that are not complete, such as the last one
- For CMIP data stored from south to north, as many models do, moisture moved north where the wind blows south, and the other way around. If you used such data, run both the preprocessing and the tracking again. A file with your tagging region should now also be from north to south
- With periodic boundaries, the vertical flux was not periodic. This changes the results of global runs slightly near the edge of the grid
- Grid cells had the wrong area if the spacing in longitude and latitude differs, as in many climate models. For HadGEM3 the area was 50% too large. Run the tracking again if you used such data

## Release v3.3.1 (2026-03-20)

### Added
- Downloading preprocessed data based on config file ([#507](https://github.com/WAM2layers/WAM2layers/pull/507))

## Release v3.3.0 (2025-10-22)

### Added
- OpenDAP example cases added ([#496](https://github.com/WAM2layers/WAM2layers/pull/496))
- support for using pre-processed data via OpenDAP ([#475](https://github.com/WAM2layers/WAM2layers/pull/451))
- updated reference to WAM2layers v3 paper
- release instructions template

### Fixed
- Invalid "correction" for deprecated frequencies in pandas which erroneously also changes monthly frequencies like MS to ms. ([#490](https://github.com/WAM2layers/WAM2layers/pull/490))
- Plot bounding box of tagged precipitation in output visualization cumulative sources file [#494]

## Release v3.2.2 (2025-03-28)

### Fixed
- publish to PyPI fixed ([#451](https://github.com/WAM2layers/WAM2layers/pull/451))

### Added
- reference to relevant study on WAM2layers sensitivity to various settings. ([#449](https://github.com/WAM2layers/WAM2layers/pull/449))
- small documentation/readme changes ([#448](https://github.com/WAM2layers/WAM2layers/pull/448))

## Release v3.2.1 (2025-03-14)

### Fixed
- Fix for incorrect staggering of periodic boundaries ([#443](https://github.com/WAM2layers/WAM2layers/pull/443)).

## Release v3.2.0 (2024-12-20)

### Added

- Windows instruction to the installation guide ([#392](https://github.com/WAM2layers/WAM2layers/pull/392)).
- support for preprocessing CMIP data ([#401](https://github.com/WAM2layers/WAM2layers/pull/401)).
- experimental support for parallel preprocessing ([#401](https://github.com/WAM2layers/WAM2layers/pull/401)).
- config file documentation expanded ([#398](https://github.com/WAM2layers/WAM2layers/pull/398)).
- support for preprocessing ARCO-ERA5 data ([#401](https://github.com/WAM2layers/WAM2layers/pull/401)).
- longitude shifter to preprocessing that ensures all longitude values are in the range (-180, 180) ([#401](https://github.com/WAM2layers/WAM2layers/pull/401)).
- support for passing a shapefile as tagging_region, instead of a netCDF/bounding box ([#431](https://github.com/WAM2layers/WAM2layers/pull/431)).

### Changed

- input data to the tracking code is now assumed to have longitude values between -180 and 180 degrees ([#401](https://github.com/WAM2layers/WAM2layers/pull/401)).
- Update README: add reference to v3 paper preprint, add quickstart, and update flowchart for getting help.

### Fixed

- Patch for bug in meridional advection not accounting for decreasing grid cell size towards poles ([#320](https://github.com/WAM2layers/WAM2layers/pull/320)).
- In simulations with periodic boundaries, stagger the flux to the exterior edges as well ([#426](https://github.com/WAM2layers/WAM2layers/pull/426)).
- support for ERA5 data from new CDS ([#429](https://github.com/WAM2layers/WAM2layers/pull/429)).

## Release v3.1.0 (2024-06-21)

### Changed

- The user guide has been restructured [#367](https://github.com/WAM2layers/WAM2layers/pull/367)
- The example config has been updated [#371](https://github.com/WAM2layers/WAM2layers/pull/371)
- Added config options to allow for specifying the layer boundary during preprocessing [#391](https://github.com/WAM2layers/WAM2layers/pull/391).
- The preprocessing module has been restructured to allow for easier implementation of new datasets [#391](https://github.com/WAM2layers/WAM2layers/pull/391)

### Fixed

- Fixed bug in treatment of periodic boundaries ([#379](https://github.com/WAM2layers/WAM2layers/pull/379)).
- Pressure level (ERA5) data can be preprocessed again [#387](https://github.com/WAM2layers/WAM2layers/pull/387)

## Release v3.0.0 (2024-04-05)

### Added

- Updated the visualization: more generic for forward and backward tracking ([#318](https://github.com/WAM2layers/WAM2layers/pull/318)).
- Add difference plots to the regression tests (`test_workflow.py`). The plots are uploaded as "artifacts" on Github Actions for easy inspection ([#319](https://github.com/WAM2layers/WAM2layers/pull/319)).
- Added an export to file method for the configuration object (`wam2layers.config.Config`) to allow for easier testing of the command line interface ([#320](https://github.com/WAM2layers/WAM2layers/pull/320)).
- Added a regression test for the forward tracking workflow ([#320](https://github.com/WAM2layers/WAM2layers/pull/320)).
- Added support for Python 3.12 ([#333](https://github.com/WAM2layers/WAM2layers/pull/333)).
- Adopted [NEP-29](https://numpy.org/neps/nep-0029-deprecation_policy.html) as version support policy ([#333](https://github.com/WAM2layers/WAM2layers/pull/333)).
- The output files now contain many attributes for easier interpretation ([#334](https://github.com/WAM2layers/WAM2layers/pull/334)).
- Publishing of the package to the Python Package Index ([PyPI](https://pypi.org/)) is now automated with a Github Actions workflow ([#342](https://github.com/WAM2layers/WAM2layers/pull/342)).
- You can now view the version of wam2layers by running `wam2layers --version` ([#352](https://github.com/WAM2layers/WAM2layers/pull/352)).
- Added a debug flag to the CLI: `wam2layers --debug`. This will make debug level statements be printed to the terminal as well ([#354](https://github.com/WAM2layers/WAM2layers/pull/354)).

### Removed

- Support for Python 3.8 has been removed. This is in line with the new policy ([following NEP-29](https://numpy.org/neps/nep-0029-deprecation_policy.html)) ([#333](https://github.com/WAM2layers/WAM2layers/pull/333)).
- The CLI command to generate snapshots was removed. This was deemed to unstable for a V3 release ([#362](https://github.com/WAM2layers/WAM2layers/pull/362)).

### Fixed

- Fixed a bug in the profiler's `track_stability_correction` method ([#325](https://github.com/WAM2layers/WAM2layers/pull/325)).
- Log message about "lost moisture" no longer includes boundary losses. Instead,
  there is a separate log message for "boundary transport"
  ([#343](https://github.com/WAM2layers/WAM2layers/pull/343))
- Fixed a bug in the calculation of losses and gains for backtrack, where the moisture was compared to the wrong reference state ([#355](https://github.com/WAM2layers/WAM2layers/pull/355)).
- The calculated gains are now absolute fields instead of relative to the reference field ([#355](https://github.com/WAM2layers/WAM2layers/pull/355)).

### Changed

- The workflow tests use a temporary directory managed by pytest and the user's operating system, to avoid the `/tmp` folder polluting the workspace ([#320](https://github.com/WAM2layers/WAM2layers/pull/320)).
- The workflow tests now make extensive use of pytest's [fixtures](https://docs.pytest.org/en/8.0.x/explanation/fixtures.html), which will make future test writing easier ([#320](https://github.com/WAM2layers/WAM2layers/pull/320)).
- The `kvf` parameter can now be a floating point number instead of an integer ([#320](https://github.com/WAM2layers/WAM2layers/pull/320)).
- The stability correction warning will now occur only when 10% more of the grid is corrected compared to last warning, or the correction factor is 10% stronger ([#332](https://github.com/WAM2layers/WAM2layers/pull/332)).
- The output files now contain a time dimension (incl. the coordinate) ([#334](https://github.com/WAM2layers/WAM2layers/pull/334)).
- The package version is now defined in `src/wam2layers/__init__.py` ([#334](https://github.com/WAM2layers/WAM2layers/pull/334)).
- The command line interface for tracking has changed. Tracking experiments are now started by doing `wam2layers track config.yml`. The tracking direction is retrieved from the new configuration entry "tracking_direction" ([#338](https://github.com/WAM2layers/WAM2layers/pull/338)).
- The configuration parameter "target_frequency" has been renamed to "timestep". Also, under the hood, it is applied in a different location, closer to the core computations. This makes it easier to see the relation between the formula "on paper" and the implementation in the code ([#346](https://github.com/WAM2layers/WAM2layers/pull/346)).
- The tests on Github Actions now use base python, not micromamba ([#351](https://github.com/WAM2layers/WAM2layers/pull/351)).
- The units with which WAM2layers calculates internally are changed from m3 to kg/m2. This saves some unit conversions, makes it easier to see the relation between the equations and the code, and makes it easier to interpret the output and intermediate states. Visualization functions no longer need to convert back to kg/m2 ([#356](https://github.com/WAM2layers/WAM2layers/pull/356)).
- The preprocessed data now mostly follows the CF-1.6 convention for netCDF files ([#363](https://github.com/WAM2layers/WAM2layers/pull/363)).
- The output data now follows the CF-1.6 convention for netCDF files ([#363](https://github.com/WAM2layers/WAM2layers/pull/363)).

## Release v3.0.0-beta.6 (2023-12-22)

### Added

- Add information about losses to profiling and screen messages | losses and gains as output data ([#305](https://github.com/WAM2layers/WAM2layers/pull/305)).
- Add forward tracking possibility including small bugfix in backtrack ([#289](https://github.com/WAM2layers/WAM2layers/pull/289)).
- Add tests for preprocess and backtrack workflow ([#265](https://github.com/WAM2layers/WAM2layers/pull/265)).
- Add tests for visualize workflow ([#271](https://github.com/WAM2layers/WAM2layers/pull/271)).
- Add `pre-commit` to check and fix code with `black` and `isort` formatter ([#273](https://github.com/WAM2layers/WAM2layers/pull/273)).
- Add additional documentation and doctest for vertical advection terms ([#274](https://github.com/WAM2layers/WAM2layers/pull/274)).
- Copy config yaml file to output path ([#249](https://github.com/WAM2layers/WAM2layers/pull/249)).
- Add forward tracking ([#289](https://github.com/WAM2layers/WAM2layers/pull/289))
- Support for time-dependent tagging region ([#297](https://github.com/WAM2layers/WAM2layers/pull/297))
- tagging_region can be specified as a bounding box ([#297](https://github.com/WAM2layers/WAM2layers/pull/297))
- tracking_domain can now be used to subselect preprocessed data ([#297](https://github.com/WAM2layers/WAM2layers/pull/297))

### Removed

- Remove example test floodcase from CI ([#265](https://github.com/WAM2layers/WAM2layers/pull/265)).
- Chunks argument in config ([#290](https://github.com/WAM2layers/WAM2layers/pull/290))

### Fixed

- The "analyse output" command now excludes the first timestep when it looks for output files, as it is usually not present in backtrack output ([#266](https://github.com/WAM2layers/WAM2layers/pull/266)).
- A long-existing bug in the calculation of vertical fluxes, effectively changing the direction of the vertical flux ([#274](https://github.com/WAM2layers/WAM2layers/pull/274)). Also use the _new_ state in the error correction term `S_1 / S_T * err_T`
- Log files are now saved to the output path, instead of the current working directory ([#291](https://github.com/WAM2layers/WAM2layers/pull/291))

### Changed

- There's now a dedicated function to compute the advection term. This makes it easier to apply different solvers. Padding is added to the edges of the domain, and boundary losses are added to e-track at the edges of the domain ([#266](https://github.com/WAM2layers/WAM2layers/pull/266)).
- Seperated the vertical advection and dispersion terms: dispersion is modelled as `kvf * abs(Fv) * dS/dz` ([#274](https://github.com/WAM2layers/WAM2layers/pull/274)).
- Splitted the backtracking module, moving functions to separate io, core, and preprocessing.shared modules ([#274](https://github.com/WAM2layers/WAM2layers/pull/274)).
- `region` renamed to `tagging_region`; `track_start_date` to `tracking_start_date`; `track_end_date` to `tracking_end_date` ([#297](https://github.com/WAM2layers/WAM2layers/pull/297))

## Release v3.0.0-beta.5 (2023-07-21)

### Added

- flowchart for users on the readme
- Improved templates of discussion forum
- source-region designer

### Removed

- Old preprocessing script from EC-Earth

### Fixed

- pydantic issue
- python versions >3.9 accepted
- last time step is outputted (but with name of 00.10)
- Output filenames now also include hours and minutes

## Release v3.0.0-beta.4 (2023-04-21)

### Added

- Documentation for developers ([#172](https://github.com/WAM2layers/WAM2layers/pull/172))
- Check that dates are in correct order ([#204](https://github.com/WAM2layers/WAM2layers/pull/204))

### Removed

- EC-Earth preprocessing script ([#195](https://github.com/WAM2layers/WAM2layers/pull/195))

### Fixed

- Datetime fields in example config file ([#194](https://github.com/WAM2layers/WAM2layers/pull/194))
- Included test of config file that start time is earlier then end time ([#204](https://github.com/WAM2layers/WAM2layers/pull/204))

## Release v3.0.0-beta.3 (2022-12-02)

### Fixed (patch version, bugs)

- n/a

### Added (minor version only)

Some highlights:

- Chunking using xarray the preprocessed data
- Visualizing output data
- Allowing global input data to read
- Timestepping of backtracking per time step (instead of double loops per day and per time within day)
- From double to single precision

### Changed and removed (major version only)

- n/a
