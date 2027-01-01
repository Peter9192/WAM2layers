# Case configuration

WAM2layers uses case configuration files to store the settings for an
experiment. That makes it possible to run various experiments without changing
the model code. The configuration files are written in
[yaml](https://yaml.org/spec/1.2.2/#chapter-1-introduction-to-yaml) format. The name of
the file should end with `.yaml` or `.yml`. All settings are listed below. One file can have the
settings of all commands: each command uses those that it needs.
There is a warning if a setting doesn't exist.

You can change a setting for one run on the command line. For example, to see what a shorter
timestep does:

```
wam2layers track config.yaml --timestep 300 --output-folder short_timestep
```

The option has the name of the setting, with `-` instead of `_`. Write a box as four numbers:
`--tagging-region 0 50 10 55`. For settings that are true or false, use for example `--restart`
or `--no-restart`. `wam2layers track --help` shows all options of a command. The copy of the config
file in your output folder doesn't have these changes, but the log and the output files do.

An example configuration file is available
[here](https://github.com/WAM2layers/WAM2layers/blob/main/example_config.yaml).
Alternatively, checkout the configuration files for the example cases for
[Volta](https://data.4tu.nl/datasets/bbe10a2a-39dc-4098-a69f-0f677d06ecdd) and
[Eiffel](https://data.4tu.nl/datasets/f9572240-f179-4338-9e1b-82c5598529e2).

## All settings

These are the settings of each command, with their default if they have one. You see the same with
`--help`. They are the arguments of Python functions, that you can also call yourself.

### Track

```{eval-rst}
.. autofunction:: wam2layers.scripts.track.run_experiment
```

### Preprocess

The default boundary between the layers is model level 111 of ERA5. For data on pressure levels, the
default factor and offset give almost the same place. `tableERA5model_to_pressure.csv` in
`src/wam2layers/scripts/preprocess` has the pressure of all levels.

```{eval-rst}
.. autofunction:: wam2layers.scripts.preprocess.era5.preprocess_era5
.. autofunction:: wam2layers.scripts.preprocess.arco_era5.preprocess_arco_era5
.. autofunction:: wam2layers.scripts.preprocess.cmip6.preprocess_cmip
```

### Figures and report

```{eval-rst}
.. autofunction:: wam2layers.scripts.visualize.visualize_input
.. autofunction:: wam2layers.scripts.visualize.visualize_output
.. autofunction:: wam2layers.scripts.visualize.visualize_both
.. autofunction:: wam2layers.scripts.report.generate_report
```

### Download

```{eval-rst}
.. autofunction:: wam2layers.download_preprocessed.download_from_config
```
