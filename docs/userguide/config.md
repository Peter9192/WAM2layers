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


<!-- This generates automatic documentation based on docstrings in src/wam2layers/config.py -->
```{eval-rst}
.. autoclass:: wam2layers.config.Config
    :members:
    :undoc-members:
```
