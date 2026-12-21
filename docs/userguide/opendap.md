(opendap)=

# Using Remote Preprocessed Data

83 years of preprocessed ERA5 data are available via the 4TU ResearchData
repository ([Bakels et al.
(2025)](https://doi.org/10.4121/00f7fa45-899e-4573-ae23-234f6c5193d0.v1)). This
dataset:

* covers the period **1941–2024**
* is regridded to a resolution of **0.5° × 0.5°**
* uses the 'standard' model level configurations with 22 model levels

The data is a forcing store on the 4TU OPeNDAP server: set it as the source of the
forcing data in your config. There are two ways to use it:

* ["Keep a copy"](#keep-a-copy): download the days you need to a store of your own
  first, then track.
* ["Stream it"](#stream-it): read the data during the tracking.

## Keep a copy

Set the URL as the source, and a folder of your own as the store:

```yaml
forcing_data:
  source: https://opendap.4tu.nl/thredds/dodsC/data2/djht/00f7fa45-899e-4573-ae23-234f6c5193d0/1
  store: ./forcing_data
```

Then

```bash
wam2layers preprocess <your-config.yaml>   # downloads each day of the forcing period
wam2layers track <your-config.yaml>        # uses the copy
```

The store gets the whole domain of the data, so that other runs with other tracking
domains can use it too. `wam2layers track` also fills the store as it goes, so
`preprocess` is only needed to download without tracking.

Advantages of keeping a copy:

- Repeated experiments: after the initial download time, running the tracking experiment is faster (about 5 times in our test case).
- Data analysis: during interpretation it can be useful to also look at the input data. Some of the built-in visualisation routines also rely on input data.
- Stability: downloading data in advance can be more stable than doing it on the fly, and reduces the risk of having to re-run an experiment that crashed midway.

## Stream it

Without a store, the data of the tracking domain is read from the server during the
tracking. This needs no disk space, but can be slower and potentially unstable.
Example configuration files can be found
[here](https://github.com/WAM2layers/WAM2layers/tree/main/configs).

```yaml
forcing_data:
  source: https://opendap.4tu.nl/thredds/dodsC/data2/djht/00f7fa45-899e-4573-ae23-234f6c5193d0/1
```

These examples mimic the examples mentioned under [Example
data](https://wam2layers.readthedocs.io/en/latest/userguide/input.html#example-data),
but with lower resolution and thus based on already preprocessed data. You run them as any other configuration file.

```bash
wam2layers track opendap-config-eiffel.yaml
wam2layers track opendap-config-volta.yaml
```

```{Admonition} Performance is unstable
:class: warning

Despite our rigourous testing, it appears that the OPeNDAP data access can be unstable (https://github.com/WAM2layers/WAM2layers/discussions/504).

If you're facing difficulties with reading the OPeNDAP data on the fly, we recommend keeping a copy instead.

```

## Citation

If you use this dataset, please cite it as:

**Bakels, Lucie, van der Ent, R. J. (Ruud), Wang-Erlandsson, Lan, & Kalverla, Peter. (2025). *WAM2layers preprocessed data from 01-01-1941 until 31-10-2014*. 4TU.ResearchData. [https://doi.org/10.4121/00f7fa45-899e-4573-ae23-234f6c5193d0.v1](https://doi.org/10.4121/00f7fa45-899e-4573-ae23-234f6c5193d0.v1) (CC BY 4.0)**

## 0.25° vs. 0.5° data
Differences between the **0.5° × 0.5°** and **0.25° × 0.25°** data were found to lead only to small differences for the example cases.
Note, that the differences can be caused by an interplay between differences in ERA5 data, resolution and internal time step of the tracking as well as slightly different tagging regions as original 0.25° mask could not perfectly be mimicked with the 0.5° data.

![0.25° backward Eiffel case](../_static/eiffel_new.png)
0.25° backward Eiffel case

![0.5° backward Eiffel case](../_static/eiffel_opendap.png)
0.5° backward Eiffel case

![0.25° forward Volta case](../_static/volta_new.png)
0.25° forward Volta case

![0.5° forward Volta case](../_static/volta_opendap.png)
0.5° forward Volta case
