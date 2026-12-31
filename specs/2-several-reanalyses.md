# 2. Several reanalyses

*Can we track the same rain in five reanalyses, with the same settings, and put the results next to each other?*

```python
import wam2layers as wam
from wam2layers.datasets import arco_era5, cerra, era5, jra3q, merra2

period = "2021-07-10", "2021-07-15"
box = (-10, 40, 20, 60)  # has to fit in CERRA, that only covers Europe
catchments = "eiffel_rivers.shp"  # seven shapes, that we use as one region

datasets = {
    "ERA5 (CDS)": era5,  # on model levels
    "ERA5 (ARCO)": arco_era5,  # on pressure levels
    "MERRA-2": merra2,
    "JRA-3Q": jra3q,
    "CERRA": cerra,
}
runs = {}
for name, dataset in datasets.items():
    dataset.download(*period, box=box, folder=f"data/{name}")  # skips what is there
    wam_input = dataset.preprocess(*period, box=box, folder=f"data/{name}")
    region = wam.load_region(catchments, wam_input)
    tags = wam.create_tags(region, wam_input, "2021-07-13", "2021-07-15")
    runs[name] = wam.track(wam_input, rain=tags)

print(wam.compare(runs))  # a table, with a line for each run
wam.plot_comparison(runs)  # the maps next to each other
```

`compare` gives a table with where the tagged rain came from:

| | tagged rain (mm) | found (%) | left the domain (%) | still in the atmosphere (%) |
|---|---|---|---|---|
| ERA5 (CDS) | .. | .. | .. | .. |
| ERA5 (ARCO) | .. | .. | .. | .. |

`plot_comparison` draws a map of `found` for each run, with the same colours and the outline of the region. Each map stays on its own grid, so nothing is regridded.

**Why this one.** It is the hardest test of the input format: five sources with their own grid, levels, time steps and way to get the data, and one loop without exceptions. ERA5 is in it twice, to test both model levels and pressure levels.

It is a proof of principle, not a study: we don't explain the differences.

## The datasets

Looked up on 31 December 2026, on the servers themselves unless it says otherwise.

| | Grid | Water and wind | Rain and evaporation | Access |
|---|---|---|---|---|
| ERA5 (CDS) | 0.25° | hourly, 137 model levels. We take the 22 of the Eiffel example | hourly | Climate Data Store (CDS), free account. One request at a time |
| ERA5 (ARCO) | 0.25° | hourly, 37 pressure levels | hourly | Google cloud, no account |
| MERRA-2 | 0.5° by 0.625° | 3-hourly, 72 model levels, also as averages, and with cloud water and ice | hourly averages | NASA, free account (we got a 401 without). A file has a day for the whole globe: 2.1 GB for the levels. OPeNDAP should give only a box |
| JRA-3Q | Gaussian, 480 by 960 (0.375°) | 6-hourly, 100 model levels | hourly averages. The folder on the own grid has the latent heat flux; rain and evaporation we only saw by name at 1.25° | NCAR, OPeNDAP, no account. Reading humidity over a part of Europe worked: 37 s for one time |
| CERRA | Lambert, 5.5 km | 3-hourly, 106 model levels | from forecasts | CDS, free account. No choice of area: always all of Europe, roughly 6 GB per day (estimate) |

**Licences and credit**, looked up on 31 December 2026. These become attributes of our files, see point 11:

| | Licence | What to cite | What else it asks |
|---|---|---|---|
| ERA5 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | [paper](https://doi.org/10.1002/qj.3803), data on [model levels](https://doi.org/10.24381/cds.143582cf), or [pressure levels](https://doi.org/10.24381/cds.bd0915c6), and [single levels](https://doi.org/10.24381/cds.adbb2d47) | name the licence, and say that we changed the data |
| ARCO-ERA5 | [Copernicus licence](https://cds.climate.copernicus.eu/api/v2/terms/static/licence-to-use-copernicus-products.pdf), according to its makers | [Carver and Merose (2023)](https://ams.confex.com/ams/103ANNUAL/meetingapp.cgi/Paper/415842), and ERA5 with the date of access | "The results contain modified Copernicus Climate Change Service information [year]. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains." |
| MERRA-2 | not found; NASA refers to its [guidelines](https://disc.gsfc.nasa.gov/data-guidelines) | [paper](https://doi.org/10.1175/JCLI-D-16-0758.1), and a DOI for each collection, such as [this one](https://doi.org/10.5067/SUOQESM06LPK) | to look up |
| JRA-3Q, from NCAR | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) | [paper](https://doi.org/10.2151/jmsj.2024-004), and [data at NCAR](https://doi.org/10.5065/AVTZ-1H78) | **not for commercial use, and what you make from it and share gets the same licence.** Acknowledge the Japan Meteorological Agency |
| CERRA | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | [paper](https://doi.org/10.1002/qj.4764), data on [model levels](https://doi.org/10.24381/cds.7c27fd20) and [single levels](https://doi.org/10.24381/cds.622a565a) | as ERA5 |
| Catchments, if from HydroBASINS | that of HydroSHEDS, with rules for sharing: to read | [Lehner and Grill (2013)](https://doi.org/10.1002/hyp.9740) | a link to www.hydrosheds.org, if possible |
| WAM2layers | Apache 2.0 | [paper](https://doi.org/10.5194/gmd-18-4335-2025), and the [software](https://doi.org/10.5281/zenodo.7010594) | |

## What is the same, and what isn't

- **The same for all**: the box, the region, the period, the boundary between the layers (the formula with the surface pressure), only water vapour and no clouds, and all settings of `track`. Only the timestep of the tracking may differ: on a finer grid it has to be shorter, so that the flux is limited as little as possible.
- **Part of the dataset**: grid, levels, how often there is data, and how much it rained. We use all of these as they are.
- **Not the best result of each dataset.** That is another question, with other settings.

## Done when

1. The script runs as written, for all five. If a download stops, running it again continues.
2. Every dataset is one script with `download` and `preprocess`, with the same arguments. Nothing in the core (`tracking.py`, `transport.py`, `io.py`, `checks.py`) knows which dataset it is. It may know what kind of grid it is.
3. ERA5 works on model levels (CDS) and on pressure levels (ARCO).
4. The same tests run for every dataset, on a small made-up sample in `tests/test_data`, with one line to add a dataset:
   - `check_input` gives no errors and no warnings
   - the water balance closes as well as we expect, with the limit written next to the sample
   - with the wind reversed, or evaporation with the wrong sign, it closes worse
   - `preprocess` for two days is the same as for each day apart
5. Tests never contact a server. `download` is tested with a fixed answer.
6. `compare` gives the table above, from the budget that we already have (`get_budget`), in about 15 lines. The amount of rain is the mean over the region, so it doesn't depend on the grid.
7. `plot_comparison` works for runs on different grids, without regridding.
8. `load_region` uses all shapes in a shapefile. The tagged region has the same area on every grid, within 1%.
9. CERRA is tracked on its own Lambert grid. A test shows that a blob moves as far as it should there, and that no water gets lost.
10. **The output tells how it was made.** Every step adds itself to what was already there: download, preprocessing and tracking, each with all its settings, the version of WAM2layers and the date. So you can repeat a run from its output alone. `compare` warns if settings differ that should be the same.
11. **Credit as the licences ask.** Each `wam_input`, `wam_output` and report has, for the dataset and the software:
    - what to cite: the paper, and the DOI of the data with the date of access
    - the name and link of the licence, and the text that it asks for, word for word
    - that the data was changed, and by which version of WAM2layers
    - limits that stay on the results, such as "not for commercial use"

    This goes into the attributes of all netCDF files that we make, with the usual names: `source`, `references`, `license`, `acknowledgement` and `history`. The script of the dataset fills them, `track` passes them on and adds its own, and the report shows them with links. A figure or report of several runs has the credit of all of them. `check_input` warns if it's missing, for people with their own data. A test checks it for each dataset.
12. The user guide has a page "Use your own data", that follows these steps.

## How far are we

- `era5.py` and `arco_era5.py` prepare files, but have no `preprocess`, `download` or box. ERA5 is downloaded with separate scripts. A better version is on `feature/download-era5`.
- ARCO-ERA5 takes about 24 seconds per hour of data, so 50 minutes for this script.
- There is no `compare`. `get_budget` has the numbers for one run.
- The mask of the Eiffel that we use now only fits the grid of ERA5. A shapefile works on all grids, and cells at the edge count for the part that is inside. But `load_region` only uses the first shape, without a warning, so now we would get only one of the seven rivers.
- We don't have a shapefile of these rivers. HydroBASINS probably has catchments that are small enough; the whole Rhine in `tests/test_data/shape` looks like it came from there. If we may not share a selection of it, the script makes it from their file.
- `track` stores its settings, but those of the preprocessing, such as the levels, are in no file.
- Files have a `source` with the name of the dataset, and `references` with the DOI of our software and the paper of 2014. The paper of version 3 is missing, and so are the citation, licence and required text of the dataset.
- All data on pressure levels gets clouds, if they are in the file. There is no setting to leave them out.
- The time loop only knows kg per cell, so it doesn't mind a Lambert grid. A [test with made-up wind](https://github.com/Peter9192/WAM2layers/issues/113) worked, with other code. What does need regular latitudes and longitudes now: `get_cell_sizes`, `load_region`, `check_input`, the names of the dimensions, and the figures. JRA-3Q is close enough to regular, as the climate model that we tried.

## Decided (Peter, 31 December 2026)

- **CERRA stays on its own grid.** Next to `get_cell_sizes` comes the same for a Lambert grid, that gives the area and sides of each cell. The wind has to follow the grid: check how CERRA gives it, and turn it if needed. The box becomes the smallest block of rows and columns that contains it, so its corners stick out a bit. That is about 180,000 cells, with steps of less than a minute (estimates).
- **Only regrid if this is far too much work.** Then to 0.05 degrees, after the sum over the levels. Whoever builds it first lists what has to change, and asks before choosing this.
- **One box for all**, that fits in CERRA.
- **ERA5 on model levels from the CDS, and on pressure levels from ARCO.**
- **Every dataset with its own time resolution.** What explains the differences is not in this spec.
- **The region is the small rivers around the Eifel together**: Ahr, Erft (with Swist and Veybach), Kyll, Prüm (with Nims), Rur (with Urft, Olef, Inde and Wurm), Vesdre and Geul (with Gulp). Tracking from each of them separately is for [workflow 5](5-many-events.md). The tests keep the old region, with 42.79% found.
- **The licence of JRA-3Q is fine.** We don't put data of others in our repository: samples for the tests are made up, with the same structure. A figure made from the data can be in the docs, with the credit and licence next to it.

## Steps

1. **`compare` and `plot_comparison`**, and regions with more than one shape. Points 6 to 8.
2. **Settings and credit** in the files and the report, for the datasets that we have. Points 10 and 11.
3. **ERA5 and ARCO-ERA5**: `download` and `preprocess` with a box, clouds as a setting, and the tests for each dataset. Points 3 to 5.
4. **JRA-3Q.** First of the new ones, because it needs no account.
5. **MERRA-2**, when Peter has an account of NASA. It can also come after CERRA.
6. **CERRA**: first the grid with made-up wind, then one time of real data to check the direction of the wind. Point 9.
7. **The script and the page.** Points 1, 2 and 12.

[Workflow 1](1-reproduce-inspire.md) also needs step 3.

## Not in this spec

- **A storm in the United States**, with a region that moves along, and NARR or HRRR next to ERA5. That becomes a workflow of its own.
- Which reanalysis is right, or why they differ.
- More than two layers.
