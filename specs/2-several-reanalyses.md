# 2. Several reanalyses

*How much does the origin of the rain differ between reanalyses, if everything else is the same?*

```python
import wam2layers as wam
from wam2layers.datasets import arco_era5, cerra, era5, jra3q, merra2

period = "2021-07-10", "2021-07-15"
box = (-10, 40, 20, 60)  # has to fit in CERRA, that only covers Europe
catchments = "rhine_meuse.shp"  # two shapes: both count

datasets = {
    "ERA5": era5,
    "ARCO-ERA5": arco_era5,
    "MERRA-2": merra2,
    "JRA-3Q": jra3q,
    "CERRA": cerra,
}
runs = {}
for name, dataset in datasets.items():
    dataset.download(*period, box=box, folder=f"data/{name}")  # skips what is there
    wam_input = dataset.prepare(*period, box=box, folder=f"data/{name}")
    region = wam.load_region(catchments, wam_input)
    tags = wam.create_tags(region, wam_input, "2021-07-13", "2021-07-15")
    runs[name] = wam.track(wam_input, rain=tags)

print(wam.compare(runs, reference="ERA5"))
wam.plot_comparison(runs)
```

**Why this one.** It is the hardest test of the input format: five sources with their own grid, levels, time steps and way to get the data, and one loop without exceptions. ERA5 is in it twice on purpose. The difference between those two comes from our own work, not from the reanalysis, so it is the lowest difference that means anything.

## The datasets

Looked up on 31 December 2026, on the servers themselves unless it says otherwise.

| | Grid | Water and wind | Rain and evaporation | Access |
|---|---|---|---|---|
| ERA5 | 0.25° | hourly, 37 pressure levels | hourly | Climate Data Store (CDS), free account |
| ARCO-ERA5 | 0.25° | the same | the same | Google cloud, no account |
| MERRA-2 | 0.5° by 0.625° | 3-hourly, 72 model levels, also as averages, and with cloud water and ice | hourly averages | NASA, free account (we got a 401 without). A file has a day for the whole globe: 2.1 GB for the levels. OPeNDAP should give only a box |
| JRA-3Q | Gaussian, 480 by 960 (0.375°) | 6-hourly, 100 model levels | hourly averages. The folder on the own grid has the latent heat flux; rain and evaporation we only saw by name at 1.25° | NCAR, OPeNDAP, no account. Reading humidity over a part of Europe worked: 37 s for one time |
| CERRA | Lambert, 5.5 km | 3-hourly, 106 model levels | from forecasts | CDS, free account. No choice of area: always all of Europe, roughly 6 GB per day (estimate) |

To cite (the DOIs exist, checked on 31 December 2026; licences still to look up):

| | Paper | Data |
|---|---|---|
| ERA5 | [10.1002/qj.3803](https://doi.org/10.1002/qj.3803) | [pressure levels](https://doi.org/10.24381/cds.bd0915c6), [single levels](https://doi.org/10.24381/cds.adbb2d47) |
| ARCO-ERA5 | as ERA5, and how its makers want to be cited | to look up |
| MERRA-2 | [10.1175/JCLI-D-16-0758.1](https://doi.org/10.1175/JCLI-D-16-0758.1) | one DOI for each collection that we use |
| JRA-3Q | [10.2151/jmsj.2024-004](https://doi.org/10.2151/jmsj.2024-004) | [10.5065/AVTZ-1H78](https://doi.org/10.5065/AVTZ-1H78) |
| CERRA | [10.1002/qj.4764](https://doi.org/10.1002/qj.4764) | [single levels](https://doi.org/10.24381/cds.622a565a), and the one for model levels |
| WAM2layers | [10.5194/gmd-18-4335-2025](https://doi.org/10.5194/gmd-18-4335-2025) | [10.5281/zenodo.7010594](https://doi.org/10.5281/zenodo.7010594) |

## What is the same, and what isn't

- **The same for all**: the box, the region, the period, the boundary between the layers (the formula with the surface pressure), only water vapour and no clouds, and all settings of `track`.
- **Part of the dataset**: grid, levels, time step, and how much it rained. We don't make these equal. CERRA is the exception: it is moved to a regular grid, see below.
- **Not the best result of each dataset.** That is another question, with other settings.

## Done when

1. The script runs as written, for all five. If a download stops, running it again continues.
2. Every dataset is one script with `download` and `prepare`, with the same arguments. Nothing in the core (`tracking.py`, `transport.py`, `io.py`, `checks.py`) knows which dataset it is.
3. ERA5 and ARCO-ERA5 have the same `wam_input` on pressure levels, except for rounding. If not, we know why.
4. The same tests run for every dataset, on a small sample in `tests/test_data`, with one line to add a dataset:
   - `check_input` gives no errors and no warnings
   - the water balance closes as well as we expect, with the limit written next to the sample
   - with the wind reversed, or evaporation with the wrong sign, it closes worse
   - `prepare` for two days is the same as for each day apart
5. Tests never contact a server. `download` is tested with a fixed answer.
6. `compare` shows for each run: the tagged rain in mm, where it went in % of that (found, left the domain), and how much of the origin is somewhere else than in the reference. The last one compares shares of the found water, so that less rain doesn't look like another origin.
7. `compare` works for different grids. It first moves the maps to the coarsest grid, and keeps the total amount of water. A run with itself gives 0%, and two maps without overlap 100%.
8. `load_region` uses all shapes in a shapefile. The tagged region has the same area on every grid, within 1%.
9. For CERRA, the total amount of water and rain is the same before and after regridding, within 0.1%. The docs say how much worse the water balance closes.
10. The settings that should be the same are in the attributes, and `compare` warns if they differ.
11. **Everybody gets the credit.** Each `wam_input`, `wam_output` and report says how to cite the reanalysis (the paper, and the DOI of the data), its licence, and the version of WAM2layers with its paper. This comes along by itself: from the script of the dataset to the attributes of `wam_input`, `track` copies it to the output, and the report shows it with links. `check_input` warns if it's missing, for people with their own data.
12. The user guide has a page "Use your own data", that follows these steps.

## How far are we

- `era5.py` and `arco_era5.py` prepare files, but have no `prepare`, `download` or box. ERA5 is downloaded with separate scripts. A better version is on `feature/download-era5`.
- ARCO-ERA5 takes about 24 seconds per hour of data, so 50 minutes for this script.
- There is no `compare`. Our own number for "somewhere else" is only in private scripts, for one grid.
- The mask of the Eiffel that we use now only fits the grid of ERA5. A shapefile works on all grids, and cells at the edge count for the part that is inside. But `load_region` only uses the first shape, without a warning, so now we would get only one of the two rivers.
- `tests/test_data/shape/Rhine.shp` has the whole catchment, from 46.3 to 52.2° N, and fits in the box. We don't have the Meuse. The columns of this file look like those of HydroBASINS, so the Meuse can probably come from there.
- Files have a `source` with the name of the dataset, and `references` with the DOI of our software and the paper of 2014. The paper of version 3, the paper and DOI of the dataset, and licences are missing.
- All data on pressure levels gets clouds, if they are in the file. There is no setting to leave them out.
- The core needs regular latitudes and longitudes. JRA-3Q is close enough to regular, as the climate model that we tried. CERRA isn't.

## Decide first

- **CERRA: regrid, or track on its own grid?** Advice: regrid to 0.25 degrees in `cerra.py`, after the sum over the levels, because then it is only a few maps. First turn the wind to the true north, if it follows the grid. This loses the detail of 5.5 km. Tracking on the own grid is possible in principle, because the time loop only knows kg per cell, but it changes the contract, and needs steps of about a minute.
- **The box.** CERRA makes it small, so more water leaves the domain. Advice: use this box for all, and run the four global datasets once more with a large box (-50, 30, 30, 60). That shows how much the small box hides.
- **ERA5 from the CDS: which levels?** Advice: pressure levels, because then point 3 is a real test. Model levels are a better use of ERA5, and can be an extra run.
- **Which rain?** The whole Rhine and Meuse is much larger than our Eiffel region, and includes the Alps. So results differ from the 42.79% that we know. Advice: use the catchments here, and keep the old region for the regression tests.
- **Time steps.** Advice: leave them as they are, and run ERA5 once with only every sixth hour. That shows which part of the difference with JRA-3Q can come from that.

## Steps

1. **`compare` on one grid**, and regions with more than one shape. Points 6 and 8.
2. **Citations** in the files and the report, for the datasets that we have. Point 11.
3. **ERA5 and ARCO-ERA5**: `download` and `prepare` with a box, clouds as a setting, and the tests for each dataset. Points 3 to 5 and 10.
4. **JRA-3Q.** First of the new ones, because it needs no account.
5. **MERRA-2**, and `compare` on different grids. Point 7.
6. **CERRA**: first one time, to check the wind and the regridding. Point 9.
7. **The script and the page.** Points 1, 2 and 12.

Step 3 does part of [workflow 1](1-cloud-to-report.md): whichever comes first makes `prepare`.

## Not in this spec

- **A storm in the United States**, with a region that moves along, and NARR or HRRR next to ERA5. That becomes a workflow of its own.
- Which reanalysis is right. For that you need observations.
- More than two layers.
