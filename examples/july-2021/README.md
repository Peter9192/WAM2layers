# Flood in western Europe, July 2021

**Where did the rain come from, and does it matter which reanalysis you use?**

On 13 and 14 July 2021, extreme rain caused floods in the Ahr, the Erft and the Meuse. We follow the rain on
seven rivers around the Eifel back to 10 July, in five datasets. Each has its own levels, grid and interval.

![Maps of where the rain evaporated, in five reanalyses](reanalyses.png)

*Where the tagged rain evaporated. All maps have the same colour bar.*

| | Tagged rain (mm) | Found (%) | Left the map (%) | Still in the air (%) |
|---|---|---|---|---|
| ERA5, model levels | 112.0 | 26.3 | 52.8 | 20.9 |
| ERA5, pressure levels (ARCO) | 112.0 | 26.2 | 54.0 | 19.9 |
| MERRA-2 | 91.9 | 30.4 | 50.3 | 19.3 |
| JRA-3Q | 94.2 | 31.2 | 48.4 | 20.4 |
| CERRA | 107.2 | 27.7 | 43.4 | 29.0 |

CERRA has a larger map, so less water leaves it: 3.7 of the 29% in the air are outside the box of the others.

**What others found.** With a much larger map, and back to 1 July, Fohrmann et al. ([2026](https://doi.org/10.5194/egusphere-2026-2424), preprint) traced
60% of the rain with WAM2layers on ICON; 25% was still in the air, and 14% came in over the edge.
The largest sources were the North Atlantic and central Europe. Insua-Costa et
al. ([2022](https://doi.org/10.1088/1748-9326/ac6f6b)) used tracers in WRF: more than half came from
vegetation. Staal and Koren ([2023](https://doi.org/10.1088/1748-9326/acc260)) replied that the unusual part
came mainly from European land. Our map is too small, and our period too short, to compare the numbers.

**Scripts:** [catchments.py](../catchments.py) makes the shapefile, and
[compare_reanalyses.py](compare_reanalyses.py) does the rest. The scripts of the datasets are in `wam2layers.datasets`. [comparison.py](comparison.py) makes the
table and the maps.

**It takes** 12 minutes and 2.7 GB of memory, after the downloads, that take 2.5 GB of disk space. Those can take a day, because of the
queue of the Climate Data Store. You need an account
[there](https://cds.climate.copernicus.eu/how-to-api) (ERA5, CERRA) and [at NASA](https://urs.earthdata.nasa.gov) (MERRA-2).

**Is the preprocessing right?** If the wind has the wrong sign, the water balance closes much worse. This is how
much water appears or vanishes without a cause, in mm per day, over Europe from 10 to 15 July 2021:

| | As it is | `fx` reversed | `fy` reversed | `evap` reversed |
|---|---|---|---|---|
| ERA5, model levels | 12.0 | 58.5 | 57.8 | 13.5 |
| ERA5, pressure levels (ARCO) | 10.3 | 57.6 | 56.9 | 12.1 |
| MERRA-2 | 5.5 | 51.1 | 50.2 | 8.4 |
| JRA-3Q | 8.7 | 42.6 | 42.9 | 10.3 |

**Credit.** These results contain modified Copernicus Climate Change Service information 2027, from
[ERA5](https://doi.org/10.1002/qj.3803), [ARCO-ERA5](https://github.com/google-research/arco-era5) and
[CERRA](https://doi.org/10.1002/qj.4764). [MERRA-2](https://doi.org/10.1175/JCLI-D-16-0758.1) is from the Global
Modeling and Assimilation Office of NASA. This work uses [JRA-3Q](https://doi.org/10.2151/jmsj.2024-004) reanalysis
data from the Japan Meteorological Agency, under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). So that licence also holds for the figure.
The catchments are made from HydroBASINS of HydroSHEDS, © World Wildlife Fund, Inc. (2006-2022).
The script writes the full credit to `credit.txt`.

**Version:** the figures and numbers were made on 1 January 2027, with WAM2layers 3.3.1 and the changes in this
branch.
