# The Tibetan Plateau, July 2022

**How much of the rain in the basin of the Yarlung Zangbo evaporated on the Tibetan Plateau itself?**

In summer, this basin gets its water from the Indian monsoon, and from evaporation on the plateau.
Li et al. ([2024](https://doi.org/10.5194/acp-24-10741-2024)) compared WAM2layers with
FLEXPART-WaterSip for the rain of July 2022. WAM2layers gave a smaller share for the plateau, and came closer
with data that has more detail in space and time.

![Map of where the rain in the basin of the Yarlung Zangbo evaporated](yarlung_zangbo.png)

*Where the rain of July 2022 in the basin (black line) evaporated, since 1 June.*

| % of the rain in the basin that evaporated on the plateau | |
|---|---|
| This example: hourly data at 0.5° | 48 |
| WAM2layers, 3-hourly at 1° (Li et al.) | 32 |
| WAM2layers, hourly at 0.25° (Li et al.) | 51 |
| FLEXPART-WaterSip (Li et al.) | 53 |

We are close to the run of Li et al. with the most detail. 17% evaporated in the basin itself. We found the origin of
97% of the rain; 2.6% came in over the edge of the map.

Our plateau is the region with that name of the IPCC, which is probably not the same area as theirs.

**Scripts:** [catchments.py](../catchments.py) makes the shapefile of the basin, and
[yarlung_zangbo.py](yarlung_zangbo.py) does the rest.

**It takes** 6.5 minutes and 1.1 GB of memory, after a download of 62 days: 20 to 40 minutes. That takes 2.5 GB of disk space.
You don't need an account.

**Credit:** preprocessed ERA5 from Bakels et al. ([2025](https://doi.org/10.4121/00f7fa45-899e-4573-ae23-234f6c5193d0)).
Contains modified Copernicus Climate Change Service information 2027. The basin is made from HydroBASINS of
HydroSHEDS, © World Wildlife Fund, Inc. (2006-2022). Its licence doesn't allow sharing the shapefile, so the
script makes it.

**Version:** the figures and numbers were made on 1 January 2027, with WAM2layers 3.3.1 and the changes in this
branch.
