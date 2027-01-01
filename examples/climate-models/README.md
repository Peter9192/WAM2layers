# Climate models, now and in the future

**Can you do this study with climate models, and with how many?**

Others used WAM2layers with one or a few climate models, for example to see how the recycling of rain changes
in a warmer world ([Findell et al., 2019](https://doi.org/10.1175/JCLI-D-19-0145.1)). Here we try as many models of CMIP6
as possible. For each we follow the evaporation of three regions of the IPCC (SREX) for one week: 10 to 17 July
2010, and the same week in 2090 with high emissions (SSP5-8.5).

![Maps for 19 climate models of where the evaporation of three regions rained out](climate_models.png)

*Where the evaporation of the Amazon, West Africa and South Asia rained out, in the week in 2010.*

**It works for 20 models**: 19 for 2010 and 15 for 2090, of which 14 have both.

| % of the evaporation that rains out within the week | 2010 | 2090 | models where it is less in 2090 |
|---|---|---|---|
| Amazon | 28 (20 to 48) | 20 (12 to 50) | 13 of 14 |
| West Africa | 30 (13 to 38) | 22 (15 to 31) | 11 of 14 |
| South Asia | 43 (30 to 55) | 39 (12 to 47) | 7 of 14 |

*The middle of the 14 models, with the lowest and highest. Most of the rest is still in the air after a week.*

**This is a demonstration, not a result about the climate.** One week says more about the weather in
each model than about its climate, and the differences between the models are larger than those between 2010 and 2090.

| Model | Cells (°) | Rain | Evaporation | Amazon | West Africa | South Asia | 2090 |
|---|---|---|---|---|---|---|---|
| ACCESS-CM2 | 1.2 x 1.9 | daily | daily | 48 | 34 | 53 | yes |
| BCC-CSM2-MR | 1.1 x 1.1 | 3-hourly | daily | 23 | 21 | 30 | yes |
| CESM2 | | | | | | | yes, but 2010 is not in the cloud |
| CNRM-CM6-1 | 1.4 x 1.4 | 3-hourly | daily | 26 | 38 | 55 | yes |
| CNRM-ESM2-1 | 1.4 x 1.4 | 3-hourly | daily | 25 | 34 | 41 | yes |
| CanESM5 | 2.8 x 2.8 | daily | daily | 30 | 32 | 32 | yes |
| FGOALS-g3 | 2.0 x 2.0 | daily | monthly | 28 | 13 | 34 | yes |
| GFDL-CM4 | 2.0 x 2.5 | 3-hourly | 3-hourly | 25 | 27 | 34 | not in the cloud |
| GISS-E2-1-G | 2.0 x 2.5 | 3-hourly | monthly | 24 | 19 | 46 | not in the cloud |
| HadGEM3-GC31-LL | 1.2 x 1.9 | daily | daily | 31 | 22 | 41 | not in the cloud |
| IPSL-CM6A-LR | 1.3 x 2.5 | 3-hourly | daily | 35 | 23 | 40 | no: in the cloud, it ends in 2054 |
| MIROC-ES2L | 2.8 x 2.8 | daily | daily | 33 | 26 | 46 | yes |
| MIROC6 | 1.4 x 1.4 | daily | daily | 31 | 34 | 45 | yes |
| MPI-ESM1-2-HR | 0.9 x 0.9 | daily | daily | 21 | 31 | 48 | yes |
| MPI-ESM1-2-LR | 1.9 x 1.9 | daily | daily | 24 | 35 | 34 | yes |
| MRI-ESM2-0 | 1.1 x 1.1 | 3-hourly | daily | 30 | 20 | 38 | yes |
| NESM3 | 1.9 x 1.9 | daily | monthly | 20 | 28 | 37 | yes |
| NorESM2-LM | 1.9 x 2.5 | daily | monthly | 28 | 20 | 51 | yes |
| SAM0-UNICON | 0.9 x 1.2 | daily | daily | 22 | 34 | 44 | not in the cloud |
| UKESM1-0-LL | 1.2 x 1.9 | daily | daily | 34 | 23 | 45 | yes |

*Rain and evaporation: how often the model has them. The regions: % of the evaporation in the week of 2010 that rained
out in that week.*

**What the models have.** All of these have humidity and wind every 6 hours, on their own levels. Evaporation is the
weak point: only GFDL-CM4 has it every 3 hours. For the others we use the average of the day or the month, so the
evaporation is the same by day and by night. For ACCESS-CM2, the pressure of the levels comes from their
height and a standard temperature. The `comment` in each file says which data we used.
The top of [cloud_cmip6.py](cloud_cmip6.py) lists what is special about the models, such as other times or levels.

**How well does the water balance close?** On average, 3 to 10 mm per day appears or vanishes in a cell without a
cause. That is a lot, and comes at least partly from knowing the wind only every 6 hours.

**Scripts:** [climate_models.py](climate_models.py) does the tracking, and [cloud_cmip6.py](cloud_cmip6.py) reads and
prepares the models.

**It takes** 1 to 2 hours: 1 to 2 minutes for most runs, and about 10 for the models that have the wind in between the
cells. It needs 3 GB of memory, 1 GB of disk space and no account.

**Good to know**
- The map ends at 60°S and 75°N, because the cells near the poles are too narrow for steps of 600 seconds. In 0
  to 13% of the cells, we still limit the moisture flux at some time.
- FGOALS-g3 ends at 59°, because its rows are further apart beyond that.
- The holes in the map of GISS-E2-1-G are in the rain of the model itself.

**Credit:** we thank the climate modeling groups of CMIP6 for their data, and
[Pangeo](https://pangeo-data.github.io/pangeo-cmip6-cloud/) for the copy in the cloud of Google. Each model has its own
licence and references: they are in the attributes of the files that the script makes. Some, such as those of CNRM, don't
allow commercial use.

**Version:** the figures and numbers were made on 1 January 2027, with WAM2layers 3.3.1 and the changes in this
branch.
