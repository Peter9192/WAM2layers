# The Amazon, January 2019

**How much of the rain in the Amazon evaporated there? And how much of its evaporation rains out there again?**

Much of the rain in the Amazon comes from the forest itself, so cutting it down can also make it drier. It is one
of the most studied regions in moisture tracking. The two questions need two runs, with the same region and
month: backward from the rain, and forward from the evaporation.

![Maps of where the rain evaporated, and where the evaporation rained out](amazon.png)

*Left: where the rain of January 2019 in the Amazon evaporated. Right: where its evaporation rained out. The black
line is the basin.*

| % | This example | Published |
|---|---|---|
| Part of the rain that evaporated in the Amazon | 21 | 21, or 25 to 35 |
| Part of the evaporation that rains out in the Amazon | 56 | 41 |
| Origin of the rain found | 94 | |
| Evaporation found as rain | 88 | |

The published 21 and 41% are the mean over 1980 to 2023 for the rainforest (Bakels et al.,
[2026](https://doi.org/10.1029/2025WR043039)). Ours are for one wet month, and for the whole basin of 5.9 million km2. The
25 to 35% is from earlier studies, according to Dominguez et al. ([2022](https://doi.org/10.1029/2021JD035259)). These
numbers depend on how you draw the region. The map on the right also shows water that goes south along the
Andes and rains out over the basin of La Plata, as in Zemp et al.
([2014](https://doi.org/10.5194/acp-14-13337-2014)).

**Good to know:** the normal steps of 600 seconds are too long for the strong wind outside the tropics. There, the
moisture flux was limited at some moment in most cells. Between 20° south and 15° north, where nearly all of
this happens, hardly anywhere.

**Scripts:** [catchments.py](../catchments.py) makes the shapefile of the basin, and [amazon.py](amazon.py) does the
rest.

**It takes** 8 minutes and 0.8 GB of memory for both runs, after a download of 91 days: half an hour to an hour. That
takes 2.5 GB of disk space. You don't need an account.

**Credit:** preprocessed ERA5 from Bakels et al. ([2025](https://doi.org/10.4121/00f7fa45-899e-4573-ae23-234f6c5193d0)).
Contains modified Copernicus Climate Change Service information 2027. The basin is made from HydroBASINS of
HydroSHEDS, © World Wildlife Fund, Inc. (2006-2022).

**Version:** the figures and numbers were made on 1 January 2027, with WAM2layers 3.3.1 and the changes in this
branch.
