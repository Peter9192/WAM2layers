# Storm Daniel, September 2023

**Where did the rain of Storm Daniel come from: in Greece, in Libya, and around the storm itself?**

The storm brought more than 700 mm of rain in 18 hours to Greece. It then crossed the Mediterranean,
and caused a disaster in Libya on 10 September. Argüeso et al.
([2024](https://doi.org/10.1038/s41612-024-00872-2)) tracked the rain back with WAM2layers v3.0.0, for
both countries. We do the same, and then once more with a region that moves along with the storm: all rain
within 500 km of the lowest pressure.

![Maps of where the rain evaporated, for Greece, Libya, and around the storm](storm_daniel.png)

*Where the tagged rain evaporated. The line goes around all cells that we tagged at some time. Each map
has its own colour bar.*

| % of the tagged rain | Greece | published | Libya | published | Around the storm |
|---|---|---|---|---|---|
| Found where it evaporated | 77 | 84 | 86 | 91 | 82 |
| From the sea | 47 | 56 | 66 | 74 | 60 |
| Came in over the edge of the map | 2 | | 2 | | 2 |

Our percentages are 5 to 9 points lower than those published, but Libya gets more from the sea in both. We used
data of 0.5° and tracked back to 22 August, and drew the boxes after the study regions in the paper: we
don't know exactly which cells they tagged. We didn't look for the cause of the difference.

**Script:** [storm_daniel.py](storm_daniel.py)

**It takes** 15 minutes: half for the download of 22 days, and 7.5 minutes for the three runs. It needs 1 GB
of memory and of disk space, and no account.

**Good to know**
- With steps of 360 seconds, the wind is at times too strong for the narrow cells in the north. There we
  limit the moisture flux, to 35% at the lowest. That hardly matters for a storm in the Mediterranean.
- A moving region is a netCDF file with a time dimension. The user guide explains it in
  [Tagging regions](https://wam2layers.readthedocs.io/en/latest/userguide/regions.html).

**Credit:** preprocessed ERA5 from Bakels et al. ([2025](https://doi.org/10.4121/00f7fa45-899e-4573-ae23-234f6c5193d0)),
and the pressure from ARCO-ERA5. Contains modified Copernicus Climate Change Service information 2027.

**Version:** the figures and numbers were made on 1 January 2027, with WAM2layers 3.3.1 and the changes in this
branch.
