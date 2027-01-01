# Three extreme events of INSPIRE

**Do we still get the results that we published?**

INSPIRE ([Benedict et al., 2026](https://doi.org/10.1175/BAMS-D-25-0057.1)) compared 14 methods for three cases of
extreme rain. All used ERA5 and the same regions. Most water came from the ocean, and the methods agreed on the
patterns, but not on the amounts. We repeat the last three days of each event with the WAM2layers of now, and
compare with [our own output](https://doi.org/10.4121/0fb9c4e7-5596-4fec-9390-6da856bc3ba5) of version 3.2.1.

- **Pakistan, August 2022**: monsoon rain of almost 300 mm in 15 days. Most came from the Indian Ocean.
- **Eastern Australia, February 2022**: a week of rain, with wind from the Coral Sea.
- **Scotland, October 2023**: an atmospheric river. Most came from the Atlantic, between the Canary Islands and the
  Azores.

![Maps of where the rain evaporated, published on the left and now on the right](inspire.png)

*Where the rain of the last three days evaporated, as far as that was in those three days. Left: published. Right: now.*

| The last three days with rain | Pakistan | published | Australia | published | Scotland | published |
|---|---|---|---|---|---|---|
| Tagged rain (Gt) | 16.1 | 16.0 | 64.2 | 64.4 | 10.3 | 10.3 |
| Found where it evaporated (%) | 10.7 | 10.5 | 15.6 | 15.2 | 6.8 | 6.2 |
| Origin elsewhere (%) | 0.9 | | 1.7 | | 8.3 | |

*Origin elsewhere*: which part of the origin is in another grid cell than published, if both totals were equal.

**Why Scotland differs.** The steps of 360 seconds are too long for the strong wind there, so we limit the moisture
flux in about 30% of the cells. Since version 3.2.1, we calculate the vertical flux before we limit the
horizontal one. That alone moves 5% of the origin.

The full runs in INSPIRE go back 35 days, and found the origin of 96 to 98% of the rain.

**Script:** [reproduce_inspire.py](reproduce_inspire.py)

**It takes** a few hours: about 15 minutes to download and prepare each of the nine days, and 9 minutes for the
tracking and the figure. The original files of a day are 4.2 GB, and are removed when the day is ready. All other
files are 22 GB, and you need no account. It needs up to 4 GB of memory. For the numbers above, we used input that
we had prepared before with the same script. For one day we repeated that, and the result is identical.

**Credit:** the published results and the regions are from Benedict et al.
([4TU](https://doi.org/10.4121/0fb9c4e7-5596-4fec-9390-6da856bc3ba5), CC BY 4.0). The input is
[ARCO-ERA5](https://github.com/google-research/arco-era5) and contains modified Copernicus Climate Change Service
information 2027.

**Version:** the figures and numbers were made on 1 January 2027, with WAM2layers 3.3.1 and the changes in this
branch.
