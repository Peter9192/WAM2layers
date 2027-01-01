# D. How many levels of the input do we need?

ERA5 has 137 levels. Our example data only has 22 of them, because the files are large. CMIP6 models give us 7 pressure levels. What do we lose? This page is about the levels of the *input*: the tracking always has two layers here.

## Theory

We add up the water between the levels, and the water times the wind. With fewer levels, each level stands for a thicker part of the air. That goes wrong where humidity and wind change fast with height: near the surface, and around the boundary between the layers.

## What we measured

First without tracking. Is there as much water in each layer, and does it move in the same way?

| Input | water, lower layer | water, upper | transport, lower | transport, upper |
|---|---|---|---|---|
| 69 model levels | +0.1% | +0.2% | 0.3% | 0.3% |
| **22 model levels** (usual) | +0.7% | +1.4% | 2.4% | 3.6% |
| 11 model levels | +2.4% | +4.8% | 5.2% | 13% |
| 6 model levels | +2.5% | +8.5% | 6.5% | 19% |
| 37 pressure levels | +0.1% | +0.6% | 0.9% | 1.3% |
| 13 pressure levels | +0.4% | +2.5% | 6.2% | 8.3% |
| 7 pressure levels (CMIP6) | -0.2% | +6.2% | 9.7% | 14% |

*Eifel, compared with all levels. Transport: the size of the error, as a part of all transport. For West Africa it is 3.2% and 4.6% with 22 levels, and 12% and 19% with 7 pressure levels (`levels_africa.csv`).*

Then with tracking:

![Bars: which part of the sources or rain is in another place, for fewer levels](figures/levels.png)

- 22 model levels are enough: 1.3% and 2.0% ends up in another place.
- 37 pressure levels are even better: 0.7%. For ERA5, these files are much easier to get than model levels.
- With 7 pressure levels it is 7%, in both cases. Most of that is the transport, not the amount of water: if we give each column the right total, as we can do with the column total of a dataset, it stays 7%.
- It also matters *which* levels you have. In West Africa, 7 pressure levels do better than 6 model levels.

## Advice

- Keep 22 model levels, or use the 37 pressure levels of ERA5. More levels are not worth the download.
- With 7 levels (CMIP6), keep in mind that about 7% of the result is in the wrong place because of that. Other choices in this study change the result as much or more, so this alone is no reason not to use these models.
- Correcting the column total repairs the amount of water, but not where it goes.

## What this doesn't show

- "All levels" are levels 73 to 137 here. Above that (184 hPa), there is hardly any water. Levels 73 to 90 (up to 391 hPa), with 2% of the water, were only read every six hours. As a check: our column water differs 0.04% from that of ECMWF, and the transport 0.3% (Eifel) and 0.4% (West Africa).
- A real climate model also has larger grid cells and fewer hours in a day. This only tests the levels.
- The pressure levels here are interpolated from the model levels, with straight lines, and only those from 200 hPa down. The files of ECMWF may be a bit different.

## How we did it

11 to 15 July 2021, hourly ERA5 on 0.25°, only water vapour (no clouds). Mixing factor of 3, steps of 120 seconds.

```sh
uv run assumptions/d_levels.py eifel-short check   # the table
uv run assumptions/d_levels.py eifel-short         # the tracking. Or africa
```
