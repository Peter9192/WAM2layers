# 1. From the cloud to a report

*Where did the rain of the flood in Pakistan come from? A researcher wants a first answer today, without an account, downloads or a config file.*

```python
import pandas as pd
import wam2layers as wam
from wam2layers.datasets import arco_era5

output, outputs = None, []
for day in pd.date_range("2022-08-01", "2022-08-24")[::-1]:  # back in time
    wam_input = arco_era5.preprocess(
        day, day + pd.Timedelta("1D"), box=(30, -10, 110, 45)
    )
    region = wam.load_region((64, 24, 71, 31), wam_input)
    tags = wam.create_tags(region, wam_input, "2022-08-10", "2022-08-25")
    output = wam.track(wam_input, rain=tags, previous=output)
    outputs.append(output)

wam.create_report(outputs, "pakistan.html", region)
```

**Why this one.** It is the shortest complete workflow, so it shows if the functions really fit together. The event is one of three in the INSPIRE intercomparison ([Benedict et al., 2026](https://doi.org/10.1175/BAMS-D-25-0057.1)), and the results of its 14 methods are [public](https://doi.org/10.4121/0fb9c4e7-5596-4fec-9390-6da856bc3ba5).

## Done when

1. The script runs as written, after `pip install wam2layers[arco]`, without an account. It is in `scripts/`, and in the docs.
2. It gives the same output as `preprocess arco-era5`, `track` and `generate report`, except for rounding. Tested on a small file on disk, with the same structure as the data in the cloud.
3. The script for ARCO-ERA5 gives the same `wam_input` as the one for ERA5 on pressure levels, from the same numbers. (Now no test notices mistakes in it.)
4. It needs less than 6 GB of memory.
5. The report says which dataset, box, levels and boundary between the layers were used.
6. If it stops halfway, the days that are ready don't have to be downloaded again.
7. For each dataset, `preprocess_...` is a loop over `preprocess` and `write_day`, and nothing more.

To look at, not to pass: compare the map with those of INSPIRE. The period is theirs (10 to 24 August). The box is a guess, so first look up which one they used.

## How far are we

Tried on 31 December 2026, with three hours of 18 August 2022: **it works**, up to and including the report.
- It took 98 seconds: about 24 seconds for each hour of data, almost all of it reading. So the 24 days above take about 4 hours. Each hour is stored in one piece for the whole globe, so a smaller box doesn't help.
- It used 4 GB of memory, with four times of the whole globe.
- The script had to do the work of `preprocess` itself: loop over the hours, `read`, `integrate`, `average_transport`, `close_balance`, `apply_conventions` and cut the box.
- Point 5 fails: levels and boundary are stored nowhere.

## Decide first

- **Where do the dataset scripts live?** Advice: `wam2layers.datasets`, instead of `wam2layers.scripts.preprocess`. They stay in the package, but outside the core.
- **How to do point 6?** Advice: three lines in the script, that write each `wam_input` to a file and read it if it exists. No option in the package.

## Steps

1. **`preprocess` for each dataset**, without the box. The commands keep the same results. Points 3 and 7.
2. **Box, and settings in the attributes** of `wam_input` and `wam_output`. Points 4 and 5.
3. **Public names, the script and a page in the docs.** Points 1, 2 and 6. Try if reading several hours at once is faster.

## Not in this spec

Other clouds, other sources than ERA5, or an engine that does the loop for you.
