# 1. Reproduce INSPIRE

*Do we still get the results that we published? This is the baseline that has to keep working.*

```python
import pandas as pd
import wam2layers as wam
from wam2layers.datasets import era5

events = {  # start of the tracking, start and end of the tagged rain
    "Pakistan": ("2022-07-06", "2022-08-10", "2022-08-25"),
    "Australia": ("2022-01-18", "2022-02-22", "2022-03-01"),
    "Scotland": ("2023-09-01", "2023-10-06", "2023-10-09"),
}
one_day = pd.Timedelta("1D")

for event, (start, first, last) in events.items():
    output, outputs = None, []
    for day in pd.date_range(start, last, inclusive="left")[::-1]:  # back in time
        era5.download(day, day + one_day, folder="era5")
        wam_input = era5.preprocess(day, day + one_day, folder="era5")
        region = wam.load_region(f"inspire/{event}/mask.nc", wam_input)
        tags = wam.create_tags(region, wam_input, first, last)
        output = wam.track(wam_input, rain=tags, timestep=360, previous=output)
        outputs.append(output)

    files = pd.date_range(start, last, inclusive="left").strftime(
        f"inspire/{event}/backtrack_%Y-%m-%dT00-00.nc"
    )
    published = wam.combine([wam.read_output(file) for file in files[::-1]])
    print(wam.compare({"published": published, "now": wam.combine(outputs)}))
    wam.create_report(outputs, f"{event}.html", region)
```

**Why this one.** INSPIRE ([Benedict et al., 2026](https://doi.org/10.1175/BAMS-D-25-0057.1)) compared 14 methods for three cases of extreme rain. WAM2layers was one of them, with version 3.2.1. It is how people really use the model: the whole globe, more than a month, on model levels.

[The archive](https://doi.org/10.4121/0fb9c4e7-5596-4fec-9390-6da856bc3ba5) (CC BY 4.0) has everything to compare with: for each event the config file, the log, the mask and **our own output for each day**. So we can compare day by day, and a few days already say a lot.

## Done when

1. The script runs as written for all three events.
2. The original config files also still work with the command line, after changing only the folders. Settings that no longer exist give a warning.
3. For the days that it rained in Scotland (6 to 8 October 2023), the results differ from the published ones only for reasons that we know. Each is a line in a table, with its effect.
4. The same for the three complete events. The limit for the difference is written down after the first run, and Peter agrees with it.
5. A small version of this is one of our tests: a part of one event, small enough for the repository, or made up if we don't want to store ERA5 data there.
6. If it stops halfway, it continues with the first day that isn't ready.
7. A run never needs more than 6 GB of memory.
8. The report has the settings, and the credit for ERA5 and INSPIRE. See points 10 and 11 of [workflow 2](2-several-reanalyses.md).

## How far are we

Looked up in the archive on 31 December 2026; nothing was run yet.

- All three used ERA5 on 22 model levels, every hour, for the whole globe, with steps of 360 seconds and `kvf: 3`. Those are the same levels as in the Eiffel example.
- The tracking starts 35 days before the first rain: 50 days for Pakistan, 42 for Australia and 38 for Scotland.
- The files of each day are 0.3 to 8.5 MB.
- **The input is large**: about 3 GB per day, so 115 to 165 GB for each event (estimates). The three days of Scotland are about 10 GB.
- **We expect differences**, because we fixed errors since version 3.2.1. `CHANGELOG.md` has the list. How much each matters for these events isn't known.
- `read_output` can read files of older versions, but we didn't try it with these. The names of the masks in the archive are longer than in the script.

## Decide first

- **Which input?** Advice: ERA5 on model levels from the Climate Data Store, as in INSPIRE. With ARCO-ERA5 no download is needed, but it has pressure levels, so then we can't tell what makes the difference. It would be a nice extra: anyone could run it, without an account.
- **All three events, or one?** Advice: first the three days of Scotland, then Scotland as a whole. The other two once before each release, because of the downloads.
- **Is the input still somewhere?** The configs point to a folder with ERA5 data on a computer of a project. If somebody can copy it, we don't have to download 400 GB.

## Steps

1. **Three days of Scotland** with the code that we have, and the table of differences. Points 2 and 3.
2. **The script**, with `download` and `preprocess` of step 3 of [workflow 2](2-several-reanalyses.md). Points 6 to 8.
3. **A small version as a test.** Point 5.
4. **The complete events.** Points 1 and 4.

## Not in this spec

The other 13 methods. The first idea for this workflow, from the cloud to a report, is now part of workflow 2.
