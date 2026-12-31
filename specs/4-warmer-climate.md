# 4. Rain in a warmer climate

*Will summer rain in the Rhine basin come from somewhere else at the end of this century?*

```python
import wam2layers as wam
from wam2layers.datasets import cmip6

box, rhine = (-100, 0, 60, 80), "rhine.shp"
runs = {}
for experiment, years in {
    "hist-1950": range(1985, 2015),
    "highres-future": range(2035, 2051),
}.items():
    runs[experiment] = []
    for year in years:
        files = f"cmip6/EC-Earth3P-HR/{experiment}/{{variable}}_*_{year}*.nc"
        output, outputs = None, []
        for month in [8, 7, 6, 5]:  # tag June to August, and follow until May
            start, end = f"{year}-{month:02}-01", f"{year}-{month + 1:02}-01"
            wam_input = cmip6.preprocess(start, end, box=box, files=files)
            region = wam.load_region(rhine, wam_input)
            tags = wam.create_tags(region, wam_input, f"{year}-06-01", f"{year}-09-01")
            output = wam.track(wam_input, rain=tags, previous=output)
            outputs.append(output)
        runs[experiment].append(wam.combine(outputs))  # one for each year

# As a part of the tagged rain, with the spread of the years
print(wam.compare(runs, relative=True))
```

**Why this one.** It asks the most of the package at once: other calendars, coarse and uneven grids, missing or daily variables, and many years. For a climate question, one event isn't enough.

## Done when

1. The script runs as written for two years of each period.
2. `cmip6.preprocess` works for at least three models with different grids and calendars, and the tests have a small sample of each.
3. If a variable is missing, or has another table, name or unit, the script uses an alternative from a list that you can read, and says so in the attributes ([#423](https://github.com/WAM2layers/WAM2layers/issues/423)). Without an alternative, it stops, and says what is missing.
4. A run of one month never has more than one month in memory, and preferably one day.
5. If it stops, it continues with the first month that isn't ready.
6. `compare` can handle a different total of tagged rain. It also shows how much years differ from each other, so that a change isn't just one wet summer.
7. The docs say what 6-hourly data does to the result, with a number.

## How far are we

Tried on 31 December 2026, with 1 to 5 January 2010 of MPI-ESM1-2-LR, global: `preprocess cmip`, `track` and `generate report` work.
- That is the only model that we ever tried. The files were downloaded by hand, because the script in the repository uses a server that no longer answers.
- With steps of 1800 seconds, the flux was limited in 30% of the grid cells. Near the poles the cells are narrow. So long global runs need the dynamic timestep, or a better limit.
- In this model, about 0.7 times the amount of rain appears without a cause, and as much vanishes.
- A script can continue with `previous`. Points 3, 5 and 6 don't exist.

## Decide first

- **Which model first?** Advice: EC-Earth3P-HR (HighResMIP). According to our notes of 21 December it has all variables that we need, at 0.35 degrees, but about 100 GB per year for the whole globe. So check if we can download only a region.
- **CMIP7?** It had no evaporation more often than daily on 21 December. Advice: wait, and look again when more models are published.
- **Is this for the package or for a study?** Advice: package until point 5, and a researcher with a real question for the rest.

## Steps

1. **A second model**, with all differences written down. No new code for downloads yet.
2. **Alternatives for variables, and a third model.** Points 2 and 3.
3. **Downloads for CMIP6**, after we looked at how ESMValTool does it. Point 1.
4. **Many years**: continue after a stop, and `compare` with years. Points 4 to 6.

Needs `preprocess` from [workflow 1](1-cloud-to-report.md), and the tests for each dataset and `compare` from [workflow 2](2-several-reanalyses.md).

## Not in this spec

Daily input, bias correction, or statistics beyond the spread between years.
