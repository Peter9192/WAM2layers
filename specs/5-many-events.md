# 5. Many events and regions

*A student wants the origin of 200 cases of extreme rain in 40 years, each with its own region and dates* ([#505](https://github.com/WAM2layers/WAM2layers/issues/505)).

```python
import pandas as pd
from wam2layers.scripts.track import run_experiment

events = pd.read_csv("events.csv", index_col="name", parse_dates=["start", "end"])
for name, event in events.iterrows():
    run_experiment(
        preprocessed_data_folder="era5_europe",
        output_folder=f"output/{name}",
        tracking_direction="backward",
        tagging_region=event.region,
        tagging_start_date=event.start,
        tagging_end_date=event.end,
        tracking_start_date=event.start - pd.Timedelta("15D"),
        tracking_end_date=event.end,
        skip_if_ready=True,
    )
```

```sh
wam2layers generate report output/*    # one page for each event, and a table of all of them
```

**Why this one.** It is what most users do after their first event. Now they make hundreds of config files. It also covers a long climatology: that is a list of months.

## Done when

1. The script runs as written, and you can start it on several computers or processes at the same time without doing an event twice.
2. After a crash, start it again: it only does what isn't ready. An event that isn't complete is never taken for ready.
3. Missing or broken input files are reported at the start, all at once, and not after hours of tracking ([#515](https://github.com/WAM2layers/WAM2layers/issues/515)).
4. A tag with a dimension that we don't know, such as `region`, gives an error.
5. A region can be a box, a file, a name in a shapefile with more shapes (`"basins.shp", "Rhine"`), or a moving region. This takes one function of at most 100 lines, instead of the 563 lines of `utils/tagging_region.py`.
6. You can find back how each output was made, also after a year: version, settings, dataset and period.
7. The docs have an example for a cluster, and say how much time and disk space 40 years need.

## How far are we

- **A loop over events works today**, because `run_experiment` is an ordinary function (#104). With #108, all settings are arguments.
- **It is fast enough.** On 31 December 2026, two days of the Eiffel example took 1.1 seconds to track and 0.35 to read. So an event of 15 days takes about 11 seconds, and 200 events about 40 minutes.
- **Disk space is the real limit.** A day of input of the Eiffel domain (0.25 degrees) is 27 MB, so 40 years are about 400 GB.
- **Two regions in one tag give a wrong answer, without a warning.** The first region is used for the lower layer, and the second for the upper one: 5400 mm tagged, instead of 9203 and 2206. With three regions you get an error.
- There is a setting to restart, but it only continues after a date that you give, and doesn't know what is ready.

## Decide first

- **Several regions in one run?** Advice: not now. A loop is simple, and tracking is no longer the slow part. Only add it if we measure that it is at least twice as fast, because it makes every function in the core harder to read.
- **What is "ready"?** Advice: the last output file exists. It is written under another name first, and renamed when it is complete. No database or list of runs.

## Steps

1. **An error for unknown dimensions.** Point 4. This is a bug, so do it first, apart from this workflow.
2. **Regions in one short function.** Point 5.
3. **Skip what is ready, check files at the start, and an example for a cluster.** Points 1 to 3, 6 and 7.

## Not in this spec

Age and distance of the water, or rain that evaporates again ([#306](https://github.com/WAM2layers/WAM2layers/issues/306)). Those need a spec of their own.
