# Make your own workflow

The command line does the standard workflow: prepare all days, write them to files, and track. For anything else,
write a short script with the same functions. Here are two, for the rain of 13 and 14 July 2021 around the
Eifel, with ERA5 from the cloud of Google. You need no account.

## Prepare the data on the fly

You don't have to keep the preprocessed data. This loop downloads, prepares and tracks one day at a time:

```python
output, parts = None, []
for day in days[::-1]:  # from the last day to the first
    period = day, day + pd.Timedelta("1D")
    arco_era5.download(*period, domain, "data")
    wam_input = arco_era5.preprocess(*period, domain, "data")
    tags = wam.create_tags(wam.load_region(region, wam_input), wam_input, *rain)
    output = wam.track(wam_input, rain=tags, timestep=300, previous=output)
    parts.append(output)
wam.write_output(wam.combine(parts), "output")
```

`previous` continues with the water that is still in the air. Each day has the midnight at its start and at its
end, so no interval is missing. To follow evaporation instead, go through the days from the first to the last, and use
`evaporation=tags`.

This is a good choice if you track once. If you track many regions or settings, files save time, because you only
prepare the data once.

**Script:** [on_the_fly.py](on_the_fly.py)

## Several days at once

The preprocessing of a day doesn't need the other days, so you can do several at the same time:

```python
with ProcessPoolExecutor(processes) as pool:
    list(pool.map(prepare, days))
```

Each process needs memory for a day of data. Too much memory is the most common reason that a run stops, so try one
day first. On a cluster, start the script several times, each with its own days.

The tracking can't be divided like this, because each day needs the output of the one before. But you can run
different regions, or the rain of different months, next to each other.

**Script:** [several_days.py](several_days.py)

## What it takes

| For 5 days over Europe, at 0.25° | Time | Memory |
|---|---|---|
| On the fly, after the download | 29 s | 0.3 GB |
| Only the preprocessing, one process | 28 s | 0.3 GB |
| Only the preprocessing, three processes | 14 s | 0.3 GB each |

The download takes about half an hour (15 seconds for each hour of data), and 0.3 GB of disk space. Both scripts give exactly the same
result.

**Credit:** [ARCO-ERA5](https://github.com/google-research/arco-era5). Contains modified Copernicus Climate Change
Service information 2027.

**Version:** the figures and numbers were made on 1 January 2027, with WAM2layers 3.3.1 and the changes in this
branch.
