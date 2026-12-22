# betweentimes

Fields at any moment, from files with a field every now and then.

Models that are driven by other data often take small steps: minutes, when the wind or the current
is available every hour or every six hours. `betweentimes` gives you the field at any moment, and
keeps only the fields around that moment in memory. Forward and backward in time.

```python
import numpy as np
from betweentimes import Between

def load(hour):
    print("loading", hour)
    return np.full((2, 2), hour * 10.0)  # normally, you read a file here

with Between(times=[0, 6, 12, 18], load=load) as wind:
    for t in np.arange(0, 12, 2):
        print(t, wind(t)[0, 0])
```

For files that xarray can open:

    with betweentimes.from_files(sorted(Path().glob("wind_*.nc")), ["u", "v"]) as wind:
        wind(pd.Timestamp("2024-06-01 10:20")).u

- Times can be numbers, or dates from numpy, pandas, datetime or cftime.
- `method="previous"` or `"next"` for fields that shouldn't be interpolated, such as totals over
  the period between two times.
- With `ahead=1`, the next field is loaded in the background while your model is busy.
- The result can't be modified by accident, because the next moment may need the same array.

`examples/buoys.py` lets buoys drift for two days, and finds back where they started.

**Do you need it?** If all data fits in memory, use `Dataset.interp`. With dask, `interp` also works
for large data, but it prepares all moments in advance and reads the same fields many times if you
take them one by one.

**Be careful with `ahead`.** It helps if loading is slow, for example from a server. With small files
on a fast disk we gained only 2%. And if your model writes netCDF files in the meantime, Python can
crash. That happens with xarray alone as well; in our tests it went well with xarray 2026.12
and netCDF4 1.7.6, and not with older versions.

It needs numpy and pandas; `betweentimes[files]` adds xarray and netCDF4. `from_files` opens every
file once to see which times are in it. For thousands of files, or a slow server, use `Between`
with times that you know already.
