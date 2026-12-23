"""Make the small Eiffel case of the control room from the full one.

    python demo/make_eiffel_light.py <folder with the full Eiffel case>

This is a simplification, to have a real example of a week in the repository: 0.5 degree
instead of 0.25, a value every 3 hours instead of every hour, 7 days instead of 14, and
values rounded to about 1% of their range or better. Use the full case for anything that needs correct numbers.

Contains modified Copernicus Climate Change Service information 2021 (ERA5).
"""

import sys
from pathlib import Path

import numpy as np
import xarray as xr

source = Path(sys.argv[1])
target = Path(__file__).parent / "eiffel-light"
target.mkdir(exist_ok=True)

data = xr.open_mfdataset(
    sorted(source.glob("preprocessed_data/*.nc")),
    data_vars="minimal",
    coords="minimal",
    compat="override",
)
data = data.drop_vars(["latitude_bnds", "longitude_bnds"])
data = data.sel(time=slice("2021-07-08T00:00", "2021-07-15T00:00"))

# Rain and evaporation: mean over the three hours around each remaining time.
# States and fluxes: the value at that time.
surface = data[["precip", "evap"]].rolling(time=3, center=True, min_periods=1).mean()
light = data.assign(surface).isel(time=slice(None, None, 3))
light = (
    light.coarsen(latitude=2, longitude=2, boundary="trim").mean().astype("f4").load()
)

region = xr.open_dataarray(source / "region-eiffel.nc")
region = region.coarsen(latitude=2, longitude=2, boundary="trim").mean().astype("f4")
region.rename("tagging_region").to_netcdf(target / "region.nc")

steps = {"fx": 2, "fy": 2, "s_": 0.1, "pr": 2e-6, "ev": 2e-6}  # rounding
for day, ds in light.groupby("time.date"):
    encoding = {
        name: {
            "dtype": "i2",
            "_FillValue": -32768,
            "scale_factor": np.float32(steps[name[:2]]),
            "zlib": True,
            "complevel": 9,
            "shuffle": True,
            "chunksizes": (1, *ds[name].shape[1:]),
        }
        for name in ds.data_vars
    }
    ds.attrs = {
        "title": "Eiffel case, simplified for the control room (see make_eiffel_light.py)",
        "source": "Contains modified Copernicus Climate Change Service information 2021",
    }
    ds.to_netcdf(target / f"{day}_fluxes_storages.nc", encoding=encoding)
