"""Make the example data that comes with the package, from the ERA5 files of the Eiffel case.

    python tools/make_example.py <folder with ERA5_2021-07-*.nc>

1 degree, every 3 hours. States are at the time itself; fluxes, rain and evaporation are
averages over the 3 hours around it. Numbers are rounded to save space: water to
0.02 kg m-2, fluxes to 0.5 kg m-1 s-1, rain and evaporation to 0.0007 mm per hour.
"""

import sys

import wam2layers as wam

data = wam.prepare_era5(sys.argv[1])
data = data.isel(latitude=slice(0, 120), longitude=slice(0, 320))
data = data.coarsen(latitude=4, longitude=4).mean()
smooth = data.rolling(time=3, center=True, min_periods=1).mean()
small = smooth.assign(s_upper=data.s_upper, s_lower=data.s_lower).isel(time=slice(0, None, 3))
small = small.transpose("time", "latitude", "longitude")

small = small.sel(time=slice("2021-07-01", "2021-07-15T00:00"))
for name, field in small.data_vars.items():
    field.attrs = data[name].attrs
small.attrs = {
    "title": "Example data for WAM2layers: Eifel flood, July 2021",
    "source": "ERA5, averaged to 1 degree and 3 hours",
    "references": "doi:10.1002/qj.3803 doi:10.4121/f9572240-f179-4338-9e1b-82c5598529e2.v1",
    "license": "Contains modified Copernicus Climate Change Service information 2021",
}
step = {"s": 0.02, "f": 0.5, "p": 2e-7, "e": 2e-7}  # by first letter
small.to_netcdf(
    "src/wam2layers/files/example_eiffel.nc",
    encoding={
        name: {"dtype": "int16", "scale_factor": step[name[0]], "zlib": True, "complevel": 9}
        for name in small.data_vars
    },
)
