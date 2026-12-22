"""How warm is the sea around Fiji? The islands are on both sides of the 180 degree meridian."""

import numpy as np
import xarray as xr

import lonbox


def sea(first_longitude, north_first):
    """A made-up map of sea surface temperature, warm in the west of the Pacific."""
    lon = first_longitude + np.arange(0.0, 360, 1)
    lat = np.arange(-89.5, 90)[:: -1 if north_first else 1]
    warm_pool = 3 * np.cos(np.deg2rad(lon - 155))
    sst = 27 * np.cos(np.deg2rad(lat))[:, None] ** 2 + warm_pool
    return xr.DataArray(sst, {"lat": lat, "lon": lon}, ("lat", "lon"), name="sst")


fiji = {"west": 176, "south": -20, "east": -178, "north": -15}
for sst in sea(-180, north_first=True), sea(0, north_first=False):
    print(f"Data with longitudes from {sst.lon.values[0]:.0f} to {sst.lon.values[-1]:.0f}")
    simple = sst.sel(lon=slice(fiji["west"], fiji["east"]), lat=slice(fiji["north"], fiji["south"]))
    print(f"  sel(lon=slice(176, -178), lat=slice(-15, -20)) finds {simple.size} points")
    box = lonbox.select(sst, **fiji)
    print(f"  lonbox.select finds {box.size}, at {box.lon.values}: {box.mean():.2f} degrees")

sst = sea(0, north_first=False)
print("Temperature at 359.5 E, 0 N, between the last and the first column of the map")
print(f"  interp: {sst.interp(lon=359.5, lat=0).item():.2f}")
print(f"  interp after add_halo: {lonbox.add_halo(sst).interp(lon=359.5, lat=0).item():.2f}")
