import numpy as np
import xarray as xr
from weather import DATA

rhine = np.nan_to_num(xr.open_dataarray(DATA / "region_rhine.nc").values)
