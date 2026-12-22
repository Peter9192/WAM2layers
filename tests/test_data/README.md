# Test data

- `era5`: ERA5 on model levels, 31 August 2022, without total column water. `era5_pl`: ERA5 on
  pressure levels, 1 January 2020. Both are cut out for 45 to 55 degrees north and 0 to 10 degrees
  east.
- `region_*.nc` and `shape`: tagging regions.
- `verify_output`: results of version 3. For the forcing on pressure levels, one mistake in version
  3 was corrected first: it cut off the decimals of the pressure at the surface.

The data contains modified Copernicus Climate Change Service information, and falls under the
[licence for Copernicus products](https://cds.climate.copernicus.eu/cdsapp/#!/terms/licence-to-use-copernicus-products).
