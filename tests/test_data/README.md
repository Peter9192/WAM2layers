### About how test data is prepared

The [test data](./era5/) is already included in this directory, which can be used to run the [tests](../test_version3.py).

It is prepared through the following steps:
- Download the required ERA5 fields from CDS <br>
For model levels the following variables are needed:
  - u, v, q on selected levels
  - tp, e, sp, and tcw at the surface
(version 3 of WAM2layers has example scripts to download them. Note that in the tests we use hourly data of corresponding ERA5 fields of the date 2022-08-31.)

- Slice data to have a minimum sample set for testing and generate `source_region.nc`.

### License
Test data included here is generated using Copernicus Climate Change Service information and for more information about licensing, please check the [Licence Agreement](https://cds.climate.copernicus.eu/cdsapp/#!/terms/licence-to-use-copernicus-products) for Copernicus Products.
