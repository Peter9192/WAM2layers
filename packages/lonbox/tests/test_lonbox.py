import numpy as np
import pytest
import xarray as xr

import lonbox


def world(first=-180, step=10, north_first=True, names=("lat", "lon"), dtype=float, extra=0):
    """Global data with a value that depends on the place only, and not on its label."""
    lon = (first + step * np.arange(360 // step + extra)).astype(dtype)
    lat = np.arange(-90, 91, step).astype(dtype)[:: -1 if north_first else 1]
    values = np.round((lon % 360) * 1000)[None, :] + lat[:, None]
    coords = {names[0]: lat, names[1]: lon}
    return xr.DataArray(values, coords, names, name="place").to_dataset()


@pytest.mark.parametrize("first", [-180, 0, -175, 20])
@pytest.mark.parametrize("north_first", [True, False])
@pytest.mark.parametrize("dtype", ["f4", "f8"])
@pytest.mark.parametrize(
    "west, east", [(160, -150), (160, 210), (-200, -150), (-30, 40), (330, 40), (0, 50), (-180, 180), (0, 360)]
)
def test_same_places_for_every_kind_of_data(first, north_first, dtype, west, east):
    box = lonbox.select(world(first, 5, north_first, dtype=dtype), west, -20, east, 35)
    width = (east - west) % 360 or 360
    count = width // 5 + (width < 360)
    assert box.sizes == {"lat": 12, "lon": count}
    np.testing.assert_allclose(box.lon, west + 5 * np.arange(count))
    np.testing.assert_allclose(box.place.sel(lat=0), (west + 5 * np.arange(count)) % 360 * 1000)
    assert (np.diff(box.lat) < 0).all() == north_first


def test_original_labels():
    box = lonbox.select(world(), 160, 0, -160, 0, relabel=False)
    assert list(box.lon) == [160, 170, -180, -170, -160]


def test_edges_in_single_precision():
    ds = world(step=1)
    ds = ds.assign_coords(lon=(ds.lon / 10).astype("f4"), lat=(ds.lat / 10).astype("f4"))
    box = lonbox.select(ds, 0.1, -0.3, 0.7, 0.3)
    assert box.sizes == {"lat": 7, "lon": 7}


def test_longitude_that_is_there_twice():
    ds = world(0, extra=1)  # 0 and 360
    assert lonbox.start_at(ds, -180).sizes["lon"] == 36
    assert list(lonbox.select(ds, -10, 0, 10, 0).lon) == [-10, 0, 10]


def test_mask_and_select_agree():
    ds = world()
    for box in [(160, -20, -150, 35), (-30, 0, 40, 90)]:
        in_box = lonbox.mask(ds, *box)
        assert in_box.dims == ("lat", "lon")
        expected = np.sort(lonbox.select(ds, *box).place.values.ravel())
        np.testing.assert_array_equal(np.sort(ds.place.values[in_box]), expected)


def test_goes_around():
    assert lonbox.goes_around(world())
    assert lonbox.goes_around(world(0, extra=1))
    assert lonbox.goes_around(lonbox.start_at(world(), 25, relabel=False))
    assert not lonbox.goes_around(lonbox.select(world(), 0, 0, 340, 50))


def test_halo_makes_interpolation_work_everywhere():
    ds = world(0)
    ds["wave"] = np.cos(np.deg2rad(ds.lon)) * xr.ones_like(ds.lat)
    assert np.isnan(ds.wave.interp(lon=355, lat=0))
    wave = lonbox.add_halo(ds).wave.interp(lon=[-5, 355], lat=0)
    np.testing.assert_allclose(wave, np.cos(np.deg2rad(5)), atol=0.01)
    with pytest.raises(ValueError, match="around the world"):
        lonbox.add_halo(ds.isel(lon=slice(5)))


def test_finds_coordinates_by_their_attributes():
    ds = world(names=("j", "i"))
    with pytest.raises(ValueError, match="looks like a longitude"):
        lonbox.start_at(ds, 0)
    ds.i.attrs["units"], ds.j.attrs["standard_name"] = "degrees_east", "latitude"
    box = lonbox.select(ds, 170, 0, -170, 10)
    assert box.sizes == {"j": 2, "i": 3}
    assert box.i.attrs == {"units": "degrees_east"}


def test_wrap():
    np.testing.assert_array_equal(lonbox.wrap(np.array([-190, 180, 360, 5])), [170, -180, 0, 5])
    assert lonbox.wrap(-10, west=0) == 350


def test_what_does_not_work():
    ds = world()
    with pytest.raises(ValueError, match="no data in this box"):
        lonbox.select(ds, 1, 1, 2, 2)
    curved = xr.Dataset(coords={"lon": (("y", "x"), np.ones((2, 2)))})
    with pytest.raises(ValueError, match="one longitude per column"):
        lonbox.start_at(curved, 0)
