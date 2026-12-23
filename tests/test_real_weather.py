"""ERA5: from the raw files to an answer, against the files of version 3."""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import wam2layers as wam

DATA = Path("tests/test_data")
STORED = DATA / "verify_output/preprocessed_data"


@pytest.fixture(scope="module")
def rhine():
    return wam.open_forcing(STORED / "2022-08-31_fluxes_storages.nc")


@pytest.fixture(scope="module")
def late(rhine):
    return wam.region(DATA / "region_rhine.nc", rhine) * wam.during(
        rhine, "2022-08-31T12"
    )


@pytest.fixture(scope="module")
def model_levels():
    return wam.open_atmosphere(DATA / "era5/*.nc", wam.recipes.era5)


def same(a, b, names, within):
    for name in names:
        largest = float(abs(b[name]).max())
        np.testing.assert_allclose(
            a[name], b[name], atol=within * largest, err_msg=name
        )


def test_pressure_levels():
    """The same border between the layers as in version 3, so the same layers."""
    air = wam.open_atmosphere(DATA / "era5_pl/*.nc", wam.recipes.era5)
    stored = wam.open_forcing(STORED / "2020-01-01_fluxes_storages.nc")
    same(wam.to_layers(air), stored, stored.data_vars, 1e-6)


def test_model_levels(model_levels, rhine):
    """Version 3 put the border at a model level, so compare whole columns."""
    ours = wam.to_layers(model_levels, 1).sum("layer")
    same(ours, rhine.sum("layer"), rhine.data_vars, 1e-5)
    lower = wam.to_layers(model_levels).water[:, 0]
    assert abs(lower / rhine.water[:, 0] - 1).mean() < 0.1


def test_all_model_levels():
    """With all 137 levels, the borders are those of the table: from 0 Pa to the ground."""
    level = xr.DataArray(np.arange(1, 138), dims="level")
    top, bottom = wam.recipes.era5.edges(
        level.assign_coords(level=level), xr.DataArray(1e5)
    )
    assert top[0] == 0
    np.testing.assert_allclose(bottom[-1], 1e5)
    np.testing.assert_allclose(top[1:], bottom[:-1])


def test_regression(rhine, late):
    """The numbers of LAYOUT.md, and the stored map. A new map needs a reason:

    track(rhine, rain=late).found.astype("float32").to_netcdf("tests/test_data/rhine_found.nc")
    """
    output = wam.track(rhine, rain=late)
    kg = wam.budget(output)
    expected = {"found": 6.7, "edge": 5.4, "in_air": 81.4, "unexplained": 6.5}
    for name, percent in expected.items():
        assert abs(100 * kg[name] / kg.tagged - percent) < 0.1, name
    stored = xr.open_dataarray(DATA / "rhine_found.nc")
    same(output, stored.to_dataset(), ["found"], 1e-5)


def test_tagged_rain(rhine, late):
    """Computed from the file, not by the model."""
    raw = xr.open_dataset(STORED / "2022-08-31_fluxes_storages.nc").precip
    mask = xr.open_dataarray(DATA / "region_rhine.nc").fillna(0)
    rain = (raw.astype(float) * mask).sel(time=slice("2022-08-31T13", None)).sum(
        "time"
    ) * 3600
    np.testing.assert_allclose(
        wam.track(rhine, rain=late).tagged, rain, atol=1e-9 * rain.max()
    )


@pytest.mark.parametrize("layers", [1, 2, 8])
def test_both_directions(model_levels, layers):
    forcing = wam.to_layers(model_levels, layers)
    late = wam.region(DATA / "region_rhine.nc", forcing)
    late = late * wam.during(forcing, "2022-08-31T12")
    source = wam.region([0, 48, 6, 52], forcing)
    flow = wam.Flow(forcing, keep=True)
    back, ahead = flow.track(rain=late), flow.track(evaporation=source, every="1h")
    here = (back.found * source * back.area).sum()
    there = (ahead.found * late * ahead.area).sum()
    assert here > 0
    np.testing.assert_allclose(here, there, rtol=1e-9)
    for output in (back, ahead):
        kg = wam.budget(output)
        total = kg.found + kg.edge + kg.in_air + kg.unexplained
        np.testing.assert_allclose(total, kg.tagged, rtol=1e-9)
        assert all((output[name] >= 0).all() for name in output.data_vars)


def test_shapefile(rhine):
    """As regionmask has it, which `base` used: 291.67 cells, and no cell differs by more
    than 0.03 (compared once, on 23 December 2026)."""
    ours = wam.region(DATA / "shape/Rhine.shp", rhine)
    np.testing.assert_allclose(ours.sum(), 291.67, atol=0.2)
    assert ours.sel(latitude=50, longitude=7) == 1  # near Koblenz
    assert ours.sel(latitude=48.75, longitude=2.25) == 0  # Paris


def test_alarm(rhine):
    """A south wind that is turned around, as `main` had for CMIP, must be loud."""
    turned = rhine.assign(north=-rhine.north)
    assert wam.Flow(rhine).unexplained_weather() < 0.15
    with pytest.warns(UserWarning, match="Are the winds"):
        wam.track(turned, rain=1, longest_step=3600)
