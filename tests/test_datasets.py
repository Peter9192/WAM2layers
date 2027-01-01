"""The same tests for the script of each dataset, with samples that we made up.

To add a dataset: write a function for a sample in test_data/samples.py, and add a line to DATASETS.
"""

import re

import numpy as np
import pytest
import xarray as xr
from test_data import samples
from test_data.samples import BOX, END, HALFWAY, START

import wam2layers as wam
from wam2layers.datasets import arco_era5, cerra, era5, jra3q, merra2
from wam2layers.preprocessing import close_balance
from wam2layers.utils.grid import get_cell_sizes, is_projected

# The script, its sample, and how much water may appear or vanish without a cause, compared to the
# rain. It is not zero, because we know the wind and humidity only at some times and places
DATASETS = {
    "era5": (era5, samples.write_era5, 0.05),
    "arco_era5": (arco_era5, samples.write_arco_era5, 0.05),
    "jra3q": (jra3q, samples.write_jra3q, 0.1),
    "merra2": (merra2, samples.write_merra2, 0.05),
    "cerra": (cerra, samples.write_cerra, 0.05),
}


@pytest.fixture(scope="module", params=DATASETS)
def case(request, tmp_path_factory):
    """Return the script of a dataset, a folder with the sample, the result, and the limit."""
    dataset, write_sample, limit = DATASETS[request.param]
    folder = tmp_path_factory.mktemp("sample")
    write_sample(folder)
    return dataset, folder, dataset.preprocess(START, END, BOX, folder), limit


def imbalance(wam_input):
    """Return how much water appears or vanishes, as a part of the rain."""
    layers = wam_input[["s", "fx", "fy", "precip", "evap"]]
    return float(abs(close_balance(layers).residual).mean() / samples.RAIN)


def test_era5_without_total_column_water(tmp_path):
    """Don't leave out the clouds without telling: the result would be another one."""
    samples.write_era5(tmp_path)
    for file in tmp_path.glob("*_tcw.nc"):
        file.unlink()
    with pytest.raises(FileNotFoundError, match="tcw"):
        era5.preprocess(START, END, BOX, tmp_path)
    era5.preprocess(START, END, BOX, tmp_path, clouds=False)


def test_era5_boundary_in_a_level(tmp_path):
    """Each layer gets a part of the level that has the boundary in it."""
    samples.write_era5(tmp_path)
    result = era5.preprocess(START, HALFWAY, BOX, tmp_path, boundary=(0.7, 5000))
    lower = result.s.sel(layer="lower") / result.s.sum("layer")
    np.testing.assert_allclose(lower, 1 - 0.7 - 0.05, rtol=1e-5)


def test_era5_every_three_hours(tmp_path):
    """Rain is a total over an hour, so it would be wrong."""
    samples.write_era5(tmp_path)
    [file] = tmp_path.glob(f"*{START[:10]}_tp.nc")
    every_hour = xr.load_dataset(file)
    every_hour.isel(valid_time=slice(None, None, 3)).to_netcdf(file)
    with pytest.raises(ValueError, match="tp.nc doesn't have .* every hour"):
        era5.preprocess(START, END, BOX, tmp_path)


def test_era5_hour_by_hour(tmp_path):
    """That saves memory, and gives the same."""
    samples.write_era5(tmp_path)
    expected = era5.preprocess(START, END, BOX, tmp_path)
    result = era5.preprocess(START, END, BOX, tmp_path, hours_at_once=1)
    xr.testing.assert_equal(result, expected)


def test_era5_file_that_ends_early(tmp_path):
    """era5.download only gets the hours that we need, so the command shouldn't want more."""
    samples.write_era5(tmp_path)
    for file in tmp_path.glob(f"ERA5_{END}*.nc"):
        first_time = xr.load_dataset(file).isel(valid_time=[0])
        first_time.to_netcdf(file)
    template = f"{tmp_path}/{era5.FILES}"
    era5.preprocess_era5(
        START,
        f"{END}T00:00",
        filename_template=template,
        preprocessed_data_folder=tmp_path / "output",
        level_type="model_levels",
        levels=era5.LEVELS,
    )
    result = xr.open_dataset(tmp_path / "output" / f"{END}_fluxes_storages.nc")
    assert result.time.size == 1


def test_no_warnings(case, caplog):
    """The result follows our conventions, and is about the box and period that we asked."""
    dataset, folder, _, _ = case
    result = dataset.preprocess(START, END, BOX, folder)
    assert not caplog.text
    assert str(result.time.values[0])[:13] == f"{START}T00"
    assert str(result.time.values[-1])[:13] == f"{END}T00"
    if is_projected(result):  # the box is not along its rows and columns
        return
    west, south, east, north = BOX
    assert west <= result.longitude.min() < west + 2
    assert east - 2 < result.longitude.max() <= east
    assert south <= result.latitude.min() < south + 2
    assert north - 2 < result.latitude.max() <= north


def test_values(case):
    """We get back what we put in the sample."""
    _, _, result, _ = case
    np.testing.assert_allclose(result.precip[1:], samples.RAIN, rtol=1e-3)
    np.testing.assert_allclose(result.evap[1:], samples.EVAPORATION, rtol=1e-3)
    before, after = (
        samples.atmosphere(time, result.latitude, result.longitude)
        for time in result.indexes["time"][:2]
    )
    if is_projected(result):  # the wind and transport are along the rows and columns
        for air in [before, after]:
            air["u"], air["v"] = samples.turn_to_grid(air.u, air.v)
    water = samples.PRESSURE / 9.80665  # of all air [kg m-2]
    total = result.sum("layer", skipna=False)
    np.testing.assert_allclose(total.s[1], after.q * water, rtol=0.02)
    for transport, wind in [("fx", "u"), ("fy", "v")]:
        expected = (before.q * before[wind] + after.q * after[wind]) / 2 * water
        np.testing.assert_allclose(total[transport][1], expected, atol=5)

    # Below the boundary at 0.72878581 * surface pressure + 7438.8 Pa is a fifth of the air. The
    # edge of model level 111 is close to that
    part = result.s.sel(layer="lower") / total.s
    np.testing.assert_allclose(part, 1 - 0.72878581 - 0.07438803, atol=0.015)


def test_balance_closes(case):
    """And a wrong direction of the wind or sign of the evaporation makes that worse."""
    _, _, result, limit = case
    good = imbalance(result)
    assert good < limit
    assert imbalance(result.assign(fx=-result.fx)) > 3 * limit
    assert imbalance(result.assign(fy=-result.fy)) > 3 * limit
    assert imbalance(result.assign(evap=-result.evap)) > 3 * limit


def test_each_day_apart(case):
    """Two days at once give the same. The transport before the first time is unknown."""
    dataset, folder, both, _ = case
    first = dataset.preprocess(START, HALFWAY, BOX, folder)
    second = dataset.preprocess(HALFWAY, END, BOX, folder)
    apart = xr.concat(
        [first, second.isel(time=slice(1, None))], "time", data_vars="minimal"
    )
    xr.testing.assert_equal(apart, both)
    xr.testing.assert_equal(second.s.isel(time=0), first.s.isel(time=-1))


def test_credit(case):
    """What to cite with a DOI, the licence with a link, and that we changed the data."""
    _, _, result, _ = case
    assert result.source
    assert re.search(r"https://doi.org/10\.\d+/", result.references)
    assert "10.5194/gmd-18-4335-2025" in result.references  # WAM2layers itself
    assert "accessed" in result.references or "date of access" in result.references
    assert "https://" in result.license
    assert f"Changed by WAM2layers {wam.__version__}" in result.license
    assert "{" not in result.references + result.attrs.get("acknowledgement", "")


def test_track(case, tmp_path):
    """From the original data to a file with the output, that has all settings in the history."""
    dataset, _, wam_input, _ = case
    region = wam.load_region([4, 48, 8, 52], wam_input)
    tags = wam.create_tags(region, wam_input, HALFWAY, END)
    output = wam.track(wam_input, rain=tags)
    area = get_cell_sizes(output)[0]
    rain = (output.tagged * area).sum() / (region * area).sum()
    np.testing.assert_allclose(rain, 5, rtol=0.01)  # mm
    assert (output.found * area).sum() > 0
    name = dataset.__name__.split(".")[-1]
    wam.write_output(output, tmp_path)
    [file] = tmp_path.glob("backtrack_2021-07-10T00-00.nc")
    assert f"{name}.preprocess " in wam.read_output(file).history
