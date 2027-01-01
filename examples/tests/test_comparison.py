"""Tests for the comparison of runs on different grids."""

import numpy as np
import pytest
from comparison import compare, plot_comparison
from matplotlib import pyplot as plt

import wam2layers as wam
from wam2layers.io import FILE

INPUT_FILES = f"tests/test_data/verify_output/preprocessed_data/{FILE}"


@pytest.fixture
def runs():
    """Return the output on the grid of the test data, and on one with cells twice as large."""
    fine = wam.read_input(INPUT_FILES, "2022-08-31T12:00", "2022-08-31T18:00")
    coarse = fine.coarsen(latitude=2, longitude=2, boundary="trim").mean()
    outputs = {}
    for name, wam_input in {"fine": fine, "coarse": coarse}.items():
        region = wam.load_region((3, 48, 7, 51), wam_input)
        output = wam.track(wam_input, rain=region)
        outputs[name] = output.assign(tagged_region=region)
    return outputs


def test_compare(runs):
    """The table has the mean rain in the region, and where it came from."""
    table = compare(runs)
    assert list(table.index) == ["fine", "coarse"]
    goes_to = table.drop(columns="tagged (mm)")
    assert (goes_to >= 0).all(axis=None) and goes_to["found (%)"].min() > 0
    np.testing.assert_allclose(goes_to.sum(axis=1), 100, atol=0.5)  # some is lost
    np.testing.assert_allclose(*table["tagged (mm)"], rtol=0.2)


def test_maps_next_to_each_other(runs):
    """Each run has a map on its own grid, and all have the same colors."""
    fig, axes = plot_comparison(runs)
    assert [ax.get_title(loc="left") for ax in axes] == ["fine", "coarse"]
    maps = [ax.collections[0] for ax in axes]
    for output, on_map in zip(runs.values(), maps, strict=True):
        np.testing.assert_allclose(on_map.get_array(), output.found.sum("layer"))
    assert maps[0].get_clim() == maps[1].get_clim()
    plt.close(fig)
