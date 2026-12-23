"""Do the components together give the results of WAM2layers v3.3.1?

`main` calculates the area of the grid cells in single precision, with errors up to 4e-5.
We do it in double precision, so our results differ by up to 5e-5. To compare more strictly,
these tests repeat the rounding of `main`; then 1e-6 of the largest value is enough.
"""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from wam2layers.bmi import compose, coupler, tracker
from wam2layers.config import Config

REFERENCE = Path("tests/test_data/verify_output")
CASES = {
    "backward": (
        "tests/test_data/config_rhine.yaml",
        ["backtrack_2022-08-31T18-00.nc", "backtrack_2022-08-31T00-00.nc"],
    ),
    "forward": (
        "tests/test_data/config_west_africa.yaml",
        ["forwardtrack_1979-07-01T23-00.nc"],
    ),
}


@pytest.fixture(scope="module")
def load_config(tmp_path_factory):
    """Return a function that loads the configuration for a direction."""
    # The reference for backward tracking belongs to new preprocessed data. The file in
    # `verify_output` differs a little (up to 7e-7), which is enough to fail these tests.
    folder = tmp_path_factory.mktemp("preprocessed")
    raw = Config.from_yaml(CASES["backward"][0])
    raw.preprocessed_data_folder = folder
    coupler.run(compose.preprocessing(raw, "ERA5"), folder / "components")
    folders = {"backward": folder, "forward": REFERENCE / "preprocessed_data"}

    def load(direction, output_folder) -> Config:
        config = Config.from_yaml(CASES[direction][0])
        config.preprocessed_data_folder = folders[direction]
        config.output_folder = output_folder
        return config

    return load


def run(config, **options):
    folder = config.output_folder / "components"
    return coupler.run(compose.tracking(config, **options), folder)


def assert_same(actual: Path, expected: Path, tolerance: float):
    with xr.open_dataset(actual) as a, xr.open_dataset(expected) as b:
        compared = 0
        for name in b.data_vars:
            if name.endswith("_bnds"):
                continue
            atol = tolerance * float(abs(b[name]).max())
            np.testing.assert_allclose(
                a[name], b[name], rtol=0, atol=atol, err_msg=name
            )
            compared += 1
        assert compared >= 5


@pytest.mark.parametrize("direction", CASES)
@pytest.mark.parametrize("rounded_area", [True, False])
def test_same_results_as_main(
    direction, rounded_area, load_config, tmp_path, monkeypatch
):
    if rounded_area:
        exact = tracker.get_grid_info
        monkeypatch.setattr(
            tracker,
            "get_grid_info",
            lambda y, x: exact(y.astype("float32"), x.astype("float32")),
        )
    run(load_config(direction, tmp_path))
    for name in CASES[direction][1]:
        tolerance = 1e-6 if rounded_area else 5e-5
        assert_same(tmp_path / name, REFERENCE / name, tolerance)


@pytest.mark.parametrize("direction", CASES)
def test_restart(direction, load_config, tmp_path):
    """Stopping halfway and continuing gives the same result as one go."""
    one_go = load_config(direction, tmp_path / "one_go")
    one_go.output_folder.mkdir(exist_ok=True)
    run(one_go)

    halfway = one_go.tracking_start_date.replace(hour=12)
    first, second = (load_config(direction, tmp_path / "parts") for _ in range(2))
    second.restart = True
    if direction == "forward":
        first.tracking_end_date = second.tracking_start_date = halfway
    else:
        first.tracking_start_date = second.tracking_end_date = halfway
    run(first)
    run(second)

    last = CASES[direction][1][-1]
    # The restart file is in single precision
    assert_same(tmp_path / "parts" / last, tmp_path / "one_go" / last, 1e-6)


def test_regions_add_up(load_config, tmp_path):
    """Tracking two parts of a region gives the same total as tracking the whole.

    All three trackers run on the same forcing, which is read only once.
    """
    config = load_config("forward", tmp_path)
    config.tagging_region = (-4, 2, 4, 9)
    composition = compose.tracking(config)
    components = composition["components"]
    del components["output"]
    tagging, tracking = components.pop("tagging"), components.pop("tracker")
    tag = compose.TAG["tag"].name
    composition["links"] = []
    regions = {"whole": [-4, 2, 4, 9], "west": [-4, 2, 0, 9], "east": [0.25, 2, 4, 9]}
    for name, region in regions.items():
        settings = {**tagging["config"], "region": region}
        components[f"tag_{name}"] = {**tagging, "config": settings}
        components[name] = tracking
        composition["links"].append(
            {"from": f"tag_{name}.{tag}", "to": f"{name}.{tag}"}
        )
    result = coupler.run(composition, tmp_path).components

    for key in ("s_track_lower", "s_track_upper", "left_lower", "left_upper"):
        whole, west, east = (result[name].values[key] for name in regions)
        assert west.max() > 0 and east.max() > 0
        np.testing.assert_allclose(west + east, whole, atol=1e-10 * whole.max())
