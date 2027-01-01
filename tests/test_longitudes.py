"""Preprocessing and tracking, with all ways to store the longitudes of a region.

Weather doesn't depend on how we number the longitudes. So we compare each case with the
same weather in one piece, with longitudes that simply continue beyond 180 or 360.
"""

import numpy as np
import pytest
import xarray as xr
from command_line import run as run_command
from command_line import write_config

from wam2layers import preprocessing
from wam2layers.datasets import era5

STEP = 20  # degrees
REGIONS = {  # the first longitude, and the number of columns
    "crosses nothing": (20, 7),
    "crosses Greenwich": (-60, 7),
    "crosses the antimeridian": (120, 7),
    "crosses both": (120, 15),
    "global": (40, 18),
}


def from_0_to_360(longitude):
    return longitude % 360


def from_minus_180_to_180(longitude):
    return (longitude + 180) % 360 - 180


def random_field(seed, low, high, longitude, **levels):
    coords = levels | {"latitude": [40.0, 20, 0, -20, -40], "longitude": longitude}
    shape = [len(values) for values in coords.values()]
    values = np.random.default_rng(seed).uniform(low, high, shape)
    return xr.DataArray(values, coords)


def store(data, convention):
    """Store the columns with other longitudes, in increasing order."""
    return data.assign_coords(longitude=convention(data.longitude)).sortby("longitude")


@pytest.mark.parametrize("direction", ["forward", "backward"])
@pytest.mark.parametrize("convention", [from_0_to_360, from_minus_180_to_180])
@pytest.mark.parametrize("region", REGIONS)
def test_longitudes(tmp_path, monkeypatch, region, convention, direction):
    first, n_columns = REGIONS[region]
    longitude = first + STEP * np.arange(n_columns, dtype=float)
    tags = random_field(0, 0, 1, longitude).rename("tagging_region")

    def run(name, convention):
        """Preprocess and track. Without a convention, keep everything in one piece."""

        def read_hour(time):
            seed, levels = time.hour, {"level": [100, 120]}
            data = xr.Dataset(
                {
                    "u": random_field([seed, 1], -30, 30, longitude, **levels),
                    "v": random_field([seed, 2], -30, 30, longitude, **levels),
                    "q": random_field([seed, 3], 0.004, 0.006, longitude, **levels),
                    "sp": random_field(5, 1e5, 1e5, longitude),
                    "precip": random_field([seed, 6], 0, 1e-4, longitude),
                    "evap": random_field([seed, 7], 0, 1e-4, longitude),
                }
            )
            data = data.assign_coords(time=time)
            return store(data, convention) if convention else data

        def load(files, times, *settings):
            data = xr.concat([read_hour(time) for time in times], "time")
            top, bottom = era5.level_edges(data.sp, data.level.values)
            return data.assign(top=top, bottom=bottom)

        # The files that the tracking uses always have longitudes from -180 to 180
        region_file = store(tags, from_minus_180_to_180) if convention else tags
        (tmp_path / name).mkdir()
        region_file.to_netcdf(tmp_path / name / "region.nc")
        dates = {}
        for stage in ["preprocess", "tracking", "tagging"]:  # two hours is enough
            dates[f"{stage}_start_date"] = "2022-08-31T00:00"
            dates[f"{stage}_end_date"] = "2022-08-31T02:00"
        config_file = tmp_path / f"{name}.yaml"
        write_config(
            config_file,
            "tests/test_data/config_rhine.yaml",
            timestep=1800,
            tracking_direction=direction,
            periodic_boundary=None,  # follows from the longitudes
            preprocessed_data_folder=tmp_path / name / "input",
            output_folder=tmp_path / name / "output",
            tagging_region=tmp_path / name / "region.nc",
            **dates,
        )

        with monkeypatch.context() as patch:
            patch.setattr(era5, "load", load)
            if not convention:
                patch.setattr(preprocessing, "ensure_longitude_range", lambda ds: ds)
                patch.setattr(preprocessing, "check_input", lambda *settings: None)
            run_command("preprocess", "era5", config_file)
            run_command("track", config_file)
        output = xr.open_mfdataset(str(tmp_path / name / "output/*track_*.nc")).load()
        return store(output, from_0_to_360)

    expected, result = run("in_one_piece", None), run("stored", convention)

    found = ["e_track"] if direction == "backward" else ["p_track_lower"]
    known = expected[found[0]].sum(["time", "latitude"]) > 0
    assert known.sum() == (n_columns if region == "global" else n_columns - 2)
    for name in [*found, "losses", "s_track_lower_restart", "s_track_upper_restart"]:
        np.testing.assert_allclose(result[name], expected[name], rtol=1e-5, atol=1e-12)
