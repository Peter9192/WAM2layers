"""Compare with the output of version 3 for the small cases (and Eiffel, if you have it).

    python tests/compare_with_v3.py [folder with the Eiffel reference]

Uses like_v3=True. Without it the numbers differ because of the repaired bugs.
"""

import importlib
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import xarray as xr

import wam2layers as wam

HERE = Path(__file__).parent / "test_data"
OUT = HERE / "verify_output"


def differences(result, reference):
    """Largest difference of each variable, as part of its largest value."""
    reference = reference.squeeze(drop=True)
    ours = {
        "s_track_upper_restart": result.s_track_upper,
        "s_track_lower_restart": result.s_track_lower,
        "losses": result.left_domain + result.lost,
        "gains": result.gained,
    }
    if "e_track" in result:
        ours |= {"e_track": result.e_track, "tagged_precip": result.tagged_precip}
    else:
        reference = reference.assign(p_track=reference.p_track_lower + reference.p_track_upper)
        ours |= {"p_track": result.p_track, "tagged_evap": result.tagged_evap}
    out = {}
    for name, field in ours.items():
        there = reference[name].values
        assert field.shape == there.shape
        out[name] = float(np.abs(field.values - there).max() / max(np.abs(there).max(), 1e-30))
    return out


@contextmanager
def area_of_v3(on=True):
    """Calculate the area of the cells in single precision, like version 3."""
    module = importlib.import_module("wam2layers.track")
    ours = module.cell_area

    def single(data):
        lat = data.latitude.values.astype("float32")
        width = np.float32(abs(data.longitude.values[1] - data.longitude.values[0]))
        south = np.sin(np.maximum(-90.0, lat - 0.5 * width) * np.pi / 180.0)
        north = np.sin(np.minimum(90.0, lat + 0.5 * width) * np.pi / 180.0)
        return np.pi / 180.0 * 6.371e6**2 * width * abs(south - north)

    module.cell_area = single if on else ours
    try:
        yield
    finally:
        module.cell_area = ours


def rhine(like_v3=True, same_area=False):
    # Not from verify_output/preprocessed_data: precipitation is 5e-10 there where it is dry
    data = wam.prepare_era5(HERE / "era5")
    # Version 3 also tags in the step before the start of the event, hence 11:50
    with area_of_v3(same_area):
        result = wam.track(
            data,
            HERE / "region_rhine.nc",
            ("2022-08-31T11:50", "2022-08-31T23:00"),
            timestep=600,
            output="6h",
            like_v3=like_v3,
        )
    reference = xr.open_dataset(OUT / "backtrack_2022-08-31T18-00.nc")
    return differences(result.sel(time="2022-08-31T18:00"), reference)


def volta(like_v3=True, same_area=False):
    data = xr.open_dataset(OUT / "preprocessed_data/1979-07-01_fluxes_storages.nc")
    # Version 3 also tags in the step after the end of the event, hence 12:10
    with area_of_v3(same_area):
        result = wam.track(
            data,
            HERE / "region_lake_volta.nc",
            ("1979-07-01T00:00", "1979-07-01T12:10"),
            direction="forward",
            timestep=600,
            output="6h",
            like_v3=like_v3,
        )
    reference = xr.open_dataset(OUT / "forwardtrack_1979-07-01T23-00.nc")
    return differences(result.sel(time="1979-07-01T18:00"), reference)


def eiffel(folder, like_v3=True, same_area=False):
    """Two weeks, with the preprocessed data of version 3."""
    folder = Path(folder)
    data = xr.open_mfdataset(str(folder / "preprocessed_data/*.nc"), data_vars="minimal")
    start = time.time()
    with area_of_v3(same_area):
        result = wam.track(
            data,
            folder / "region-eiffel.nc",
            ("2021-07-12T23:52", "2021-07-15T00:00"),
            timestep=480,
            like_v3=like_v3,
        )
    print(f"tracking Eiffel took {time.time() - start:.1f} s")
    worst = {}
    for file in sorted((folder / "output").glob("backtrack_*.nc")):
        day = file.stem[10:20]
        for name, value in differences(
            result.sel(time=day).squeeze(), xr.open_dataset(file)
        ).items():
            worst[name] = max(worst.get(name, 0), value)
    return worst


if __name__ == "__main__":
    cases = {"Rhine, backward": rhine, "West Africa, forward": volta}
    if len(sys.argv) > 1:
        cases["Eiffel, backward"] = lambda **kw: eiffel(sys.argv[1], **kw)
    for name, case in cases.items():
        for note, options in {
            "": {},
            "- also with the area of the cells of version 3": {"same_area": True},
            "- with the bugs of version 3 repaired": {"like_v3": False},
        }.items():
            print(name, note)
            for variable, value in case(**options).items():
                print(f"    {variable:24}{value:10.1e}")
