"""Optional: the Eiffel case (two weeks), compared with the output of version 3.

    python compare_eiffel.py <folder with the ERA5 data, config, mask, and output of version 3>

Needs the packages of demo.sh. Writes to `target/eiffel`.
"""

import re
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import wam2layers_rs
import xarray as xr

HERE = Path(__file__).parent.resolve()
WORK = HERE / "target" / "eiffel"
PROGRAM = HERE / "target" / "release" / "wam2layers"


def area_of_v3(reference):
    """The area of the grid cells in single precision, as in version 3."""
    latitude, longitude = reference.latitude.values, reference.longitude.values
    size = np.abs(longitude[1] - longitude[0])
    north, south = np.minimum(90.0, latitude + 0.5 * size), np.maximum(-90.0, latitude - 0.5 * size)
    sines = abs(np.sin(south * np.pi / 180.0) - np.sin(north * np.pi / 180.0))
    return np.pi / 180.0 * 6.371e6**2 * size * sines


def differences(folder, reference_folder, pattern):
    """Largest difference / largest value, for each variable in all files."""
    worst = {}
    for file in sorted(reference_folder.glob(pattern)):
        expected, found = xr.open_dataset(file), xr.open_dataset(folder / file.name)
        for name in expected.data_vars:
            if expected[name].dtype != "float32" or name.endswith("_bnds"):
                continue
            a, b = expected[name].values, found[name].values
            if largest := abs(a).max():
                worst[name] = max(worst.get(name, 0), float(abs(a - b).max() / largest))
    return ", ".join(f"{name} {error:.1e}" for name, error in worst.items())


def tracked(folder):
    files = sorted(folder.glob("backtrack*.nc"))
    return sum(float(xr.open_dataset(file).e_track.sum()) for file in files)


def main(source):
    WORK.mkdir(parents=True, exist_ok=True)
    text = (source / "config-eiffel.yaml").read_text()
    for option, value in {
        "filename_template": rf"{source}/\1",
        "tagging_region": rf"{source}/\1",
        "preprocessed_data_folder": f"{WORK}/preprocessed",
    }.items():
        text = re.sub(rf"^{option}: (.*)$", f"{option}: {value}", text, flags=re.M)

    def config(name, extra=""):
        output = re.sub(r"^output_folder: .*$", f"output_folder: {WORK}/{name}", text, flags=re.M)
        (WORK / f"{name}.yaml").write_text(output + extra)
        return str(WORK / f"{name}.yaml")

    corrected, like_v3 = config("corrected"), config("like_v3", "\nlike_v3: true\n")
    for stage in ["preprocess", "track"]:
        start = time.perf_counter()
        subprocess.run([PROGRAM, stage, corrected], check=True, capture_output=True)
        seconds = time.perf_counter() - start
        memory = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
        print(f"{stage}: {seconds:.1f} s, at most {memory:.0f} MB so far")

    output = source / "output"
    pattern = "2021*_fluxes_storages.nc"
    print("Preprocessed:", differences(WORK / "preprocessed", source / "preprocessed_data", pattern))
    wam2layers_rs.track(like_v3, verbose=False)
    print("With the mistakes of version 3:", differences(WORK / "like_v3", output, "backtrack*"))
    area = area_of_v3(xr.open_dataset(next(output.glob("backtrack*"))))
    wam2layers_rs.track(like_v3, verbose=False, area=area.astype("f8"))
    print("And with the same area:", differences(WORK / "like_v3", output, "backtrack*"))
    change = tracked(WORK / "corrected") / tracked(output) - 1
    print(f"Corrected: {100 * change:+.2f}% tracked evaporation")


main(Path(sys.argv[1]).resolve())
