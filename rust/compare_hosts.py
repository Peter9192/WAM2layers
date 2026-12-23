"""Do all hosts give the same numbers? Compares complete output files, byte by byte.

    python compare_hosts.py              program, Python package, and web engine in Node
    python compare_hosts.py --browser    also in a real browser (needs `playwright`)

Run demo.sh first: it builds everything, and calls this script.
"""

import contextlib
import hashlib
import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import wam2layers_rs
import xarray as xr

HERE = Path(__file__).parent.resolve()
DATA = HERE.parent / "tests" / "test_data"
DIST = HERE / "web" / "dist"
PROGRAM = HERE / "target" / "release" / "wam2layers"

# The same as in web/run_cases.js: config, preprocess, track
CASES = [
    ("config_rhine.yaml", True, True),
    ("config_west_africa.yaml", False, True),
    ("config_rhine_pl.yaml", True, False),
]
REFERENCE = {
    "2022-08-31_fluxes_storages.nc": "preprocessed_data/2022-08-31_fluxes_storages.nc",
    "2020-01-01_fluxes_storages.nc": "preprocessed_data/2020-01-01_fluxes_storages.nc",
    "backtrack_2022-08-31T18-00.nc": "backtrack_2022-08-31T18-00.nc",
    "forwardtrack_1979-07-01T23-00.nc": "forwardtrack_1979-07-01T23-00.nc",
}


def in_folder(run, result, extra_config=""):
    """Run all cases in a new folder, and return `result` of every new file.

    The configs have paths relative to the root of the repository. The config is stored in the
    output, so the files are only the same if we don't change it.
    """
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        (folder / "tests").mkdir()
        (folder / "tests" / "test_data").symlink_to(DATA)
        for config, preprocess, track in CASES:
            text = (DATA / config).read_text() + extra_config
            (folder / config).write_text(text)
            if preprocess:
                run("preprocess", config, folder)
            if track:
                run("track", config, folder)
        files = sorted(folder.glob("tests/tmp/*/*.nc"))
        return {file.name: result(file) for file in files}


def fingerprint(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def difference_with_v3(file):
    """Sum of absolute differences / sum, for the variable with the largest difference."""
    if file.name not in REFERENCE:
        return None
    expected = xr.open_dataset(DATA / "verify_output" / REFERENCE[file.name])
    found = xr.open_dataset(file)
    errors = {}
    for name in set(expected.data_vars) & set(found.data_vars):
        a, b = expected[name].values, found[name].values
        if a.dtype == "float32" and abs(a).sum() > 0:
            errors[name] = abs(a - b).sum() / abs(a).sum()
    worst = max(errors, key=errors.get)
    return f"{errors[worst]:.1e} ({worst})"


def program(threads):
    def run(stage, config, folder):
        environment = os.environ | {"RAYON_NUM_THREADS": str(threads)}
        command = [PROGRAM, stage, config]
        subprocess.run(command, cwd=folder, env=environment, check=True, capture_output=True)

    return in_folder(run, fingerprint)


def python_package(result=fingerprint, extra_config=""):
    def run(stage, config, folder):
        os.chdir(folder)
        getattr(wam2layers_rs, stage)(config)

    before = os.getcwd()
    try:
        with open(os.devnull, "w") as nothing, contextlib.redirect_stdout(nothing):
            return in_folder(run, result, extra_config)
    finally:
        os.chdir(before)


def input_files():
    files = [DATA / config for config, _, _ in CASES]
    files += [*DATA.glob("era5*/*.nc"), *DATA.glob("region*.nc")]
    files += [DATA / "verify_output/preprocessed_data/1979-07-01_fluxes_storages.nc"]
    return files


def node():
    script = f"""
        import {{ readFileSync }} from "node:fs";
        import {{ basename }} from "node:path";
        import init, {{ Model }} from "{DIST}/engine/wam2layers.js";
        import {{ runCases }} from "{HERE}/web/run_cases.js";
        await init({{ module_or_path: readFileSync("{DIST}/engine/wam2layers_bg.wasm") }});
        const files = {json.dumps([str(file) for file in input_files()])};
        const read = (name) => [basename(name), new Uint8Array(readFileSync(name))];
        const inputs = Object.fromEntries(files.map(read));
        console.log(JSON.stringify(await runCases(Model, inputs)));
    """
    command = ["node", "--no-warnings", "--input-type=module", "--eval", script]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


def browser():
    """The same, in Chromium without a window."""
    from playwright.sync_api import sync_playwright

    with tempfile.TemporaryDirectory() as folder:
        site = Path(folder) / "site"
        shutil.copytree(DIST, site)
        shutil.copy(HERE / "web" / "run_cases.js", site)
        (site / "inputs").mkdir()
        for file in input_files():
            shutil.copy(file, site / "inputs")
        with serve(site) as url, sync_playwright() as playwright:
            # CHROMIUM: use this browser, instead of the one that belongs to playwright
            chromium = playwright.chromium.launch(
                executable_path=os.environ.get("CHROMIUM")
            )
            page = chromium.new_page()
            page.goto(url)
            names = [file.name for file in input_files()]
            hashes = page.evaluate(
                """async (names) => {
                    const engine = await import("./engine/wam2layers.js");
                    const { runCases } = await import("./run_cases.js");
                    await engine.default();
                    const read = async (name) =>
                        [name, new Uint8Array(await (await fetch(`inputs/${name}`)).arrayBuffer())];
                    const inputs = Object.fromEntries(await Promise.all(names.map(read)));
                    return runCases(engine.Model, inputs);
                }""",
                names,
            )
            chromium.close()
            return hashes


class serve:
    """Show a folder at a local address, only for this computer."""

    def __init__(self, folder):
        class Handler(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *arguments):
                super().__init__(*arguments, directory=folder)

            def log_message(self, *arguments):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self.server.server_port}/"

    def __exit__(self, *arguments):
        self.server.shutdown()


def main():
    hosts = {
        "program, 1 thread": lambda: program(1),
        "program, 8 threads": lambda: program(8),
        "Python package": python_package,
        "web engine in Node": node,
    }
    if "--browser" in sys.argv:
        hosts["web engine in Chromium"] = browser

    print("Difference with version 3 (total of absolute differences / total), worst variable:")
    repeated = python_package(difference_with_v3, "\nlike_v3: true\n")
    corrected = python_package(difference_with_v3)
    print(f"  {'':34}{'with its known mistakes':38}corrected")
    for name in REFERENCE:
        print(f"  {name:34}{repeated[name]:38}{corrected[name]}")

    hashes = {}
    for host, run in hosts.items():
        start = time.perf_counter()
        hashes[host] = run()
        hosts[host] = time.perf_counter() - start

    first, *others = hashes.values()
    assert len(first) == 10, "some output is missing"
    print(f"\nSame bytes in all {len(first)} output files?")
    names = {name for files in hashes.values() for name in files}
    different = sorted(name for name in names if len({h.get(name) for h in hashes.values()}) > 1)
    for host, files in hashes.items():
        same = sum(files.get(name) == first[name] for name in first)
        print(f"  {host:26}{same:3} of {len(first)} the same as the first   ({hosts[host]:.2f} s)")
    for name in different:
        print(f"  DIFFERENT: {name}")
    sys.exit(bool(different))


if __name__ == "__main__":
    main()
