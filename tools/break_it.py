"""Break the code on purpose, and see if a test notices.

    python tools/break_it.py          (about 40 minutes: numba compiles everything again)

Works on a copy, and checks that the tests really use that copy.
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).parents[1]
BREAKS = {
    "nothing (all tests should pass)": ("kernel.py", "", ""),
    "no limit on the vertical flux": ("kernel.py", "max(-limit, min(limit, z))", "z"),
    "no limit on the horizontal fluxes": (
        "kernel.py", "room / total if total > room else 1.0", "1.0"),
    "excess water doesn't go to the other layer": (
        "kernel.py", "upper = upper - over_upper + over_lower",
        "upper = upper - over_upper"),
    "excess goes to the other layer, forgets the losses": (
        "kernel.py", "lost += max(0.0, upper - max_upper)", "lost += 0 * max(0.0, upper)"),
    "no ghost cells at the dateline": (
        "kernel.py", "ratio[k, j, 0], ratio[k, j, -1] = ratio[k, j, nx], ratio[k, j, 1]",
        "pass"),
    "no evaporation in the vertical flux": (
        "kernel.py", "- evap[j, i]) * source", ") * source"),
    "one time is skipped while reading": (
        "track.py", "        index = int(index)\n",
        "        index = int(index)\n        index += index == 7\n"),
    "one time is skipped in the two-layer data": (
        "prepare.py", "source.read(offset + step)", "source.read(offset + step + (step == 7))"),
    "missing data is not checked": ("store.py", "if np.isnan(data).any():", "if False:"),
    "one step too many after a crash": (
        "track.py", 'return int(saved["step"]), saved["water"]',
        'return int(saved["step"]) + 1, saved["water"]'),
    "checkpoint in single precision": (
        "track.py", "water=water,", 'water=water.astype("f4").astype("f8"),'),
    "checkpoint before the output, without the output": (
        "track.py", "for name in self.names:\n            self.group[name][index]",
        "for name in self.names[1:]:\n            self.group[name][index]"),
    "checkpoint before the output": (
        "track.py", """                    results.write(after, totals, water)
""", """                    results.save_checkpoint(step, water)
                    results.write(after, totals, water)
"""),
    "tagging in two periods at once": (
        "periods.py", "tagging = start + dt, end", "tagging = start, end"),
}  # fmt: skip


def main():
    only = sys.argv[1:]
    for name, (file, old, new) in BREAKS.items():
        if only and not any(word in name for word in only):
            continue
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder)
            for part in ("src", "tests"):
                ignore = shutil.ignore_patterns("__pycache__", "tmp")
                shutil.copytree(ROOT / part, copy / part, ignore=ignore)
            path = copy / "src/wam2layers/scale" / file
            text = path.read_text()
            if old:
                assert (
                    text.count(old) == 1
                ), f"{old!r} is {text.count(old)} times in {file}"
            path.write_text(text.replace(old, new) if old else text)
            env = {"PYTHONPATH": str(copy / "src"), "PATH": "/usr/bin:/bin"}
            env["NUMBA_CACHE_DIR"] = str(copy / "numba")
            run = lambda *a: subprocess.run(  # noqa: E731
                [sys.executable, "-W", "ignore", *a],
                cwd=copy, env=env, capture_output=True, text=True,
            )  # fmt: skip
            used = run("-c", "import wam2layers; print(wam2layers.__file__)").stdout
            assert used.startswith(folder), f"the tests would use {used}"
            out = run(
                "-m", "pytest", "-q", "tests/test_scale.py", "-p", "no:cacheprovider"
            )
        failed = [
            line.split("::")[1].split(" - ")[0]
            for line in out.stdout.splitlines()
            if line.startswith("FAILED")
        ]
        result = f"{len(failed)} tests fail" if failed else "all tests pass"
        print(f"{name}\n    {result}: {', '.join(failed[:4])}", flush=True)


if __name__ == "__main__":
    main()
