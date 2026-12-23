"""Do the tests notice when the code is wrong? Breaks a copy of the code in several ways.

    python tests/numerics/break_the_code.py [folder for the copy]

Not a test itself: it takes about 10 minutes. For each mistake it shows which test files fail.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).parents[2]
TRACKING, NUMERICS = "tracking/", "numerics/"
# name: (files, text, replacement)
MISTAKES = {
    "nothing broken": ([], "", ""),
    "main: no limit on the vertical flux": (
        [TRACKING + "core.py"],
        "np.minimum(np.abs(fz), stab * flux_limit)",
        "np.abs(fz)",
    ),
    "main: excess water not to the other layer": (
        [TRACKING + "backtrack.py", TRACKING + "forwardtrack.py"],
        "- overshoot_lower + overshoot_upper",
        "- overshoot_lower",
    ),
    "main: north-south wind turned around": (
        [TRACKING + "core.py"],
        'F["fy_" + level] = np.sign(fy)',
        'F["fy_" + level] = -np.sign(fy)',
    ),
    "main: vertical flux turned around": (
        [TRACKING + "core.py"],
        "return np.sign(fz) * fz_stable / dt",
        "return -np.sign(fz) * fz_stable / dt",
    ),
    "scheme: vertical part can empty a layer": (
        [NUMERICS + "scheme.py"],
        "implicit = max(implicit, 1.0 - w[k, j, i] / leaves)",
        "pass",
    ),
    "scheme: no limiter": (
        [NUMERICS + "scheme.py"],
        "phi = min(phi, 2.0 / (1.0 - c), 2.0 * ratio / c if c > 0 else phi)",
        "pass",
    ),
    "scheme: ignore that water leaves on both sides": (
        [NUMERICS + "scheme.py"],
        "this = order if back >= 0 else 1",
        "this = order",
    ),
    "scheme: always the same order of x and y": (
        [NUMERICS + "scheme.py"],
        "reverse_order = not reverse_order",
        "pass",
    ),
    "scheme: residual ignored backward and forward": (
        [NUMERICS + "scheme.py"],
        "return r  # the fraction doesn't change",
        "return 0 * r",
    ),
    "both: north-south wind turned around": (
        [NUMERICS + "case.py"],
        "v[..., 1:-1, :] = -0.5 * (fy",
        "v[..., 1:-1, :] = 0.5 * (fy",
    ),
    "parcels: north-south wind turned around": (
        [NUMERICS + "parcels.py"],
        "v[:, 1:-1] = -(fy",
        "v[:, 1:-1] = (fy",
    ),
    "parcels: jump rates of the layers swapped": (
        [NUMERICS + "parcels.py"],
        "jump[0], jump[1] = up / s[0], down / s[1]",
        "jump[0], jump[1] = down / s[0], up / s[1]",
    ),
    "parcels: speed of the wrong layer after a jump": (
        [NUMERICS + "parcels.py"],
        "west, east = u[k, j, i] / w, u[k, j, i + 1] / w",
        "west, east = u[0, j, i] / w, u[0, j, i + 1] / w",
    ),
}


def failing(copy, tests):
    env = os.environ | {"PYTHONPATH": str(copy / "src"), "MPLBACKEND": "agg"}
    where = [sys.executable, "-c", "import wam2layers; print(wam2layers.__file__)"]
    used = subprocess.run(where, cwd=copy, env=env, capture_output=True, text=True).stdout.strip()
    assert used.startswith(str(copy)), f"testing the wrong code: {used}"
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *tests]
    output = subprocess.run(command, cwd=copy, env=env, capture_output=True, text=True).stdout
    return used, re.findall(r"^(?:FAILED|ERROR) (\S+)", output, flags=re.M), output.splitlines()[-1]


def main():
    base = Path(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp())
    for name, (files, text, replacement) in MISTAKES.items():
        copy = base / "broken"
        shutil.rmtree(copy, ignore_errors=True)
        ignore = shutil.ignore_patterns("__pycache__", "tmp", "*.egg-info")
        shutil.copytree(ROOT / "src", copy / "src", ignore=ignore)
        shutil.copytree(ROOT / "tests", copy / "tests", ignore=ignore)
        for file in files:
            path = copy / "src/wam2layers" / file
            code = path.read_text()
            assert text in code, f"{text!r} is not in {file}"
            path.write_text(code.replace(text, replacement))
        print(f"\n{name}")
        for label, tests in (
            ("tests of main", ["tests/test_workflow.py", "tests/unit"]),
            ("new tests", ["tests/numerics"]),
        ):
            used, failed, last = failing(copy, tests)
            names = sorted({x.split("::")[-1].split("[")[0] for x in failed})
            print(f"  {label}: {last.strip()}\n      " + ", ".join(names), flush=True)
    print(f"\nTested: {used}")


if __name__ == "__main__":
    main()
