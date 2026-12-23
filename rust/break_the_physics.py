"""Check the tests: break the model on purpose, and see whether a test fails.

    python break_the_physics.py

Works on a copy in `target/broken`, so your files stay as they are. Takes a few minutes.
"""

import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
COPY = HERE / "target" / "broken" / "rust"

# File, correct code, broken code
MISTAKES = [
    # The limit on the vertical flux
    ("tracking", ".max(-most).min(most) / timestep", " / timestep"),
    ("tracking", "mean[UPPER].min(mean[LOWER]) / (kvf + 1.0)", "mean[UPPER].min(mean[LOWER])"),
    ("tracking", "mean[UPPER].min(mean[LOWER])", "mean[UPPER].max(mean[LOWER])"),
    # Moving excess water to the other layer, and what is lost and gained
    ("tracking", "- excess_upper + excess_lower", "- excess_upper"),
    ("tracking", "let excess_lower = (storage[LOWER] - moisture[LOWER]).max(0.0);", "let excess_lower = 0.0;"),
    ("tracking", "losses[i] += lost;", ""),
    ("tracking", "gains[i] += gained;", ""),
    # Vertical exchange
    ("tracking", "if down >= 0.0 { fraction[UPPER] }", "if down < 0.0 { fraction[UPPER] }"),
    ("tracking", "down * source + mixing", "down * source"),
    ("tracking", "precipitation[i] * scale", "0.0 * scale"),
    ("tracking", "let error_lower = share(s1[LOWER]", "let error_lower = share(s0[LOWER]"),
    # Wind
    ("tracking", "let factor = if total > most", "let factor = if false"),
    ("tracking", "let most = 0.5 *", "let most = 0.6 *"),
    ("tracking", "if flow > 0.0 { fraction_a }", "if flow < 0.0 { fraction_a }"),
    ("tracking", "north[i] - south[i]) * per_area", "south[i] - north[i]) * per_area"),
    ("tracking", "field[layer][0] = field[layer][nx];", ""),
    ("tracking", ".min(1.0);", ";"),
    # Rain, evaporation and the edge
    ("tracking", "+ tag - out", "+ tag"),
    ("tracking", "share(upper[i], upper[i] + lower[i])", "0.5"),
    ("tracking", "let (from, to) = if forward { (s0, s1) }", "let (from, to) = if !forward { (s0, s1) }"),
    ("tracking", "} else if !periodic {", "} else if false {"),
    # Preprocessing
    ("layers", "if k < upper_levels", "if k <= upper_levels"),
    ("layers", "if middle.p < ps", "if true"),
    ("layers", "above.towards(&next, weight)", "above"),
    ("layers", "sum * correction", "sum"),
    ("preprocess", "tp.max(0.0) + e.max(0.0)", "tp.max(0.0)"),
    # Time and files
    ("experiment", "a + weight * (b - a)", "a + 0.0 * weight * (b - a)"),
    ("experiment", "tagging_start <= self.time", "tagging_start < self.time"),
    ("grid", "(lat + half).min(90.0)", "(lat + half)"),
    ("grid", "lon >= west || lon <= east", "lon >= west && lon <= east"),
    ("netcdf", "value * scale + offset", "value * scale"),
]


def passes(command, folder):
    return subprocess.run(command, cwd=folder, capture_output=True).returncode == 0


def main():
    ignore = shutil.ignore_patterns("target", "node_modules", "dist", ".*")
    shutil.rmtree(COPY.parent, ignore_errors=True)
    shutil.copytree(HERE, COPY, ignore=ignore)
    (COPY.parent / "tests").symlink_to(HERE.parent / "tests")
    rust = ["cargo", "test", "--release", "-q", "-p", "wam2layers-core"]
    python = [sys.executable, "-m", "pytest", "-q", str(COPY / "python" / "tests")]
    build = ["cargo", "build", "--release", "-q", "-p", "wam2layers-python"]
    module = HERE / "target" / "broken" / "module" / "wam2layers_rs.so"
    module.parent.mkdir()
    # Python looks here first, before the installed package
    python = ["env", f"PYTHONPATH={module.parent}", *python]

    def check():
        """Which tests notice a mistake?"""
        if not passes(["cargo", "check", "-q", "-p", "wam2layers-core"], COPY):
            return "DOES NOT COMPILE"
        noticed = [] if passes(rust, COPY) else ["Rust"]
        assert passes(build, COPY)
        shutil.copy(COPY / "target" / "release" / "libwam2layers_rs.so", module)
        noticed += [] if passes(python, COPY) else ["Python"]
        return " and ".join(noticed)

    assert check() == "", "the tests should pass before breaking anything"
    missed = 0
    for name, correct, broken in MISTAKES:
        path = COPY / "core" / "src" / f"{name}.rs"
        original = path.read_text()
        assert original.count(correct) == 1, f"{correct!r} is not in {path} exactly once"
        path.write_text(original.replace(correct, broken))
        result = check()
        path.write_text(original)
        missed += result in ("", "DOES NOT COMPILE")
        print(f"{result or 'NOT NOTICED':20}{correct}  ->  {broken or 'nothing'}", flush=True)
    print(f"{len(MISTAKES) - missed} of {len(MISTAKES)} mistakes are noticed")
    sys.exit(missed > 0)


main()
