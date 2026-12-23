"""Five pull requests from strangers, and what the maintainer sees of each.

    python scripts/strangers.py

Works in a temporary copy of the last commit. Nothing leaves this computer.
"""

import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).parents[1]
RAIN = "fall, rise = rain * dt, evaporation * dt\n"

# The title that the stranger gives it: file, old text, new text
STRANGERS = {
    "Fix units of precipitation": (  # the real mistake of issue 539: the area counts twice
        "src/wam2layers/flow.py",
        "fall, rise = rain * dt,",
        "fall, rise = rain * dt / self.area,",
    ),
    "Ignore drizzle": (
        "src/wam2layers/flow.py",
        RAIN,
        RAIN + " " * 16 + "fall = np.where(fall < 1e-9 * self.area, 0, fall)\n",
    ),
    "Faster: skip a check that never happens": (
        "src/wam2layers/moves.py",
        "if (out > give).any() or (into > take).any():",
        "if False:",
    ),
    "Fix evaporation of CMIP6": (
        "src/wam2layers/recipes/cmip6.py",
        'evaporation="hfls"',
        "evaporation=lambda data: -data.hfls",
    ),
    "Fix typo": ("README.md", "Midway through", "Halfway through"),
}


def main():
    with tempfile.TemporaryDirectory() as folder:

        def git(*words):
            name = ["-c", "user.name=stranger", "-c", "user.email=stranger@example.com"]
            subprocess.run(
                ["git", *name, *words], cwd=folder, check=True, capture_output=True
            )

        git("clone", ROOT, ".")
        git("branch", "target")
        for title, (path, old, new) in STRANGERS.items():
            git("checkout", "-B", "change", "target")
            file = Path(folder) / path
            text = file.read_text()
            assert text.count(old) == 1, f"{path} no longer has: {old}"
            file.write_text(text.replace(old, new))
            git("commit", "-am", title)
            start = time.perf_counter()
            command = [sys.executable, ".github/review.py", "target"]
            card = subprocess.run(
                command, cwd=folder, capture_output=True, text=True, check=False
            )
            seconds = time.perf_counter() - start
            print(
                f"\n{'=' * 80}\n{title}   ({seconds:.0f} s)\n{'=' * 80}\n{card.stdout}{card.stderr}"
            )


if __name__ == "__main__":
    main()
