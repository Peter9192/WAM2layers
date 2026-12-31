"""How data was made, and who deserves credit for it, in the attributes of our datasets and files.

- `history` has a line for each step: when, with which version, which function, and all its
  settings. Each step adds itself to what was there, so the output of the tracking has them all.
- `source`, `references`, `license` and `acknowledgement` are those of the original data. The
  script of a dataset fills them in, and everything that we make from it keeps them.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

import xarray as xr

from wam2layers import __version__

CREDIT = ["source", "references", "license", "acknowledgement"]
CITE_US = (
    "WAM2layers: https://doi.org/10.5194/gmd-18-4335-2025 (paper), "
    "https://doi.org/10.5281/zenodo.7010594 (software) and "
    "https://doi.org/10.5194/esd-5-471-2014 (method)"
)


def describe_step(step: str, **settings) -> str:
    """Return a line for the history, such as '2026-12-31T12:00:00Z wam2layers 3.4: track {...}'."""
    now = f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}"
    return f"{now} wam2layers {__version__}: {step} {json.dumps(settings, default=str)}"


def join_history(*parts: str | None) -> str:
    """Return the lines of all parts, each line once. A part can be missing."""
    lines = [line for part in parts if part for line in part.splitlines()]
    return "\n".join(dict.fromkeys(lines))


def read_steps(data: xr.Dataset | xr.DataArray) -> dict[str, dict]:
    """Return the settings of each step in the history, such as {"track": {"timestep": 600}}."""
    steps = {}
    for line in data.attrs.get("history", "").splitlines():
        before, bracket, settings = line.partition(" {")
        if bracket:  # not in lines of other programs, or of older versions
            steps[before.split()[-1]] = json.loads(bracket.strip() + settings)
    return steps


def log_download(folder: str | Path, step: str, **settings) -> None:
    """Write in the folder with the data that we downloaded something, for the history."""
    with open(Path(folder) / "history.txt", "a", encoding="utf-8") as file:
        file.write(describe_step(step, **settings) + "\n")


def read_downloads(folder: str | Path) -> str:
    """Return the history of the downloads in a folder, or nothing if we don't know it."""
    file = Path(folder) / "history.txt"
    return file.read_text(encoding="utf-8").strip() if file.exists() else ""


def add_dates(credit: dict[str, str], downloads: str) -> dict[str, str]:
    """Return the credit with the date of the last download for {accessed}, and its year for {year}.

    Licences and journals ask for these. Without a date, the year is that of now.
    """
    date = downloads.splitlines()[-1][:10] if downloads else ""
    accessed = f"accessed on {date}" if date else "date of access unknown"
    year = date[:4] or str(datetime.now(UTC).year)
    return {k: v.format(accessed=accessed, year=year) for k, v in credit.items()}
