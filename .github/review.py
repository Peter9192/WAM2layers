"""What does this pull request do to the model? One card, for the contributor and the maintainer.

    python .github/review.py origin/main

It runs the version before and the version after, and answers what a reviewer would have to
find out by hand: do the results change, does somebody check the new lines, and what does it
cost to keep? It writes nothing outside a temporary folder, and needs no rights on GitHub.
"""

import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tokenize
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if len(sys.argv) > 2:  # CI runs the version of the base branch, on the files of the pull request
    ROOT = Path(sys.argv[2]).resolve()
PACKAGE = "src/wam2layers/"
PHYSICS = ("moves", "flow", "forcing", "atmosphere", "regions")
GUARDS = ("pyproject.toml", "tests/test_ceilings.py", "wings.toml")
MOST_BROKEN = 60  # lines to break, at about a second each per core

# Runs in a new process, with one of the two versions of the package
NUMBERS = """
import json, sys, warnings
import numpy as np, wam2layers as wam
warnings.simplefilter("ignore")
data, out = sys.argv[1] + "/tests/test_data/", sys.argv[2]
stored = data + "verify_output/preprocessed_data/"
def rhine(forcing, day):
    return dict(rain=wam.region(data + "region_rhine.nc", forcing) * wam.during(forcing, day + "T12"))
def one(name, make, tag):
    forcing = make()
    output = wam.track(forcing, **tag(forcing))
    kg, total = wam.budget(output), float(wam.budget(output).tagged)
    np.save(f"{out}/{name}.npy", (output.found * output.area).values)
    return dict(kg=total) | {n: float(kg[n]) / total for n in ("found", "edge", "in_air", "unexplained")}
runs = {
  "Rhine, backward": (lambda: wam.open_forcing(stored + "2022-08-31_fluxes_storages.nc"), lambda f: rhine(f, "2022-08-31")),
  "Volta, forward": (lambda: wam.open_forcing(stored + "1979-07-01_fluxes_storages.nc"),
      lambda f: dict(evaporation=wam.region(data + "region_lake_volta.nc", f))),
  "Rhine, from raw model levels": (lambda: wam.to_layers(wam.open_atmosphere(data + "era5/*.nc", wam.recipes.era5)), lambda f: rhine(f, "2022-08-31")),
  "Rhine, from raw pressure levels": (lambda: wam.to_layers(wam.open_atmosphere(data + "era5_pl/*.nc", wam.recipes.era5)), lambda f: rhine(f, "2020-01-01")),
}
result = {}
for name, (make, tag) in runs.items():
    try: result[name] = one(name, make, tag)
    except Exception as error: result[name] = f"{type(error).__name__}: {error}"[:200]
print(json.dumps(result))
"""

# The known answers of one exam, on the code of another version
EXAM = """
import json, sys
import wam2layers as wam
exam = sys.modules["wam2layers.exam"]
print(json.dumps([[c.name, c.message] for c in wam.exam() if not c.passes]))
"""
LISTED = """
import json, sys
import wam2layers as wam
exam = sys.modules["wam2layers.exam"]
print(json.dumps([c.__name__ for c in exam.CASES] + [m.name for m in exam.MISTAKES]))
"""


def git(*words):
    return subprocess.run(
        ["git", *words], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout


def run(source, code, *words):
    env = os.environ | {"PYTHONPATH": str(source), "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run(
        [sys.executable, "-c", code, *map(str, words)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode:
        return done.stderr.strip().splitlines()[-1]
    return json.loads(done.stdout.splitlines()[-1])


def unpack(commit, folder):
    data = subprocess.run(
        ["git", "archive", commit, "src", "tests"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    )
    with tarfile.open(fileobj=io.BytesIO(data.stdout)) as files:
        files.extractall(folder, filter="data")


# --- Do the results change? -----------------------------------------------------------------


def numbers(old, new, folder):
    """Rows of a table, and whether anything changed."""
    import numpy as np

    maps = {}
    for name, source in (("old", old), ("new", new)):
        (folder / name / "maps").mkdir()
        maps[name] = run(source / "src", NUMBERS, old, folder / name / "maps")
    if isinstance(maps["old"], str):
        return ["The version before has no results to compare with: " + maps["old"]], True
    if isinstance(maps["new"], str):
        return ["**The package can't be used:** " + maps["new"]], True
    rows, changed = (
        [
            "| | found | edge | in the air | unexplained | misplaced |",
            "|---|---|---|---|---|---|",
        ],
        False,
    )
    for name, before in maps["old"].items():
        after = maps["new"][name]
        if isinstance(before, str) or isinstance(after, str):
            rows.append(f"| {name} | {before if isinstance(after, dict) else after} | | | | |")
            changed |= before != after
            continue
        a, b = (np.load(folder / x / "maps" / f"{name}.npy") for x in ("old", "new"))
        largest = abs(a - b).max() / abs(a).max()
        shares = [abs(after[k] - before[k]) for k in ("found", "edge", "in_air", "unexplained")]
        same = largest < 1e-6 and max(shares) < 1e-6 and abs(after["kg"] / before["kg"] - 1) < 1e-6
        changed |= not same
        cells = [
            f"{before[k]:.1%} → {after[k]:.1%}" for k in ("found", "edge", "in_air", "unexplained")
        ]
        elsewhere = abs(a / a.sum() - b / b.sum()).sum() / 2
        rows.append(
            f"| {name} | "
            + (" | ".join(cells) + f" | {elsewhere:.1%} |" if not same else "the same | | | | 0 |")
        )
    return rows, changed


# --- Does somebody check the new lines? -----------------------------------------------------

SWAPS = {"+": "-", "-": "+", "*": "/", "/": "*", "<": ">", ">": "<", "<=": ">", ">=": "<", "==": "!=",
         "!=": "==", "+=": "-=", "-=": "+=", "*=": "/=", "/=": "*=", "maximum": "minimum", "minimum": "maximum",
         "and": "or", "or": "and", "True": "False", "False": "True", "before": "after", "after": "before",
         "min": "max", "max": "min", "east": "north", "north": "east"}  # fmt: skip


def added_lines(base, path):
    """Numbers of the lines that the pull request adds or changes."""
    lines = set()
    for start, size in re.findall(
        r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@",
        git("diff", "-U0", base, "--", path),
        re.MULTILINE,
    ):
        lines |= set(range(int(start), int(start) + int(size or 1)))
    return lines


def broken_versions(base, path):
    """(line number, the line, the file with one word changed) for each word of the new lines."""
    text, lines = (ROOT / path).read_text(), added_lines(base, path)
    rows = text.splitlines(keepends=True)
    for kind, word, (row, column), (_, end), _ in tokenize.generate_tokens(
        io.StringIO(text).readline
    ):
        if (
            row not in lines
            or rows[row - 1].lstrip().startswith(("import", "from", "def", "raise"))
            or "_like(" in rows[row - 1]
        ):
            continue
        other = SWAPS.get(word)
        if kind == tokenize.NUMBER:
            other = str(float(word) + 1) if "." in word or "e" in word else str(int(word) + 1)
        if other:
            line = rows[row - 1][:column] + other + rows[row - 1][end:]
            yield (
                path,
                row,
                line.strip(),
                "".join([*rows[: row - 1], line, *rows[row:]]),
            )


def nobody_notices(broken):
    """Run the known answers on a broken version; None if one of them fails."""
    path, row, line, text = broken
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "src"
        subprocess.run(["cp", "-r", str(ROOT / "src"), str(source)], check=True)
        (Path(folder) / path).write_text(text)
        return None if run(source, EXAM) else (path, row, line)


def unchecked(base, files):
    broken = [b for f in files for b in broken_versions(base, f)]
    some = broken[:: -(-len(broken) // MOST_BROKEN) or 1]
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        missed = [m for m in pool.map(nobody_notices, some) if m]
    return len(some), missed


# --- The card -------------------------------------------------------------------------------


def about_the_physics(base, old, new, files, card):
    rows, changed = numbers(old, new, new.parent)
    same = ["The same, in four runs: both directions, stored layers and raw data."]
    card.text += ["### Results", *(rows if changed else same), ""]
    if changed:
        card.decide("The results change. Say in the description why the new ones are better, "
                    "and what a user will see. A scientist should agree")  # fmt: skip
    failing = run(new / "src", EXAM)
    card.same = not changed and not undone_is_noticed(old)
    if failing:
        card.repair(f"A known answer is wrong: {said(failing)}")
    exam = PACKAGE + "exam.py"
    if exam in files and (old / exam).exists() and (new / exam).exists():  # moving the goalposts?
        after = run(new / "src", LISTED)
        if gone := set(run(old / "src", LISTED)) - set([] if isinstance(after, str) else after):
            card.decide(f"The exam no longer has: {', '.join(sorted(gone))}")
        ours = (new / exam).read_text()
        shutil.copy(old / exam, new / exam)
        earlier = run(new / "src", EXAM)
        (new / exam).write_text(ours)
        if earlier and earlier != failing:
            card.decide(f"By the exam of before, this code is wrong: {said(earlier)}")
    if failing:
        return
    for f in (f for f in files if "/recipes/" in f and "__init__" not in f):
        card.decide(
            f"No known answer covers `{f[len(PACKAGE) :]}`. On which real files was it tried"
        )
    count, missed = unchecked(base, [f for f in files if Path(f).stem in PHYSICS])
    noticed = f"the known answers noticed {count - len(missed)}."
    card.text.append("### Are the new lines checked?")
    if count:
        card.text.append(f"{count} small mistakes were made in them, one at a time; {noticed}")
    else:
        card.text.append("There is nothing in them to break: no numbers, signs or comparisons.")
    for path, row, line in missed[:8]:
        card.text.append(f"- not noticed: `{path[len(PACKAGE) :]}`, line {row}: `{line}`")
    card.text.append("")
    if missed:
        card.decide(f"Nobody checks {len(missed)} of {count} small mistakes in the new lines. "
                    "Add a known answer to `exam.py`, or say why it doesn't matter")  # fmt: skip


def undone_is_noticed(old):
    """Do the tests of the pull request notice when its code is put back as it was?"""
    skip = [f"--ignore=tests/{x}" for x in ("wings", "test_exam.py", "test_ceilings.py")]
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *skip],
        cwd=ROOT,
        env=os.environ | {"PYTHONPATH": str(old / "src")},
        capture_output=True,
        check=False,
    )
    return done.returncode == 1


def said(failing):
    if isinstance(failing, str):
        return failing
    return "; ".join(f"**{name}** ({message})" for name, message in failing[:3])


def about_the_upkeep(base, old, new, files, card):
    def size(folder):
        files = (f for f in (folder / PACKAGE).rglob("*.py") if "wings" not in f.parts)
        return sum(len(f.read_text().splitlines()) for f in files)

    def needs(text):
        lines = tomllib.loads(text)["project"]["dependencies"]
        return {re.match(r"[\w.-]+", line)[0] for line in lines}

    a, b = size(old), size(new)
    card.text += ["### Upkeep", f"- lines in the core: {a} → {b} ({b - a:+d})"]
    before = needs(git("show", f"{base}:pyproject.toml"))
    if more := needs((ROOT / "pyproject.toml").read_text()) - before:
        card.decide(f"Everybody has to install {', '.join(more)} too. Could it be a wing")
    list_of_wings = ROOT / "wings.toml"
    listed = tomllib.loads(list_of_wings.read_text()) if list_of_wings.exists() else {}
    start = PACKAGE + "wings/"
    for wing in sorted({f[len(start) :].split("/")[0] for f in files if f.startswith(start)}):
        wing = wing.removesuffix(".py")
        if wing.startswith("_"):
            continue
        if owner := listed.get(wing, {}).get("owner"):
            card.text.append(f"- the wing `{wing}`: {owner} decides about it")
        else:
            card.repair(f"The wing `{wing}` has no owner in `wings.toml`. Who repairs it next year")
    if guards := [f for f in files if f.startswith(".github/") or f in GUARDS]:
        card.decide(f"Look well at {', '.join(guards)}: they guard the rest")
    here = [ROOT / f for f in files if f != "uv.lock" and (ROOT / f).is_file()]
    if large := [f.name for f in here if f.stat().st_size > 300_000]:
        card.repair(f"Large files stay in the repository forever: {', '.join(large)}")
    card.text.append(f"- files: {len(files)}")


class Card:
    def __init__(self):
        self.repairs, self.decisions, self.text = [], [], []
        self.same = False  # with the core changed
        self.repair, self.decide = self.repairs.append, self.decisions.append

    def show(self, files):
        if self.repairs:
            verdict = "Not ready: please repair this first"
        elif self.decisions:
            verdict = "Needs a decision"
        elif files == ["uv.lock"]:
            verdict = "Only packages change: merge if the tests pass"
        elif self.same:
            verdict = "No result and no test notices a difference"
            self.decide("Is it only the same in other words? Then read it, and merge if the tests "
                        "pass. If something changes for users, ask for a test that shows it")  # fmt: skip
        else:
            verdict = "Read it, and merge if the tests pass"
        points = [f"{i}. {x}." for i, x in enumerate(self.repairs + self.decisions, 1)]
        return "\n".join([f"## {verdict}", "", *points, "", *self.text])


def main(base):
    base, card = git("merge-base", base, "HEAD").strip(), Card()
    files = git("diff", "--name-only", "--no-renames", base, "HEAD").splitlines()
    core = [f for f in files if f.startswith(PACKAGE) and f.endswith(".py") and "/wings/" not in f]
    with tempfile.TemporaryDirectory() as folder:
        old, new = Path(folder) / "old", Path(folder) / "new"
        unpack(base, old)
        unpack("HEAD", new)
        if core:
            about_the_physics(base, old, new, core, card)
        about_the_upkeep(base, old, new, files, card)
    text = card.show(files)
    print(text)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        Path(summary).write_text(text)
    sys.exit(bool(card.repairs))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "origin/main")
