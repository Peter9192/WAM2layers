"""What keeps the package small: ceilings, who may import what, and who owns the rest.

Growing is possible, but only by raising a number here, so that somebody has to agree.
"""

import ast
import re
import sys
import tomllib
from importlib.metadata import distribution
from pathlib import Path

import pytest

import wam2layers as wam

FOLDER = Path(wam.__file__).parent
DATA = {"numpy", "xarray"}
FILES = {  # file: (ceiling, what it may import from other packages, and from this one)
    "__init__.py": (30, set(), None),
    "moves.py": (230, {"numpy"}, set()),
    "flow.py": (320, DATA, {"moves", "forcing"}),
    "forcing.py": (190, DATA, set()),
    "atmosphere.py": (290, DATA, {"forcing"}),
    "regions.py": (120, DATA, set()),
    "recipes/__init__.py": (10, set(), {"era5", "cmip6"}),
    "recipes/era5.py": (90, DATA, {"atmosphere"}),
    "recipes/cmip6.py": (20, DATA, {"atmosphere"}),
    "exam.py": (540, DATA, set()),  # LAYOUT.md has 330: see COUNCIL_NOTES.md
}
STANDARD = {
    "collections", "dataclasses", "functools", "glob", "hashlib", "importlib", "inspect",
    "itertools", "pathlib", "shutil", "struct", "sys", "tempfile", "types", "warnings",
}  # fmt: skip


ROOT = Path(__file__).parents[1]
MOST_PACKAGES = 10  # installed along with the core; the old package had 59


def core():
    """All files, not only Python: a web page or a table is upkeep too."""
    files = [f for f in FOLDER.rglob("*") if f.is_file() and f.suffix != ".pyc"]
    names = {f.relative_to(FOLDER).as_posix() for f in files}
    return {f for f in names if not f.startswith("wings/")}


def test_no_other_files():
    assert core() == set(FILES)


@pytest.mark.parametrize("name", FILES)
def test_file(name):
    ceiling, others, ours = FILES[name]
    text = (FOLDER / name).read_text()
    assert len(text.splitlines()) <= ceiling
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            assert {n.name.split(".")[0] for n in node.names} <= STANDARD | others
        elif isinstance(node, ast.ImportFrom) and node.level:
            names = {node.module} if node.module else {n.name for n in node.names}
            assert ours is None or names <= ours
            assert "wings" not in names
        elif isinstance(node, ast.ImportFrom):
            assert node.module.split(".")[0] in STANDARD | others


def test_the_whole():
    lines = {f: len((FOLDER / f).read_text().splitlines()) for f in core()}
    assert sum(lines.values()) - lines["exam.py"] <= 1270  # what LAYOUT.md allows


def installed_with(name, seen=()):
    """The package and everything that it needs, on Linux."""
    seen = {*seen, name}
    for line in distribution(name).requires or []:
        other = re.match(r"[\w.-]+", line)[0].lower().replace("_", "-")
        if "extra ==" not in line and "sys_platform" not in line and other not in seen:
            seen = installed_with(other, seen)
    return seen


def test_few_packages():
    packages = installed_with("wam2layers") - {"wam2layers"}
    assert {
        "numpy",
        "pandas",
    } <= packages  # pandas comes with xarray, so we look further
    assert len(packages) <= MOST_PACKAGES, sorted(packages)


def wing_problems(root):
    """No owner, no merge: what is missing in wings.toml, or shouldn't be there."""
    listed = tomllib.loads((root / "wings.toml").read_text())
    folder = root / "src/wam2layers/wings"
    also = {Path(f).stem for wing in listed.values() for f in wing.get("also", [])}
    here = {f.stem for f in folder.iterdir() if not f.name.startswith("_")} - also
    problems = [
        f"{name}: is in wings.toml, but not in the package"
        for name in listed.keys() - here
    ]
    for name in sorted(here):
        wing = listed.get(name, {})
        if not re.fullmatch(r"[\w-]+", wing.get("owner", "")):
            problems.append(
                f"{name}: has no owner in wings.toml. Who repairs it next year?"
            )
        if not (root / f"tests/wings/test_{name}.py").exists():
            problems.append(f"{name}: has no tests/wings/test_{name}.py")
        wanted = {re.match(r"[\w-]+", x)[0].lower() for x in wing.get("needs", [])}
        single = folder / f"{name}.py"
        files = [single]
        for part in [folder / name, *(folder / f for f in wing.get("also", []))]:
            files += part.rglob("*.py") if part.is_dir() else [part]
        files = [f for f in files if f.suffix == ".py" and f.exists()]
        for file in files:
            for node in ast.walk(ast.parse(file.read_text())):
                names = (
                    [n.name for n in node.names] if isinstance(node, ast.Import) else []
                )
                if isinstance(node, ast.ImportFrom) and not node.level:
                    names = [node.module]
                used = {n.split(".")[0] for n in names} - set(sys.stdlib_module_names)
                if missing := used - DATA - {"wam2layers"} - wanted:
                    problems.append(
                        f"{name}: needs {', '.join(sorted(missing))}; say so in wings.toml"
                    )
    return problems


def test_wings_are_complete():
    assert not [p for p in wing_problems(ROOT) if "has no owner" not in p]


@pytest.mark.xfail(
    reason="the council's wings have no owners yet", raises=AssertionError, strict=True
)
def test_wings_have_owners():
    assert not wing_problems(ROOT)


def test_a_wing_without_owner_is_noticed(tmp_path):
    wings, tests = tmp_path / "src/wam2layers/wings", tmp_path / "tests/wings"
    wings.mkdir(parents=True), tests.mkdir(parents=True)
    (wings / "snow.py").write_text("import numpy\nimport torch\n")
    (tmp_path / "wings.toml").write_text("")
    assert len(wing_problems(tmp_path)) == 3  # owner, test, torch
    (tests / "test_snow.py").touch()
    (tmp_path / "wings.toml").write_text(
        '[snow]\nowner = "somebody"\nneeds = ["torch>=2"]\n'
    )
    assert wing_problems(tmp_path) == []
    (wings / "snow.py").unlink()
    assert len(wing_problems(tmp_path)) == 1
