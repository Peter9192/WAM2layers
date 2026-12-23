"""What keeps the package small: a ceiling in lines, and who may import what.

Growing is possible, but only by raising a number here, so that somebody has to agree.
"""

import ast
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
    "exam.py": (520, DATA, set()),  # half of it is the list of mistakes and the reader
}
STANDARD = {
    "collections", "dataclasses", "functools", "glob", "hashlib", "importlib", "inspect",
    "itertools", "pathlib", "shutil", "struct", "sys", "tempfile", "types", "warnings",
}  # fmt: skip


def core():
    files = (f.relative_to(FOLDER).as_posix() for f in FOLDER.rglob("*.py"))
    return {f for f in files if not f.startswith("wings/")}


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
