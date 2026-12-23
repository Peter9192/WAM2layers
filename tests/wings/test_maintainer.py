"""The review card and the release number, on small repositories of strangers.

The card itself takes seconds per pull request, so only one is tried here. More examples,
with what the maintainer sees, are in WING.md.
"""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / ".github"))
import release

TAGS = ["v3.3.1", "v3.10.0", "v2.9.9", "v3.0.0-beta.6", "other"]


@pytest.mark.parametrize(
    "kind, new", [("fix", "3.10.1"), ("feature", "3.11.0"), ("results", "4.0.0")]
)
def test_next_version(kind, new):
    assert release.next_version(TAGS, kind) == ("3.10.0", new)


@pytest.fixture
def pull_request(tmp_path):
    """A function that commits a changed file in a copy of this version, and gives the card."""

    def git(*words):
        name = ["-c", "user.name=stranger", "-c", "user.email=stranger@example.com"]
        subprocess.run(
            ["git", *name, *words], cwd=tmp_path, check=True, capture_output=True
        )

    for name in ("src", "tests", "scripts", ".github", "pyproject.toml", "wings.toml"):
        subprocess.run(["cp", "-r", ROOT / name, tmp_path / name], check=True)
    git("init", "-b", "target")
    git("add", "-A")
    git("commit", "-m", "before")

    def propose(path, old, new):
        text = (tmp_path / path).read_text()
        assert text.count(old) == 1
        (tmp_path / path).write_text(text.replace(old, new))
        git("checkout", "-b", "change")
        git("commit", "-am", "change")
        done = subprocess.run(
            [sys.executable, ".github/review.py", "target"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.stdout, done.stderr
        return done.returncode, done.stdout

    return propose


def test_a_mistake_of_a_stranger(pull_request):
    """The real mistake of issue #539: divided by the area of the cell, once too often."""
    path = "src/wam2layers/flow.py"
    code, card = pull_request(
        path, "fall, rise = rain * dt,", "fall, rise = rain * dt / self.area,"
    )
    assert code == 1
    assert (
        "Not ready" in card
        and "A known answer is wrong" in card
        and "The results change" in card
    )


def test_the_same_in_other_words(pull_request):
    path = "src/wam2layers/flow.py"
    code, card = pull_request(
        path, "fall, rise = rain * dt,", "fall, rise = dt * rain,"
    )
    assert code == 0
    assert "No result and no test notices a difference" in card
    assert "noticed 2" in card, "dt / rain and evaporation / dt should be noticed"


def test_a_sentence(pull_request):
    code, card = pull_request(
        "src/wam2layers/moves.py", "Water evaporates into", "Water goes into"
    )
    assert code == 0 and "The same, in four runs" in card
