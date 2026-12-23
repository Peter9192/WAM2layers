"""The next version: its number, and whether that number is honest.

    python .github/release.py fix        3.3.1 -> 3.3.2
    python .github/release.py feature    3.3.1 -> 3.4.0
    python .github/release.py results    3.3.1 -> 4.0.0: the same question gets another answer

It stops if the results differ from those of the last release and you didn't say so. It then
writes the version in the package, but publishes nothing: that is the work of
workflows/publish.yaml. Nothing is committed to main; only the tag has the new number.
"""

import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from review import ROOT, git, numbers, unpack

KINDS = ["results", "feature", "fix"]


def next_version(tags, kind):
    """tags: such as v3.3.1; test versions such as v3.0.0-beta.6 don't count."""
    versions = [
        tuple(map(int, m.groups())) for t in tags if (m := re.fullmatch(r"v(\d+)\.(\d+)\.(\d+)", t))
    ]
    last = max(versions)
    k = KINDS.index(kind)
    new = [*last[:k], last[k] + 1, 0, 0][:3]
    return ".".join(map(str, last)), ".".join(map(str, new))


def main(kind):
    last, new = next_version(git("tag").split(), kind)
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        unpack(f"v{last}", folder / "old")
        unpack("HEAD", folder / "new")
        rows, changed = numbers(folder / "old", folder / "new", folder)
    print("\n".join(rows), file=sys.stderr)
    if changed and kind != "results":
        sys.exit(f"The results differ from {last}. Then the release is 'results', not '{kind}'")
    file = ROOT / "src/wam2layers/__init__.py"
    text, count = re.subn(
        r'^__version__ = ".*"$', f'__version__ = "{new}"', file.read_text(), flags=re.MULTILINE
    )
    assert count == 1, "the package has no version to replace"
    file.write_text(text)
    print(new)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in KINDS:
        sys.exit(__doc__)
    main(sys.argv[1])
