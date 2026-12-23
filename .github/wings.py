"""Test each wing in wings.toml on its own, with the packages that it needs.

A wing that fails is the business of its owner. With --issues (the monthly check), it
opens an issue for the owner, unless there is one already.
"""

import subprocess
import sys
import tomllib
from pathlib import Path


def test(name, needs):
    if needs:
        done = subprocess.run(["uv", "pip", "install", "--quiet", *needs], check=False)
        if done.returncode:
            return False
    tests = [str(x) for x in (Path(f"tests/wings/test_{name}.py"),) if x.exists()]
    return (
        bool(tests)
        and not subprocess.run(
            [sys.executable, "-m", "pytest", "-q", *tests], check=False
        ).returncode
    )


def issue(name, owner):
    title = f"The wing {name} fails"
    found = subprocess.run(["gh", "issue", "list", "--search", f"in:title {title}", "--json", "number", "--jq", ".[].number"],
                           capture_output=True, text=True, check=True).stdout  # fmt: skip
    if not found.strip():
        body = f"@{owner}, the monthly check of your wing fails. If nobody repairs it in three months, it leaves the package."
        subprocess.run(["gh", "issue", "create", "--title", title, "--body", body], check=True)


if __name__ == "__main__":
    wings = tomllib.loads(Path("wings.toml").read_text())
    failing = {n: w for n, w in wings.items() if not test(n, w.get("needs", []))}
    for name, wing in failing.items():
        print(f"::warning title=Wing {name}::fails; {wing['owner']} decides what to do")
        if "--issues" in sys.argv:
            issue(name, wing["owner"])
    sys.exit(bool(failing) and "--issues" not in sys.argv)
