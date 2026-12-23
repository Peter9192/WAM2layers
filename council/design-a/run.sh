#!/bin/bash
# Run scripts against the prototype: designs/A/run.sh purist gamer ...
here=$(cd "$(dirname "$0")" && pwd); base=$here/../../base; out=${OUT:-$(mktemp -d)}
ln -sfn "$base/tests" "$out/tests"; cd "$out"
for name in "$@"; do echo "== $name"; MPLBACKEND=agg PYTHONPATH=$here/prototype "$base/.venv/bin/python" "$here/$name.py" || echo "FAILED"; done
