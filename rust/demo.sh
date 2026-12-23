#!/bin/bash
# Build the program, the Python package and the web page; check that they give the same numbers;
# and show the web page. Needs: cargo (Rust 1.84 or later, with the target
# wasm32-unknown-unknown), wasm-pack, node and uv. Everything else is downloaded into `target`.
#
#   ./demo.sh          build, check, and show the page at http://localhost:8000
#   ./demo.sh check    build and check, without the page
set -e
cd "$(dirname "$0")"

echo "== Building the program"
cargo build --quiet --release --package wam2layers-cli

echo "== Building the Python package"
unset CONDA_PREFIX
export VIRTUAL_ENV="$PWD/target/venv"
[ -d "$VIRTUAL_ENV" ] || uv venv --quiet --python 3.12 "$VIRTUAL_ENV"
uv pip install --quiet "maturin>=1.7,<2" numpy xarray netcdf4
(cd python && "$VIRTUAL_ENV/bin/maturin" develop --quiet --release)

echo "== Building the web page"
./web/build.sh

echo "== Running the small cases everywhere"
"$VIRTUAL_ENV/bin/python" compare_hosts.py

if [ "$1" != "check" ]; then
  echo "== Open http://localhost:8000 (Ctrl+C to stop)"
  "$VIRTUAL_ENV/bin/python" -m http.server --bind 127.0.0.1 --directory web/dist 8000
fi
