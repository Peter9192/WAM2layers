#!/bin/bash
# Build the web page into web/dist: a folder with files that any web server can show.
set -e
cd "$(dirname "$0")"
# Tools that wasm-pack downloads stay in this repository
export WASM_PACK_CACHE="$PWD/../target/wasm-pack-cache"
mkdir -p "$WASM_PACK_CACHE" # without this, the first download fails
export RUSTFLAGS="-C target-feature=+simd128" # calculate 4 cells at the same time
wasm-pack --quiet build --release --no-typescript --no-pack --target web --out-dir dist/engine --out-name wam2layers
cp page/* dist/
mkdir -p dist/examples
data=../../tests/test_data
cp $data/config_rhine.yaml $data/config_west_africa.yaml $data/region_*.nc $data/era5/*.nc dist/examples/
cp $data/verify_output/preprocessed_data/1979-07-01_fluxes_storages.nc dist/examples/
rm -f dist/engine/.gitignore
echo "Built web/dist: $(du -sh dist | cut -f1), engine $(du -h dist/engine/*.wasm | cut -f1)"
