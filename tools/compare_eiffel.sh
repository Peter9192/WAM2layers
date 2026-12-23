#!/bin/bash
# Optional: Eiffel from the raw files, compared with the output of main, output by output.
# Usage: tools/compare_eiffel.sh <folder with ERA5 files, config-eiffel.yaml and output/>
set -e
E=$(realpath "$1"); OUT=$PWD/runs/cli/eiffel; PY="python -W ignore"
rm -rf "$OUT"; mkdir -p "$OUT"
sed -E "s#^output_folder:.*#output_folder: $OUT/out#; s#^preprocessed_data_folder:.*#preprocessed_data_folder: $OUT/pre#; s#region-eiffel.nc#$E/region-eiffel.nc#; s#^filename_template: ERA5#filename_template: $E/ERA5#" "$E/config-eiffel.yaml" > "$OUT.yaml"
/usr/bin/time -f "prepare: %e s, %M kB" $PY -m wam2layers.scale prepare "$OUT.yaml" --workers "${WORKERS:-1}" | tail -1
/usr/bin/time -f "track: %e s, %M kB" $PY -m wam2layers.scale track "$OUT.yaml" --like-main --netcdf | tail -1
$PY tools/compare_outputs.py "$E/output" "$OUT/out/netcdf/tracer"
