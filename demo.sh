#!/bin/bash
# Build the five packages and WAM2layers, install them in clean environments, and test them there.
#
#   ./demo.sh          about a minute
#   ./demo.sh eiffel   also run the Eiffel case, and compare with the reference
#
# Everything is written to the folder runs/, which git ignores.
set -euo pipefail
cd "$(dirname "$0")"
repo=$PWD
work=$repo/runs/demo
shared=$repo/../_shared
rm -rf "$work"
mkdir -p "$work"

say() { printf '\n\033[1m%s\033[0m\n' "$*"; }

say "Build six wheels"
uv build --quiet --all-packages --wheel --out-dir "$work/wheels"
(cd "$work/wheels" && ls -s --block-size=K --color=never ./*.whl)

# Outside the repository, so that only what is installed can be found
for name in betweentimes growcdf lonbox partialcolumn wherefrom; do
  say "$name, in an environment of its own"
  env=$work/$name
  uv venv --quiet --python 3.12 "$env"
  export VIRTUAL_ENV=$env
  uv pip install --quiet "$work"/wheels/"$name"-*.whl
  cp -r "packages/$name/tests" "packages/$name/examples" "packages/$name/README.md" "$env"
  cd "$env"
  echo "installed: $(uv pip list --quiet --format freeze | tr '\n' ' ')"
  bin/python - <<'EOF'
import importlib.util
assert not importlib.util.find_spec("wam2layers")
EOF
  # The code in the README must work with only this installed
  bin/python - <<'EOF'
import re
for block in re.findall(r"```python\n(.*?)```", open("README.md").read(), re.S):
    exec(block, {})
EOF
  # The examples and tests also use optional features
  uv pip install --quiet pytest xarray netcdf4 scipy
  bin/python examples/*.py
  bin/python -m pytest -q tests | tail -n 1
  cd "$repo"
done

say "WAM2layers, with the six wheels in one environment"
env=$work/wam2layers
uv venv --quiet --python 3.12 "$env"
export VIRTUAL_ENV=$env
uv pip install --quiet "$work"/wheels/*.whl cartopy pytest
cp -r tests packages example_config.yaml "$env"
cd "$env"
bin/python -m pytest -q --disable-warnings --basetemp="$work/tests" tests | tail -n 1

compare() { bin/python "$shared/compare.py" "$1" "$2" | grep -v "bnds\|^Sums"; }
say "Backward tracking for the Rhine, compared with WAM2layers 3.3.1"
file=backtrack_2022-08-31T18-00.nc
compare "tests/test_data/verify_output/$file" "$work/tests/data0/output_backtrack/$file"
say "Forward tracking for West Africa"
file=forwardtrack_1979-07-01T23-00.nc
compare "tests/test_data/verify_output/$file" "$work/tests/data0/output_forwardtrack/$file"

if [ "${1:-}" = eiffel ]; then
  say "Eiffel: two weeks backward"
  mkdir "$work/eiffel"
  sed -e "s#filename_template: #&$shared/reference-eiffel/#" \
      -e "s#region-eiffel.nc#$shared/reference-eiffel/&#" \
      -e "s#folder: #&$work/eiffel/#" \
      "$shared/reference-eiffel/config-eiffel.yaml" > "$work/eiffel/config.yaml"
  for stage in "preprocess era5" track; do
    log="$work/eiffel/${stage%% *}.log"
    # shellcheck disable=SC2086
    "$shared/heavy.sh" /usr/bin/time -v bin/wam2layers $stage "$work/eiffel/config.yaml" > "$log" 2>&1
    echo "$stage: $(grep -o 'Elapsed.*\|Maximum.*' "$log" | tr '\n' ' ')"
  done
  file=backtrack_2021-07-08T00-00.nc
  compare "$shared/reference-eiffel/output/$file" "$work/eiffel/output/$file"
fi
say "Done"
