#!/bin/bash
# Preprocess and track one layer setup: run.sh <folder>
cd "$1" || exit 1
P=/home/peter/wam2layers/claude_fork/WAM2layers
{ /usr/bin/time -f "preprocess %e s" uv run --project $P wam2layers preprocess era5 config.yaml > prep.log 2>&1
  /usr/bin/time -f "track %e s" uv run --project $P wam2layers track config.yaml > track.log 2>&1; } 2> times.txt
