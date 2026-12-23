#!/bin/bash
# Run something small with a hard limit on memory: at most 3 GB per process, so that a mistake can't take the computer down.
# Usage: light.sh <command> [arguments]     (MAX_KB=... for another limit). No lock: at most three processes at once.
ulimit -v "${MAX_KB:-3000000}"; exec "$@"
