#!/bin/bash
# Run a heavy command: one at a time, and stop it when its processes together use more than
# 9 GB, or when the computer has less than 1.5 GB left, instead of freezing the computer.
# Usage: heavy.sh <command> [arguments]     (MAX_MB=... for another limit)
exec 9>>"$(dirname "$0")/heavy.lock"
flock 9
setsid "$@" 9>&- &
pid=$!
trap 'kill -KILL -- -$pid 2>/dev/null; exit 130' INT TERM HUP
while kill -0 $pid 2>/dev/null; do
  used=$(ps -o rss= -g $pid | awk '{s+=$1} END {print int(s/1024)}')
  free=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
  if [ "$used" -gt "${MAX_MB:-9000}" ] || [ "$free" -lt 1500 ]; then
    echo "heavy.sh: stopped, $used MB used and $free MB free on the computer" >&2
    kill -KILL -- -$pid; wait $pid 2>/dev/null; exit 137
  fi
  sleep 0.2
done
wait $pid
