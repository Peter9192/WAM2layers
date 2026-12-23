#!/bin/bash
# All tables at 0.25 degrees, in pieces of about two minutes. Starting it again continues where it stopped.
cd "$(dirname "$0")"; export NUMBA_NUM_THREADS=10
for limit in 0.5 0.8; do for direction in forward backward; do
  f=out/${direction}_c1_l${limit}_dt480.f4
  until [ "$(stat -c %s $f 2>/dev/null || echo 0)" -ge $((38841*38841*4)) ]; do
    ../_shared/heavy.sh nice .venv/bin/python pairs.py ../_shared/reference-eiffel/preprocessed_data out \
      --limit $limit --direction $direction --most 1 || { echo "stopped: exit $?"; fails=$((fails+1)); [ "${fails}" -gt 5 ] && exit 1; }
    sleep 5
  done
done; done
echo ALL DONE
