"""Make the two-layer data: many workers, each piece is made on its own.

Run it again after a crash: only the pieces that are not there are made.
"""

import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from wam2layers.scale.layers import two_layers
from wam2layers.scale.store import Store

BOUNDARY = 0.72878581, 7438.803223  # near level 111 of ERA5, as in main


def prepare(
    path, source, source_args, first=None, last=None, workers=1, boundary=BOUNDARY,
    keepbits=None, per_piece=None, log=print,
):  # fmt: skip
    """Make two-layer data in the folder `path`, for times first..last (seconds)."""
    src = source(*source_args)
    boundary = getattr(src, "boundary", boundary)
    times = np.asarray(src.times)
    first = times[0] if first is None else first
    last = times[-1] if last is None else last
    offset = int(np.searchsorted(times, first))
    times = times[(times >= first) & (times <= last)]
    settings = {
        "source": source.__name__,
        "arguments": source_args,
        "boundary": boundary,
    }
    store = Store.create(
        path, src.lat, src.lon, times, src.calendar, settings, keepbits, per_piece
    )
    todo = store.missing()
    log(
        f"{store.n} times of {store.ny} x {store.nx} cells, in {store.n_pieces} files; "
        f"{len(todo)} to do, with {workers} worker(s)"
    )
    if not todo:
        return store

    start = time.time()
    if workers == 1:
        for number in todo:
            make_piece(store, src, offset, number, boundary)
        log(f"done in {time.time() - start:.1f} s")
        return store

    # Give each worker neighbouring pieces, because they often share chunks of raw data
    size = max(1, min(8, -(-len(todo) // (4 * workers))))
    batches = [todo[i : i + size] for i in range(0, len(todo), size)]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        workers, context, _start_worker, (path, source, source_args, offset, boundary)
    ) as pool:
        jobs = [pool.submit(_make_pieces, batch) for batch in batches]
        done = 0
        for job in as_completed(jobs):
            done += len(job.result())
            if done == len(todo) or done % (10 * size) == 0:
                log(f"{done}/{len(todo)} files, {time.time() - start:.0f} s")
    return store


def make_piece(store, source, offset, number, boundary):
    fields = [
        two_layers(source.read(offset + step), boundary) for step in store.piece(number)
    ]
    store.write(number, np.stack(fields))


def _start_worker(path, source, source_args, offset, boundary):
    import numba

    numba.set_num_threads(1)
    global _worker
    _worker = Store(path), source(*source_args), offset, boundary


def _make_pieces(numbers):
    store, source, offset, boundary = _worker
    for number in numbers:
        make_piece(store, source, offset, number, boundary)
    return numbers
