import os

# Before numba is imported: with many threads it is slower on grids of this size
os.environ.setdefault("NUMBA_NUM_THREADS", "2")
