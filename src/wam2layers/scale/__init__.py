"""WAM2layers for decades, the whole globe and ensembles.

sources.py   raw data: "give me time i" for ERA5 files, ARCO-ERA5, CMIP, made-up data
layers.py    raw data -> two layers (numpy, one level at a time)
store.py     two-layer data and results on disk, with a receipt for every finished piece
kernel.py    one time step for one or many tracers (numba)
track.py     the time loop: read ahead, step, save, continue after a crash
periods.py   split a long run into periods that run at the same time, and add them up
"""
