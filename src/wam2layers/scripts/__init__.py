"""A complete script for each dataset, that prepares it for WAM2layers.

Each script has a function `prepare(time)` that returns everything the tracking needs for one
interval of the input. The script calls it for each time and writes the result to files. The
tracking can also call it directly, without files in between.
"""
