# Exercise: tracking without a config

Not part of the model. It shows what the tracking does, and which functions make sense.

- `flat.py`: all steps in one script, for backward tracking
- `functions.py`: the same as functions, for both directions
- `plot.py`: the figures, from the output files alone

The results equal those of `wam2layers track`: at most 0.0001% of the largest value different for
`functions.py`, 0.003% for `flat.py`. Checked for three days of the Eiffel example in both
directions, and for single timesteps on random data, also around the world.

What is still missing: restart, regions that move, regions as a shapefile or bounding box, a
smaller domain, regions that cross the antimeridian, other calendars, files of older versions,
data from a URL, times in between those of the input, progress and stability messages, and
descriptions in the output files.
