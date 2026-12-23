"""What changes the answer of a small Eiffel case: a coarser grid, or a shorter period?

uv run python discussion/small_example.py
"""

import wam2layers as wam

BOX = [4, 49, 9, 52]
data = wam.example()
for start in ("2021-07-01", "2021-07-04", "2021-07-08", "2021-07-10"):
    part = data.sel(time=slice(start, None))
    for kvf in (0, 3, 9):
        result = wam.track(part, BOX, ("2021-07-13", "2021-07-14"), kvf=kvf)
        print(start, "kvf", kvf, wam.budget(result)["%"].round(1).to_dict())
