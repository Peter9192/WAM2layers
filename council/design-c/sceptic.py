"""Where did the Rhine's rain come from, and why should anybody believe it?"""

import wam2layers as wam

DATA = "tests/test_data"

# 1. What we assume. A value without a range and a reason isn't accepted.
assumptions = wam.Assumptions(
    mixing=wam.Assume(3, between=(0, 10), because="no known reason"),
    layers=wam.Assume(2, between=(2, 8), because="habit; more is closer to ERA5"),
    unexplained=wam.Assume(
        "apart",
        between=("apart", "like its surroundings"),
        because="ERA5 doesn't close; we don't know what this water is",
    ),
)

# 2. The exam: cases with an exact answer. And does the exam notice mistakes?
exam = wam.exam(wam.Layers)
print(exam)  # per case: expected, found, allowed
assert exam.passed
for mistake in wam.mistakes(wam.Layers):  # e.g. "wind turned around", "rain ignored"
    broken = wam.exam(wam.Layers, mistake=mistake)
    assert not broken.passed, f"The exam doesn't notice: {mistake}"

# 3. Is the range honest? In this made-up storm the truth is known, without a grid. It was
# made with a mixing of 6, which the model isn't told. How much rain came from a box upwind?
storm = wam.storm(mixing=6)
answer = wam.ask(storm.question, storm.weather, assumptions)
from_box = answer.share(storm.box)
assert from_box.low <= storm.truth <= from_box.high
assert from_box.width < 0.5, "A range this wide says nothing"

# Pretending to be sure, and wrong, must miss the truth. Otherwise step 3 proves nothing.
too_sure = assumptions.without_ranges(mixing=0)
wrong = wam.ask(storm.question, storm.weather, too_sure).share(storm.box)
assert not wrong.low <= storm.truth <= wrong.high

# 4. The real question, from raw data, because the number of layers is an assumption too.
question = wam.rain(
    f"{DATA}/region_rhine.nc",
    slice("2022-08-31T12:00", "2022-08-31T23:00"),
    until="2022-08-31T00:00",
)
weather = wam.open_weather(f"{DATA}/era5/*.nc", wam.recipes.era5)
answer = wam.ask(question, weather, assumptions)
print(answer.budget)  # found, left the domain, still in the air, unexplained: ranges
print(answer.causes)  # which assumption moves how much of the map, largest first
assert all(abs(wam.budget(run).total - 1) < 1e-6 for run in answer.runs)
assert all(cause.moved > 0 for cause in answer.causes), "An assumption isn't connected"

# 5. A second opinion from a model that shares no code with the first.
parcels = wam.ask(question, weather, assumptions, method=wam.Parcels)
assert parcels.found.overlaps(answer.found)
print(f"The models disagree about {wam.misplaced(answer, parcels)} of the source.")

# 6. One figure: colour where the runs agree, hatching where they don't, the budget
# and the causes next to it, and below it what this can't show.
answer.figure(second_opinion=parcels).savefig("rhine_with_doubt.png")
