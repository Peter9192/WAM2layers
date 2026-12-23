"""Where did the Rhine's rain come from, and why should anybody believe it?"""

from wam_wings import doubt as wam  # questions with ranges, on top of the core
from wam_wings import parcels
from wam_wings.recipes import era5

DATA = "tests/test_data"

# 1. What we assume. A value without a range and a reason isn't accepted.
assumptions = wam.Assumptions(
    mixing=wam.Assume(3, between=(0, 10), because="no known reason"),
    layers=wam.Assume(2, between=(2, 8), because="habit; more is closer to ERA5"),
    unexplained_water=wam.Assume(
        "own place",
        between=("own place", "shared out"),  # done after the run: the core has no such choice
        because="ERA5 doesn't close; sharing it out over the known origins is the other extreme",
    ),
)

# 2. The exam: cases with an exact answer. And does the exam notice mistakes?
exam = wam.exam(wam.grid)
print(exam)  # per case: expected, found, allowed
assert exam.passed
for mistake in wam.exam.mistakes:  # e.g. "wind turned around", "rain ignored"
    broken = wam.exam(wam.grid.with_mistake(mistake))
    assert not broken.passed, f"The exam doesn't notice: {mistake}"

# 3. Is the range honest? In this made-up storm the truth is known, and it was
# made with a mixing of 6, which the model isn't told.
storm = wam.known.storm(mixing=6)
answer = wam.ask(storm.question, storm.weather, assumptions)
assert answer.found.low <= storm.truth.found <= answer.found.high
assert answer.found.width < 0.5, "A range this wide says nothing"

# Pretending to be sure, and wrong, must miss the truth. Otherwise step 3 proves nothing.
too_sure = assumptions.without_ranges(mixing=0)
wrong = wam.ask(storm.question, storm.weather, too_sure)
assert not wrong.found.low <= storm.truth.found <= wrong.found.high

# 4. The real question, from raw data, because the number of layers is an assumption too.
question = wam.Question(
    where_from="rain",
    region=f"{DATA}/region_rhine.nc",
    during=("2022-08-31T12:00", "2022-08-31T23:00"),
    look_back_to="2022-08-31T00:00",
)
weather = era5.read(f"{DATA}/era5/*.nc")
answer = wam.ask(question, weather, assumptions)
print(answer.budget)  # found, left the domain, still in the air, unexplained: ranges
print(answer.causes)  # which assumption moves how much of the map, largest first
assert all(abs(run.budget.total - 1) < 1e-6 for run in answer.runs)
assert all(cause.moved > 0 for cause in answer.causes), "An assumption isn't connected"

# 5. A second opinion from a model that shares no code with the first.
parcels = wam.ask(question, weather, assumptions, model=parcels)
assert parcels.found.overlaps(answer.found)
print(f"The models disagree about {wam.misplaced(answer, parcels)} of the source.")

# 6. One figure: colour where the runs agree, hatching where they don't, the budget
# and the causes next to it, and below it what this can't show.
answer.figure(second_opinion=parcels).savefig("rhine_with_doubt.png")
