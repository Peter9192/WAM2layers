"""Where did the Rhine's rain come from, and why should anybody believe it? (Needs the wing `doubt`.)"""
import wam2layers as wam
from wam2layers import doubt  # assumptions, ranges and a second model

DATA = "tests/test_data"

# 1. What we assume: every argument of `Flow` and `fewer_layers` that changes the answer.
# An argument that is missing here is an error; so is one without a range or a reason.
assumptions = doubt.Assumptions(
    mixing=doubt.Assume(3, between=(0, 10), because="no known reason"),
    layers=doubt.Assume(2, between=(2, 8), because="habit; more is closer to ERA5"),
    reach=doubt.Assume(300e3, between=(50e3, 1000e3), because="ERA5 doesn't close; how far is that water?"),
    longest_step=doubt.Assume(600, between=(300, 900), because="numerics"),
)

# 2. The exam: cases with an exact answer. And does the exam notice mistakes?
for check in wam.exam():
    print(check.name, check.expected, check.found, check.allowed)
    assert check.passes and check.notices, f"The exam doesn't notice: {check.broken_part}"

# 3. Is the range honest? This made-up storm has a mixing of 6, which the model isn't told.
storm = doubt.storm(mixing=6)
answer = doubt.ask(storm.weather, rain=storm.region, assume=assumptions)
assert answer.found.low <= storm.truth <= answer.found.high
assert answer.found.width < 0.5, "A range this wide says nothing"
wrong = doubt.ask(storm.weather, rain=storm.region, assume=assumptions.without_ranges(mixing=0))
assert not wrong.found.low <= storm.truth <= wrong.found.high

# 4. The real question, from all levels, because the number of layers is an assumption too.
weather = wam.era5(f"{DATA}/era5")
rain = wam.region(f"{DATA}/region_rhine.nc", weather) * (weather.time.dt.hour >= 12)
answer = doubt.ask(weather, rain=rain, assume=assumptions)
print(answer.budget, answer.causes, sep="\n")  # ranges; and which assumption moves how much
assert all(abs(run.total - 1) < 1e-6 for run in answer.runs)
assert all(cause.moved > 0 for cause in answer.causes), "An assumption isn't connected"
try:
    float(answer)
except TypeError:
    pass
else:
    raise AssertionError("a number without its range")

# 5. A second opinion from a model that shares no code with the first.
parcels = doubt.ask(weather, rain=rain, assume=assumptions, track=doubt.parcels)
assert parcels.found.overlaps(answer.found)
print(f"The models disagree about {doubt.misplaced(answer, parcels):.0%} of the source.")

# 6. Colour where the runs agree, hatching where they don't, and what this can't show.
answer.figure(second_opinion=parcels).savefig("rhine_with_doubt.png")
