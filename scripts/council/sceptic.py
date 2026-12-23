"""Where did the Rhine's rain come from, and why should anybody believe it?"""
import wam2layers as wam
from wam2layers.wings import doubt

try:
    from wam2layers.wings import parcels  # a second model, built by the scientist
except ImportError:
    parcels = None

DATA = "tests/test_data"

# 1. What we assume. An entry without a range and a reason isn't accepted, and an argument of `to_layers` or `Flow`
#    that changes the answer and is missing here is an error.
assumptions = doubt.Assumptions(
    mixing=doubt.Assume(3, between=(0, 10), because="3: trial and error (van der Ent et al. 2014)"),
    layers=doubt.Assume(2, between=(2, 8), because="habit; more is closer to ERA5"),
    longest_step=doubt.Assume(600, between=(300, 900), because="numerics"),
    unexplained=doubt.Assume("net", between=("net", "spread"), because="an accounting rule, not physics"),
    cells=doubt.Assume(1, between=(1, 2), because="the grid smears; 2 divides each cell in 2 x 2"),
)

# 2. The exam: known answers. And does it notice mistakes?
checks = wam.exam(mistakes=True)
assert all(check.passes for check in checks)
unnoticed = {m.name for m in wam.MISTAKES} - {name for check in checks for name in check.notices}
assert not unnoticed, f"The exam doesn't notice: {unnoticed}"

# 3. Is the range honest? In this made-up storm the truth is known, without a grid. It has a mixing of 6, which the
#    model isn't told. How much of the rain came from a box upwind?
storm = doubt.storm(mixing=6)
answer = doubt.ask(storm.forcing, rain=storm.rain, assume=assumptions).share(storm.box)
assert answer.low <= storm.truth <= answer.high
assert answer.high - answer.low < 0.5, "A range this wide says nothing"
# Pretending to be sure, and wrong, must miss the truth. Otherwise step 3 proves nothing.
wrong = doubt.ask(storm.forcing, rain=storm.rain, assume=assumptions.without_ranges(mixing=0)).share(storm.box)
assert not wrong.low <= storm.truth <= wrong.high

# 4. The real question, from raw data, because the number of layers is an assumption too.
air = wam.open_atmosphere(f"{DATA}/era5/*.nc", wam.recipes.era5)
rain = wam.region(f"{DATA}/region_rhine.nc", air) * wam.during(air, "2022-08-31T12")
answer = doubt.ask(air, rain=rain, assume=assumptions)
print(answer.budget)  # found, edge, in the air, unexplained (net; appeared and vanished next to it): ranges
print(answer.causes)  # which assumption moves how much of the map, largest first
for run in answer.runs:
    kg = wam.budget(run)
    assert abs((kg.found + kg.edge + kg.in_air + kg.unexplained) / kg.tagged - 1) < 1e-9
assert all(cause.moved > 0 for cause in answer.causes), "An assumption isn't connected"
try:
    float(answer)
except TypeError:
    pass
else:
    raise AssertionError("a number without its range")

# 5. A second opinion from a model that shares no code with the first.
second = None
if parcels is None:
    print("\nNOT CHECKED: a second opinion. The wing `parcels` isn't there yet.")
else:
    second = parcels.track(air, rain=rain, number=200_000, seed=1)
    kg = wam.budget(second)
    assert answer.found.low <= float(kg.found / kg.tagged) <= answer.found.high
    print(f"The models disagree about {wam.misplaced(answer.central, second):.0%} of the source.")

# 6. Colour where the runs agree, hatching where they don't, the budget and the causes, and what this can't show.
answer.figure(second_opinion=second).savefig("rhine_with_doubt.png")
