# Sceptic

## My ideal WAM2layers
A package that answers "where did this water come from, and how do you know?", and never gives the first half alone.

You state a question (region, period, direction) and your assumptions. Each has a value, a plausible range and a reason; "no known reason" is allowed, silence isn't. First the model takes an exam: moving blobs, mixing columns and storms with an exact answer. If it fails, there is no map.

Then it runs your question across all ranges, and again with a second model that shares no code: parcels instead of grid cells. You see:
- a map with colour only where the runs agree, hatching elsewhere;
- a range, split over its causes, largest first;
- a budget of all tagged water: found, left the domain, still in the air, unexplained.

I measured that budget for our own Rhine test (`council/base`): **6% of the rain gets a source, 8% leaves the domain, 86% is still in the air** at the end. `kvf` 0 or 10 instead of 3 moves 7 or 5% of the pattern.

## What I gladly sacrifice
- Single runs, and maps without a range.
- The config file and command line. A run is a script that others can check.
- The choice of schemes: only the best one that passes the exam.
- Silent repairs: capped fluxes, `gains`, moisture fitted into the column. Count them as unexplained, or stop.
- CMIP, UKESM, ARCO, restart, moving regions and animations, until each has a known answer.
- Reference files as proof.
- Speed.

## What must be true of the package
1. **No bare numbers.** Every result carries its range, causes and budget; `float(answer)` is an error. The budget adds up to 1 within 1e-6.
2. **One list of assumptions**, with everything that changes results. Test: changing any entry changes the answer; the physics has no defaults of its own.
3. **One door.** Made-up weather and ERA5 enter the model as the same object.
4. **Two models.** Grid and parcels don't import each other; they share only the weather and the question.
5. **The exam ships with the package, and is examined itself.** Each process has a deliberate mistake, which must fail the exam. No known answer, no feature.

## What my script must show
- The model passes the exam; each deliberate mistake fails it.
- In a made-up storm with a known truth, the range contains the truth and isn't uselessly wide.
- The real Rhine case gives a range, its causes, a closed budget and one figure.
- The parcels' range overlaps the grid's.

**What makes it fail:** pretend to be certain, and wrong (mixing 0, no range). The answer must then miss the truth of the storm. Otherwise the range is decoration.

**What even this can't show:** both models read the same ERA5 and share the same equations. Only a weather model with tagged water could test those. Print that under every figure.
