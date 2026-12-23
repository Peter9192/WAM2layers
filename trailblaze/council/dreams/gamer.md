# Gamer: rain is a thing you play with

## My ideal WAM2layers
You type `wam2layers play`, or open a link. Within three seconds the wind blows over Europe. No config, no
manual. You click, coloured water pours into the air and drifts until it rains.

It's a **world**, not a run. Pause, rewind, and take another future from the same moment.
Turn off the rain, double the wind, dry out a forest. Eight colours at once.

Games on that world:
- **Rain golf.** Pour your water where it will rain into the hole. Backward
  tracking is the caddy: it knows the chance for every spot, so it sets par.
- **Rain detective.** Rain falls on Pakistan. Draw where it evaporated. Then the film runs
  backward; your score is the overlap.

I tried golf with the present step on the small test day (hole:
49-51°N, 6-8°E). The caddy says 7.2%, the shot scores 6.5%. The wind came from the *east*: from the west, the
shot scores 0.1% (low) or 0.9% (high).

A step took 0.4 ms there (41 x 41 cells, numpy, one colour, weather in memory). Drawing isn't measured.

## What I gladly sacrifice
- The YAML config, `config/upgrade.py`, and the separate stages.
- Daily output, restart files, the settings check of stores. A save is an object in memory.
- Preprocessing by users: games come with weather.
- Matplotlib figures, CMIP6, UKESM, OPeNDAP, and calendars of 360 days.
- Accuracy: 0.5°, two layers, upwind. Off by 10% is fine, if the page says so. Leaking water isn't: that's cheating.

## What must be true of the package
1. **Interruptible.** Between steps you can look, pour, or change the weather. No step touches a file. *Test: delete the input after loading.*
2. **Rewindable.** A state is a value: save, fork, and play on gives the same bits.
3. **Many colours.** Tracers are a dimension of the state. *Test: eight together equal eight apart.*
4. **One physics, two directions, on small plain arrays.** At least 300 steps per second on 41 x 41 cells, with
   three colours. *Test: time it.*
5. **Drawing is outside.** The core imports no plotting, web or config code, and a finished round fits in one
   page without a server. *Test: imports; open it offline.*

## What my script must show
Golf on the small Rhine day, in 10 seconds:

- The best shot by backward tracking, from outside the hole, scores within 25% of par when played forward.
- A shot from the west scores less than half of that.
- Every colour keeps its water: rained + in the air + blown out = poured, within 0.1%.
- Turning off the rain after 3 hours costs at least 90% of the score. An untouched rewind gives the same bits.
- The result is one page under 5 MB that plays without internet.

**What makes it fail:** the wrong wind sign in backward. I tried it: the caddy promises 8.0%, the shot scores 0.1%.
