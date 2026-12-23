# Discussion: control-room

New experiments (`discussion/`): Eiffel with other time steps in my shader, and my step in plain
JavaScript on one processor thread.

## What I'd steal

1. **`best_timestep` from researcher** (`track.py`, line 402): it samples 12 moments and picks the
   longest safe step. For Eiffel that is 240 s; my page follows the config and uses 480 s.
   Cost: hours.
2. **The unexplained water from linear-jax**, next to my percentages. Cost: days, because the
   definition must be settled first (see below).
3. **A range instead of one number, from right-answer.** A run takes a second on a good
   card, so the page could show several `kvf`. Cost: a day.
4. **Several regions per run, from scale.** To compare two regions live. Cost: days, and memory
   on the card.
5. **A web page without a server, from rust.** Mine needs Python to read the files. Cost: another
   file format, or rust's engine of 0.6 MB.

## Where I disagree

1. **rust: a model in a web page is "what Python can't give", and "then Rust is a good choice".**
   A web page needs neither Rust nor my shader. The step in plain JavaScript is 80 lines (backward,
   no periodic edge) and takes **7.0 s** for Eiffel. Rust needs 4.6 to 6.7 s in the browser,
   including files, which my number leaves out. The result agrees with `main` within 6e-6.
   What remains for Rust: reading netCDF, preprocessing, and one engine for every host.
   *I'd change my mind* if somebody needs those in the browser, or global grids there.

2. **right-answer: correct E and P and advise 240 s "together", because the errors compensate.**
   My shader confirms the numbers (% of the rain):

   | | found, `main` | found, corrected | from land, `main` | from land, corrected |
   |---|---|---|---|---|
   | 1200 s | 56.1 | 57.0 | 38.3 | 39.0 |
   | 480 s | 42.3 | 43.1 | 30.1 | 30.7 |
   | 240 s | 41.6 | 42.4 | 29.3 | 29.9 |

   60 s equals 240 s within 0.1. But I conclude the opposite: two PRs. Together, "found" goes from
   42.3 to 42.4, as if nothing happened. One is a bug, the other is advice that changes no code.
   *I'd change my mind* if a release came out between the two and users compared totals.

3. **linear-jax: "Report the unexplained water, per run. A few lines in numpy".** But the
   number isn't defined yet. For the same rain, linear-jax finds 20.5%, right-answer 16.5%,
   or 72% if noise that cancels later counts too.
   *I'd change my mind* if one definition gives about the same number for hourly and three-hourly
   input.

4. **simplify: "The record of an experiment is now the script".** Its output
   doesn't mention the time step or region (`wam2layers.py`, line 348). My page can open any case
   because the settings are data. researcher dropped YAML too, but stores the settings in the
   result; that is enough.
   *I'd change my mind* if simplify's output did the same.

## What I give up

- **The shader as the only way to be live.** It is 28 times faster than plain JavaScript on this
  card (0.25 s), but in software it takes 4.8 s, hardly better than 7.0 s. Without a
  good card it buys little, and it is the hardest part to maintain.
- **"200 times faster" was misleading.** That compares with xarray; corrected in my report.
- **"The water balance closes" on the page.** True for the tagged water, but it suggests that
  the data explain everything.
- **I missed the time step.** My report doesn't mention it, though it matters as much as
  the bug that I did report.
- **The light Eiffel case as an answer.** It finds 37% instead of 42%: only good for a demo.

## What we found independently

- `calculate_fz` divides precipitation and evaporation by the cell area (nearly everybody).
- One step on plain arrays for both directions, without side effects (nearly everybody). This
  gives most of the speed.
- The existing tests don't reach the limits on the fluxes. Made-up extreme weather does
  (bmi, five-packages, linear-jax, rust, me).
- 480 s is too long at 0.25°; 240 s is enough (researcher, right-answer, scale). My table agrees.
- The fast or attractive version should stay outside the core (bmi, rust, me).

## If only three small PRs came out of all nine

1. **A test with extreme weather**, after five-packages' storm. No results change. Check properties
   (water balance, no negative water), not stored output, so that PR 2 doesn't touch it.
2. **Correct E and P in the vertical flux.** One line plus reference data. "Found" rises by 0.8
   points for Eiffel.
3. **A useful warning about the time step**: in how many cells the limit acts, and which step avoids
   it. Advise 240 s for 0.25° in the documentation. No results change.

The single step for both directions is worth more, but isn't quick to review.

## Open choices for Peter

- Should a time step that is far too long stop the model, or only warn?
- Which `kvf` range is defensible? It matters more than all numerics together.
- What counts as unexplained water, and should users see it by default?
- Is a live page for teaching, for research, or for neither? Teaching needs no
  GPU. Research needs users' own data, and an owner.
