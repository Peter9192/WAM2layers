# Step 5: the skeleton

Build `council/designs/LAYOUT.md` in one go, as a working package, in `~/wam2layers/council/skeleton`, branch `council/skeleton` (from
`council/base`). You are the builder: neutral, precise. Old names, configs and tests may break; delete what the layout deletes.
- Take code from the prototypes and `base` where it's good. Move the *reasons* for numerical choices (docstrings) along with it.
- Get the small Rhine case running first, then Eiffel, then raw data, then the rest. Commit and push at each step.
- `scripts/council/<name>.py`: the nine scripts from `designs/final/`. The ones that should work in the skeleton must run.
- Tests: known answers, balances, both directions, storms, the raw data of `tests/test_data`, and one regression test. The whole suite at most a minute with
  `-n 4`. Break the physics in at least ten ways and check that tests notice; list them in the report.
- Eiffel through heavy.sh. Compare with `base` on the same input, and with `_shared/reference-eiffel/output`. **Explain every difference** by switching
  causes on one at a time; not by assuming.
- Keep within the ceilings of the layout. If the layout is wrong somewhere, choose the smallest repair, and write it in
  `COUNCIL_NOTES.md` under "Where the layout was wrong".
- Write `COUNCIL_NOTES.md` (one to two pages): what works, one command to try it, results with numbers, speed and size next to
  `base`, what's missing, notes for wing builders (hooks, with a five-line example each).
Pre-commit must pass (`uvx pre-commit run --all-files`). Update the docs only where the index would otherwise be wrong; the explainer's wing does the docs.
Your last message: at most 250 words, with weak spots that a sceptical reviewer would find.
