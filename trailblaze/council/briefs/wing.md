# Step 6: your wing

The skeleton stands: branch `council/skeleton`, with `COUNCIL_NOTES.md` and `council/designs/LAYOUT.md`. Build **your own dream** on it, as far as it goes, in your own
clone `~/wam2layers/council/wing-<name>` (`git clone git@github.com:Peter9192/WAM2layers.git`), branch `council/wing-<name>` from `council/skeleton`.
- **Don't change the core.** The layout says which files are yours. If you need a change in the core, first try without. If you still need it: describe it in
  `~/wam2layers/council/petitions/<name>.md` (the exact diff, why, what you can't do without it, what it costs others), work around it for now, and go on.
  Two other members must agree before it goes in.
- Your script `scripts/council/<name>.py` must run in the end, unchanged in what it checks.
- Go for the dream, not for a tidy small feature. Something that Peter wants to open tomorrow.
- Tests for your part, and check that they can fail.
- `WING.md` in the root, at most one page: **Try it** (one command; say how long it takes), **What it shows** (with numbers), **Where the layout helped or hurt**, **What doesn't work**, **What I'd
  keep if only a third could stay**.
- Commit small, push as you go. Merge `origin/council/skeleton` if it moved. Pre-commit must pass.
Take 1 to 1.5 hours at most. Your last message: at most 200 words, with the command to try and the weak spots.
