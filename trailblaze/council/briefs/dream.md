# Step 2: your dream, written alone

Don't read `council/dreams` or `council/designs`: independence is the point. Don't change any code.

Write two files in `~/wam2layers/council/dreams/`:
1. `<name>.md`, at most one page (500 words): **My ideal WAM2layers** (concrete: what does somebody do and see?),
   **What I gladly sacrifice** (existing features by name, not "some complexity"), **What must be true of the package**
   (at most five hard demands on the structure, each testable), and **What my script must show** (the acceptance
   criteria, independent of names of functions; include one thing that makes it fail).
2. `<name>.py`, at most 60 lines: a short script that would work in the ideal package. Invent the
   functions and objects. It must do something real, on the small data in `tests/test_data` of `base` (look
   what is there), run in about a minute on a laptop, and end with a visible result and at least one check that can fail.
   It's the test for every later design, so ask for what you really want, not for what exists already.

A timid dream ("the present package, plus my feature") is a failure. Dream about the whole package.
Your last message: at most 100 words.
