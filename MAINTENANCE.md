# The maintainer's hour

Everything here waits until you look. Nothing asks for attention every week, and it is no disaster to skip a month.

**Each month, at most an hour**

1. Is there an issue "Monthly checks failed"? Then users with new packages have a problem. Follow its link, or run
   `uv sync --upgrade --extra dev && uv run pytest -n 4`.
2. New pull requests: open the check **Review card**, and choose its summary. It has one of these verdicts:
   - *Not ready*: do nothing. The contributor sees the same card.
   - *Needs a decision*: the card says which. If results change, ask a scientist, not yourself.
   - *No result and no test notices a difference*: fine if it is only tidier code. Does the title promise more? Ask for a test.
   - *Read it*, and merge if the tests pass.
3. An issue "The wing ... fails" is for the owner in `wings.toml`. If nobody repairs it in three months, delete the wing.

**Each quarter:** merge the one pull request of Dependabot. Then look at
[the monthly checks](https://github.com/WAM2layers/WAM2layers/actions/workflows/monthly-checks.yaml): GitHub switches them off
after 60 days without activity in the repository, and one click switches them on again.

**A release:** [Release](https://github.com/WAM2layers/WAM2layers/actions/workflows/publish.yaml), "Run workflow", and choose

| | |
|---|---|
| fix | it did something wrong, and the results of the test cases stay the same |
| feature | something new, and the results stay the same |
| results | the same question gets another answer. It becomes a new major version |

It compares the results with those of the last release, and refuses a wrong choice. It then tests, publishes on PyPI, tags, writes the
notes from the titles of the pull requests, and looks whether PyPI and Zenodo have it. `main` keeps its version number.

**The rules**

- *No owner, no merge*: every wing has one person in `wings.toml` who repairs it.
- The core has a ceiling, in `tests/test_ceilings.py`. Raising it is a choice in a pull request, not an accident.
- A new line in the physics or the reader brings a known answer that notices when it is wrong.

To see the card of your own work before anybody else: `python .github/review.py origin/main`, after a commit.
