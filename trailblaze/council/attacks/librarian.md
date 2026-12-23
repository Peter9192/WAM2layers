# Librarian attacks B and C

## Design B: its guard doesn't see that results changed

`RESULTS`, "a counter that is written in every result", is what tells an old number from a new one. It only has to be raised when the
stored Rhine case changes. That case is blind. I replaced "split the step" in B's prototype by "never split":

| | largest change in a cell | misplaced |
|---|---|---|
| Rhine, B's guard | **0.0** | 0.0 |
| the same day, wind three times as strong | 15% | 1.2% |

So a pull request can change results elsewhere under the same `RESULTS`. B's known answers do see it (B's
measurement), but `RESULTS` isn't tied to them. Stored layers also skip `to_layers`
and the ERA5 recipe: a change there raises nothing.

Second: `unexplained` isn't a place where water came from. In the Rhine case the 7.3% is +10.3% and -3.0%, and **799 of 1681 cells are negative**.
A map of origins with negative kg needs a warning.

## Design C: two different runs can look the same

`mixing=kvf(3)` is a function made by a function. I compared `kvf(3)` and `kvf(0)` as C's prototype writes them: same name, same source text.
"All settings are in its attributes" therefore isn't true for the setting that matters most, unless `Layers` treats it specially.
C also promises my wing "versions of methods", but no file or function in the design provides them. `method=None` takes its values from
`assumptions.py`: change a default there, and the same script gives another answer.
Repair: `mixing` is a number, or a named function without hidden values; write out every default.

Second: C's default, `"apart"`, lets water that vanishes take its tag along. C shows 19% unexplained for one day and never ran Eiffel. I ran its
prototype on it (336 hours, steps of 240 s): **72.5% unexplained, 17.2% found**. With "like its surroundings" 42.5% is found, as in `main`.

*What held:* the budget closes on Eiffel, nothing was held back, and it took 41 s.

## Better there than in A

1. **B's list of broken lines**, 17 instead of A's 5 mistakes. Tie it to my identifiers: known answers that change must be announced.
2. **C's weather contract**: units read from the file, errors that name the user's variable, `trust=[...]` written down, rain with its interval.
3. **C's assumptions with value, range and reason.** `cite` should print them. A's `reach` needs that most.

## Veto

**None.** Both make my script possible with a wing. For C on one condition: `lib.follow(rain, era5, layers(0)).id != result.id` needs the repair
above. With B, the `id` must include the code.

## One thing

- **Must have:** every result carries its complete recipe: all settings with defaults, checksums of the inputs, and a checksum of the code that made it.
- **Must not have:** a version that a person has to remember to raise.
