# Step 3: a complete design by a team of three

Read all nine dreams (`council/dreams`, both files each), `trailblaze/COMPARISON.md`, and the code you replace in `base`.
Your team of three doesn't naturally agree. Bargaining over small things favours what nobody minds, so agree on
the **whole**: one idea that carries the package, and then see that all three of you can live in it.

Write `council/designs/<letter>.md` (about 3 to 5 pages) and `council/designs/<letter>/` with all nine scripts:
1. **The idea** in five sentences, and one mermaid diagram.
2. **Package layout**: every file, what's in it, estimated lines, dependencies. Total next to `base` (5132 lines).
3. **The main objects and functions**, with signatures, and arrays with their dimensions and units. Write the central
   step out as real, runnable numpy code; that's where designs fail. Say how time steps are limited, how unexplained water is
   booked, what happens at edges, and whether backward is the transpose of forward.
4. **What is deleted or replaced.** At least one large thing from `base`. A timid design goes back.
5. **The nine scripts**, rewritten against your design: `<letter>/<name>.py`. You may change names and shapes
   of calls, not what is checked. Where a script asks for something you refuse, say so in a table: script, works / works after a wing
   / refused, why. A demand may go in a wing (extra module on top of the core) if you name what the core must offer for it.
6. **Cost to keep alive** per year, in the maintainer's hours, and what will break first.
7. **Who won and who lost** in the team, per conflict, and what evidence decided it.
8. **Weakest point** of this design, honestly.

Prove the core: a prototype of the step (throwaway, in `designs/<letter>/prototype/`) that runs the small Rhine case on
the stored forcing (`tests/test_data/verify_output/preprocessed_data`), with one number compared with `base`. Don't build
the package. Don't read the other designs.
