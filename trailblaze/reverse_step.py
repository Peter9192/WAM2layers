"""Can a tracking step be undone by computing, instead of replaying the history?

1D periodic upwind, the horizontal part of a step. Undoing a step means solving
A s_old = s_new. The shortest waves are damped by |1 - 2c| per step (c: Courant number),
so undoing them amplifies them by 1 / |1 - 2c|; at c = 0.5 the step can't be undone at
all. Rounding errors then grow without bound. Stepping with the opposite wind instead
smears the moisture out a second time.

uv run python trailblaze/reverse_step.py
"""

import numpy as np

N = 100
blob = np.exp(-(((np.arange(N) - 50) / 5.0) ** 2))


def upwind(c):
    """s_new = A s_old, wind to the east, Courant number c."""
    return (1 - c) * np.eye(N) + c * np.roll(np.eye(N), 1, axis=0)


for c in [0.2, 0.4, 0.5, 0.6]:
    print(
        f"Courant {c}: shortest wave damped by {abs(1 - 2 * c):.2f} per step, "
        f"condition number {np.linalg.cond(upwind(c)):.1e}"
    )

A = upwind(0.4)
for n in [10, 20, 30]:
    s = blob.astype(np.float32)  # float32, as in the model
    for _ in range(n):
        s = (A @ s).astype(np.float32)
    for _ in range(n):
        s = np.linalg.solve(A, s).astype(np.float32)
    print(f"{n} steps, then {n} undone: largest error {abs(s - blob).max():.1e}")

s = blob.copy()
for _ in range(10):
    s = A @ s
for _ in range(10):
    s = A.T @ s  # the opposite wind
print(f"10 steps, then 10 with the opposite wind: peak {s.max():.2f} instead of 1")
