"""Reads `stardust margins` files: how far below the static score does a search of d plies end,
and does the network's expected error say how wide that spread is?

    python3 scripts/margins.py FILE..."""
import sys
import numpy as np
x = np.array([list(map(int, l.split())) for f in sys.argv[1:] for l in open(f) if len(l.split()) > 4])
x = x[np.abs(x[:, 0]) < 600]
still, sigma, deep = x[:, 0], x[:, 1], x[:, 3:]
q = np.quantile(sigma, [0, .2, .4, .6, .8, 1])
q[-1] += 1
print(f"{len(x)} positions. The margin that is wrong in 5% / 2% of them.")
for word, sign in (("drop", 1), ("rise", -1)):
    print(f"\n{word}, by expected error")
    print(" " * 16 + "".join(f"{f'{d} plies':>14}" for d in range(1, deep.shape[1] + 1)))
    for lo, hi in [*zip(q, q[1:]), (0, 1e9)]:
        pick = (sigma >= lo) & (sigma < hi)
        row = [np.quantile(sign * (still - deep[:, d])[pick], [.95, .98]) for d in range(deep.shape[1])]
        name = "all" if hi == 1e9 else f"{lo:.0f}-{hi - 1:.0f}"
        print(f"{name:14}  " + "".join(f"{f'{a:.0f} / {b:.0f}':>14}" for a, b in row))

# The margin that is wrong in 2%, as a line through each depth: per point of expected error, and fixed.
for word, sign in (("drop", 1), ("rise", -1)):
    fits = []
    for d in range(deep.shape[1]):
        points = [(sigma[p].mean(), np.quantile(sign * (still - deep[:, d])[p], .98)) for p in np.array_split(np.argsort(sigma), 10)]
        fits.append("{:.2f}s{:+.0f}".format(*np.polyfit(*zip(*points), 1)))
    print(f"2% line, {word}: " + "  ".join(fits))
gap = np.abs(still[:, None] - deep)
rank = lambda v: np.argsort(np.argsort(v))
print("rank correlation of expected and real gap: " + " ".join(f"{np.corrcoef(rank(sigma), rank(gap[:, d]))[0, 1]:.2f}" for d in range(deep.shape[1])))
flat = np.abs(still)
print("the same for the size of the static score:   " + " ".join(f"{np.corrcoef(rank(flat), rank(gap[:, d]))[0, 1]:.2f}" for d in range(deep.shape[1])))
