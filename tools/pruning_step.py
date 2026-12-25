"""New pruning weights from the files of `stardust pruning-slopes`, added up.

    python3 tools/pruning_step.py nets/stardust.prune NUDGE STEP slopes*.txt > new.prune

Prints for each weight how much its nudge up beats its nudge down (Elo, with its standard
error), then moves it by STEP nudges per 2 standard errors, at most STEP * 1.5, and not at
all where the evidence is under one standard error.
"""
import math, sys

weights = [float(x) for x in open(sys.argv[1]).read().split()]
nudge, step = float(sys.argv[2]), float(sys.argv[3])
pairs, squares, sums = 0, 0.0, [0.0] * len(weights)
for path in sys.argv[4:]:
    head, row = open(path).read().splitlines()[:2]
    pairs, squares = pairs + int(head.split()[0]), squares + float(head.split()[1])
    sums = [a + float(b) for a, b in zip(sums, row.split())]
error = math.sqrt(squares / pairs / pairs)
# A pair's result runs from -2 to 2: a mean of m is a score of 1/2 + m/4.
elo = lambda m: m / 4 * 1600 / math.log(10)
print(f"{pairs} pairs, one standard error is {elo(error):.2f} Elo", file=sys.stderr)
for i, s in enumerate(sums):
    z = s / pairs / error
    move = 0 if abs(z) < 1 else max(-1.5, min(1.5, z / 2)) * step * nudge
    print(f"{i:3} {weights[i]:8.3f} {elo(s / pairs):+7.2f} Elo  {z:+5.1f} errors  moves {move:+.2f}", file=sys.stderr)
    weights[i] += move
print(" ".join(f"{w:.3f}" for w in weights))
