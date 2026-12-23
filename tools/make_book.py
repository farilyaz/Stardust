"""Makes a book of varied, slightly unbalanced openings for engine matches.

    python3 tools/make_book.py ENGINE COUNT OUT [SEED] [LOW] [HIGH]

From the start position Stardust plays both sides for 8 to 12 plies, each time picking at
random among moves close to its best one, so the lines are varied but sensible. A line is
kept if one side then stands better by LOW to HIGH centipawns in a deeper search, which
makes fewer draws. The point is variety: a long match should not replay a few openings.
"""
import random
import re
import subprocess
import sys

engine, count, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
seed, low, high = (int(sys.argv[i]) if len(sys.argv) > i else d for i, d in ((4, 1), (5, 50), (6, 110)))
rng = random.Random(seed)
p = subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)


def say(s):
    p.stdin.write(s + "\n")
    p.stdin.flush()


def lines(moves, depth, multipv):
    """The engine's best moves with their scores, best first."""
    say(f"setoption name MultiPV value {multipv}")
    say("position startpos" + (" moves " + " ".join(moves) if moves else ""))
    say(f"go depth {depth}")
    found = {}
    while True:
        text = p.stdout.readline()
        if not text:
            sys.exit("the engine stopped")
        if text.startswith("bestmove"):
            return [found[k] for k in sorted(found)]
        m = re.search(r"(?:multipv (\d+) )?score (cp|mate) (-?\d+) .* pv (\S+)", text)
        if m:
            score = int(m[3]) if m[2] == "cp" else 10_000
            found[int(m[1] or 1)] = (m[4], score)


say("setoption name Hash value 16")
cache, kept, ends, tried = {}, [], set(), 0
while len(kept) < count:
    tried += 1
    moves = []
    for _ in range(rng.randint(8, 12)):
        key = " ".join(moves)
        if key not in cache:
            best = lines(moves, 7, 8)
            # Early moves may stray further from the best one: that is where variety comes from.
            slack = 45 if len(moves) < 4 else 30
            cache[key] = [m for m, s in best if s >= best[0][1] - slack]
        moves.append(rng.choice(cache[key]))
    found = lines(moves, 13, 1)
    if not found or not low <= abs(found[0][1]) <= high:
        continue
    say("d")
    end = " ".join(p.stdout.readline().split()[:4])  # transpositions count once
    if end in ends:
        continue
    ends.add(end)
    kept.append(f"{len(kept) + 1}: {' '.join(moves)}")
    if len(kept) % 100 == 0:
        print(len(kept), "of", tried, flush=True)
say("quit")
with open(out, "w") as f:
    f.write("# Varied, slightly unbalanced openings for engine matches, made by tools/make_book.py\n")
    f.write(f"# (seed {seed}, one side better by {low} to {high} centipawns). UCI moves.\n")
    f.write("\n".join(kept) + "\n")
