"""Makes a book of natural, level openings: what engine testers such as CCRL play from.

    python3 tools/natural_book.py ENGINE PER_LINE OUT [SEED]

Each line starts with one of the well-known openings in books/openings.txt and is carried on to 6 to 10
moves a side, each time picking at random among moves within 20 centipawns of the best. It is kept if a
deeper search then calls the position level: White between -40 and +60 centipawns. CCRL allows general
books of at most 12 moves a side. Clean the result with tools/fair_book.py.
"""
import os, random, re, subprocess, sys

engine, per_line, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
rng = random.Random(int(sys.argv[4]) if len(sys.argv) > 4 else 1)
p = subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)


def search(moves, depth, multipv):
    p.stdin.write(f"setoption name MultiPV value {multipv}\nposition startpos moves {' '.join(moves)}\ngo depth {depth}\n")
    found = {}
    for text in p.stdout:
        if text.startswith("bestmove"):
            return [found[k] for k in sorted(found)]
        m = re.search(r"(?:multipv (\d+) )?score (cp|mate) (-?\d+) .* pv (\S+)", text)
        if m:
            found[int(m[1] or 1)] = (m[4], int(m[3]) if m[2] == "cp" else 10_000)


p.stdin.write("setoption name Hash value 16\n")
here = os.path.dirname(os.path.abspath(__file__))
roots = [l.strip().split(":") for l in open(os.path.join(here, "../books/openings.txt")) if l[0] != "#" and ":" in l]
kept, ends, cache = [[] for _ in roots], set(), {}
for (name, line), mine in zip(roots, kept):
    tries = 0
    while len(mine) < per_line and tries < per_line * 20:
        tries += 1
        moves = line.split()
        for _ in range(rng.randint(12, 20) - len(moves)):
            key = " ".join(moves)
            if key not in cache:
                best = search(moves, 8, 6)
                cache[key] = [m for m, s in best if s >= best[0][1] - 20]
            if not cache[key]:
                break
            moves.append(rng.choice(cache[key]))
        found = search(moves, 13, 1)
        if not found or not -40 <= found[0][1] * (1 if len(moves) % 2 == 0 else -1) <= 60:
            continue
        p.stdin.write("d\n")
        end = " ".join(p.stdout.readline().split()[:4])  # transpositions count once
        if end not in ends:
            ends.add(end)
            mine.append(f"{name}: {' '.join(moves)}")
    print(name, len(mine), "of", tries, flush=True)
p.stdin.write("quit\n")
# In turn, so that even a short match sees many different openings.
lines = [mine[i] for i in range(per_line) for mine in kept if i < len(mine)]
with open(out, "w") as f:
    f.write("# Natural, level openings for matches under CCRL-like conditions, made by tools/natural_book.py.\n")
    f.write("# 6 to 10 moves a side from 50 well-known openings. UCI moves.\n" + "\n".join(lines) + "\n")
