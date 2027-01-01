"""Fair openings for engine matches: makes a book, or checks one.

    python3 tools/fair_book.py make ENGINE COUNT OUT [SEED]    # adds to OUT until it holds COUNT openings
    python3 tools/fair_book.py check ENGINE BOOK [BOOK...]     # names every unfair opening; fails if there is one
    python3 tools/fair_book.py clean ENGINE BOOK OUT           # BOOK without its unfair openings

No side may start more than LIMIT centipawns better, searched for NODES positions. An opening that is
decided before the first move makes both games of a pair go to the same colour: they say nothing about the
engines. `make` starts from the usual first moves and goes on for 8 to 14 plies, each picked at random
among moves close to the best, without edge pawns in the first four moves: fair, but also real chess. To
keep fair from meaning dull, at least 28 pieces must be left, with both queens. Options for the engine go in
OPTIONS, such as `EvalFile=net.nnue;Hash=32`. Another engine as ENGINE gives a second opinion; Stockfish's
may choose openings for matches, never for tuning or training.
"""
import os, random, subprocess, sys

LIMIT, NODES = int(os.environ.get("LIMIT", 40)), int(os.environ.get("NODES", 100_000))

FIRST = ["e2e4"] * 4 + ["d2d4"] * 4 + ["c2c4"] * 2 + ["g1f3"] * 2 + ["g2g3", "b2b3"]


class Engine:
    def __init__(self, path):
        self.p = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        for o in filter(None, os.environ.get("OPTIONS", "Hash=32").split(";")):
            self.say("setoption name %s value %s" % tuple(o.split("=", 1)))
        self.say("isready")
        for line in self.p.stdout:
            if "error" in line.lower():
                sys.exit(line)
            if line.startswith("readyok"):
                return
        sys.exit("the engine stopped")

    def say(self, text):
        self.p.stdin.write(text + "\n")

    def search(self, moves, nodes, lines=1):
        """The best moves with White's score in centipawns, best first."""
        self.say(f"setoption name MultiPV value {lines}")
        self.say("position startpos" + (" moves " + " ".join(moves) if moves else ""))
        self.say(f"go nodes {nodes}")
        sign, found = 1 if len(moves) % 2 == 0 else -1, {}
        for text in self.p.stdout:
            w = text.split()
            if w and w[0] == "bestmove":
                return [found[k] for k in sorted(found)]
            if "score" in w and " pv " in text and "bound" not in text:
                i = w.index("score")
                value = int(w[i + 2]) if w[i + 1] == "cp" else 10_000 if int(w[i + 2]) > 0 else -10_000
                rank = int(w[w.index("multipv") + 1]) if "multipv" in w else 1
                found[rank] = (w[w.index("pv") + 1], sign * value)
        sys.exit("the engine stopped")

    def score(self, moves):
        self.say("ucinewgame")
        found = self.search(moves, NODES)
        return found[0][1] if found else 10_000

    def position(self):
        self.say("d")
        return " ".join(self.p.stdout.readline().split()[:4])


def read(book):
    return [l.strip() for l in open(book) if l.strip() and l[0] != "#"]


def moves_of(line):
    return line.split(":")[-1].split()


def make(engine, count, out, seed=1):
    kept = read(out) if os.path.exists(out) else []
    rng, cache, ends, tried = random.Random(f"{seed} {len(kept)}"), {}, set(), 0
    for line in kept:
        engine.search(moves_of(line), 1)
        ends.add(engine.position())
    if not kept:
        with open(out, "w") as f:
            f.write(f"# Fair, varied openings for engine matches, made by tools/fair_book.py: after {NODES:,} positions\n"
                    f"# neither side is more than {LIMIT} centipawns better. UCI moves.\n")
    while len(kept) < count:
        tried += 1
        moves = [rng.choice(FIRST)]
        for _ in range(rng.randint(7, 13)):
            key = " ".join(moves)
            if key not in cache:
                sign, slack = 1 if len(moves) % 2 == 0 else -1, 30 if len(moves) < 6 else 20
                best = engine.search(moves, 4000, 8)
                near = [m for m, s in best if sign * (best[0][1] - s) <= slack]
                cache[key] = [m for m in near if len(moves) >= 8 or m[0] not in "ah"] or near
            moves.append(rng.choice(cache[key]))
        engine.search(moves, 1)
        end = engine.position()
        board = end.split()[0]
        if end in ends or sum(c.isalpha() for c in board) < 28 or "q" not in board or "Q" not in board:
            continue
        ends.add(end)  # other move orders count once, and a refused one is not tried again
        if abs(engine.score(moves)) > LIMIT:
            continue
        kept.append(f"{len(kept) + 1}: {' '.join(moves)}")
        with open(out, "a") as f:
            f.write(kept[-1] + "\n")
        if len(kept) % 100 == 0:
            print(len(kept), "kept,", tried, "tried", flush=True)


def check(engine, books):
    unfair = 0
    for book in books:
        lines = read(book)
        scores = [engine.score(moves_of(l)) for l in lines]
        bad = [(s, l) for s, l in zip(scores, lines) if abs(s) > LIMIT]
        for s, l in bad:
            print(f"  {s:+5d}  {l}")
        print(f"{book}: {len(bad)} of {len(lines)} openings are more than {LIMIT} centipawns from level")
        unfair += len(bad)
    return unfair


def clean(engine, book, out):
    lines = open(book).read().splitlines()
    kept = [l for l in lines if not l.strip() or l[0] == "#" or abs(engine.score(moves_of(l))) <= LIMIT]
    with open(out, "w") as f:
        f.write("\n".join(kept) + "\n")
    print(f"{out}: {len(kept)} of {len(lines)} lines kept")


if __name__ == "__main__":
    job, path, *rest = sys.argv[1:] if len(sys.argv) > 3 else sys.exit(__doc__)
    engine = Engine(path)
    if job == "make":
        make(engine, int(rest[0]), *rest[1:])
    elif job == "check":
        sys.exit(1 if check(engine, rest) else 0)
    elif job == "clean":
        clean(engine, *rest)
    else:
        sys.exit(__doc__)
