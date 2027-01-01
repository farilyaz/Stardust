"""How good are the moves a search picks? A much deeper search judges them.

Games between two versions give one of three results after some 150 moves, and need thousands of games
to see 5 Elo. Here both versions pick a move in the same positions at a fixed number of nodes; only
where they differ, a search many times deeper scores both moves. The mean difference in expected
score a move is the measure: every move counts, and equal choices add no noise.

    regret.py positions ENGINE --book books/fair.txt --count 4000 --out pos.txt
    regret.py pick NAME ENGINE pos.txt --nodes 100000 --dir lab       # writes lab/NAME.picks
    regret.py judge ENGINE pos.txt --nodes 1000000 --dir lab          # scores every picked move once
    regret.py report pos.txt --dir lab BASE                          # each version against BASE

A position is `fen|moves`, so repetitions count as they did in the game. An ENGINE may carry UCI
options: path,Name=Value,... The judge must stay the same for a whole comparison.
"""
import argparse, math, os, queue, random, subprocess, sys, threading

SCALE = 60.0  # centipawns of our network to one unit of the logistic curve


class Engine:
    def __init__(self, spec, hash_mb=16):
        path, *options = spec.split(",")
        self.p = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.send("uci")
        for o in [f"Hash={hash_mb}", "Threads=1", *options]:
            self.send("setoption name {} value {}".format(*o.split("=", 1)))
        self.wait("readyok", "isready")

    def send(self, line):
        self.p.stdin.write(line + "\n")

    def wait(self, word, line):
        self.send(line)
        last = ""
        for out in self.p.stdout:
            if " score " in out:
                last = out
            if out.startswith(word):
                return out.split(), last.split()
        raise RuntimeError(f"engine stopped: {self.p.args}")

    def search(self, position, nodes, fresh=True):
        """The move, its score for the side to move (None if there was no legal move), and the depth."""
        if fresh:
            self.send("ucinewgame")
        fen, _, moves = position.partition("|")
        self.send(f"position fen {fen}" + (f" moves {moves}" if moves else ""))
        best, info = self.wait("bestmove", f"go nodes {nodes}")
        if len(best) < 2 or best[1] in ("0000", "(none)") or not info:
            return None, None, 0
        kind, value = info[info.index("score") + 1], int(info[info.index("score") + 2])
        if kind == "mate":
            value = 3000 if value > 0 else -3000
        return best[1], value, int(info[info.index("depth") + 1])

    def close(self):
        self.send("quit")
        self.p.wait()


def parallel(spec, jobs, work, threads, hash_mb=16):
    """Runs work(engine, job) over the jobs, each thread with its own engine; yields results as they come."""
    todo, done = queue.SimpleQueue(), queue.SimpleQueue()
    for j in jobs:
        todo.put(j)

    def run():
        try:
            e = Engine(spec, hash_mb)
            while True:
                try:
                    j = todo.get_nowait()
                except queue.Empty:
                    break
                done.put((j, work(e, j)))
            e.close()
        except Exception as err:
            done.put((None, err))

    for _ in range(threads):
        threading.Thread(target=run, daemon=True).start()
    for _ in jobs:
        j, r = done.get()
        if j is None:
            raise r
        yield j, r


def expected(score):
    return 1 / (1 + math.exp(-max(-3000, min(3000, score)) / SCALE))


def positions(a):
    """Self-play from the book; one position in `every` is kept, while neither side is clearly winning."""
    lines = [l.strip() for l in open(a.book) if l.strip() and not l.startswith("#")]
    lines = [l.split(":", 1)[-1].strip() for l in lines]
    random.Random(a.seed).shuffle(lines)
    start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

    def play(e, job):
        n, line = job
        rng, moves, kept, level = random.Random(a.seed * 100003 + n), line.split(), [], 0
        e.send("ucinewgame")
        while len(moves) < 240:
            m, score, _ = e.search(f"{start}|{' '.join(moves)}", a.play_nodes, fresh=False)
            if m is None or abs(score) > 250:
                break
            level = level + 1 if score == 0 else 0
            if level > 6:
                break
            if rng.randrange(a.every) == 0:
                kept.append(f"{start}|{' '.join(moves)}")
            moves.append(m)
        return kept

    found = []
    jobs = [(i, lines[i % len(lines)]) for i in range(min(len(lines), a.count * a.every // 60 + 8))]
    for _, kept in parallel(a.engine, jobs, play, a.threads):
        found += kept
    found = sorted(set(found))
    random.Random(a.seed).shuffle(found)
    open(a.out, "w").write("\n".join(found[:a.count]) + "\n")
    print(f"{min(len(found), a.count)} positions from {len(jobs)} games")


def read(path):
    return open(path).read().split("\n")[:-1]


def pick(a):
    pos = read(a.positions)
    out, depth = [None] * len(pos), 0
    for i, (m, s, d) in parallel(a.engine, range(len(pos)), lambda e, i: e.search(pos[i], a.nodes), a.threads):
        out[i] = f"{m} {s} {d}"
        depth += d
    os.makedirs(a.dir, exist_ok=True)
    open(f"{a.dir}/{a.name}.picks", "w").write("\n".join(out) + "\n")
    print(f"{a.name}: mean depth {depth / len(pos):.2f}", flush=True)


def picks(folder):
    names = sorted(f[:-6] for f in os.listdir(folder) if f.endswith(".picks"))
    return {n: [l.split()[0] for l in read(f"{folder}/{n}.picks")] for n in names}


def cache(folder):
    known = {}
    if os.path.exists(f"{folder}/judged.txt"):
        for l in read(f"{folder}/judged.txt"):
            i, m, s = l.split()
            known[int(i), m] = int(s)
    return known


def judge(a):
    pos, chosen, known = read(a.positions), picks(a.dir), cache(a.dir)
    want = []
    for i in range(len(pos)):
        moves = {c[i] for c in chosen.values() if i < len(c)}
        if len(moves) > 1:
            want += [(i, m) for m in sorted(moves) if (i, m) not in known]

    def work(e, job):
        i, m = job
        _, s, _ = e.search(pos[i] + ("" if pos[i].endswith("|") else " ") + m, a.nodes)
        # No legal reply: mate or stalemate; the engine picking it almost always means mate.
        return 3000 if s is None else -s

    with open(f"{a.dir}/judged.txt", "a") as f:
        for (i, m), s in parallel(a.engine, want, work, a.threads, 64):
            f.write(f"{i} {m} {s}\n")
            f.flush()
    print(f"{len(want)} moves judged, {len(known)} known already", flush=True)


def report(a):
    chosen, known = picks(a.dir), cache(a.dir)
    base = chosen[a.base]
    print(f"{'against ' + a.base:28} moves differ   gain per 1000 moves     95%      z")
    for name, c in chosen.items():
        if name == a.base:
            continue
        gains = [0.0 if x == y else expected(known[i, x]) - expected(known[i, y]) for i, (x, y) in enumerate(zip(c, base))]
        n, mean = len(gains), sum(gains) / len(gains)
        se = math.sqrt(sum((g - mean) ** 2 for g in gains) / n / (n - 1))
        differ = sum(x != y for x, y in zip(c, base)) / n
        print(f"{name:28} {differ:11.1%}  {1000 * mean:+14.2f}   +/- {1960 * se:6.2f}  {mean / se if se else 0:+6.2f}")


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = p.add_subparsers(required=True)
for f, args in ((positions, ["engine"]), (pick, ["name", "engine", "positions"]), (judge, ["engine", "positions"]), (report, ["positions", "base"])):
    s = sub.add_parser(f.__name__)
    s.set_defaults(run=f)
    for x in args:
        s.add_argument(x)
    s.add_argument("--threads", type=int, default=1)
    s.add_argument("--nodes", type=int, default=100000)
    s.add_argument("--dir", default="lab")
    if f is positions:
        s.add_argument("--book", default="books/fair.txt")
        s.add_argument("--count", type=int, default=4000)
        s.add_argument("--every", type=int, default=6)
        s.add_argument("--play-nodes", type=int, default=20000)
        s.add_argument("--seed", type=int, default=1)
        s.add_argument("--out", default="pos.txt")
if __name__ == "__main__":
    a = p.parse_args()
    a.run(a)
