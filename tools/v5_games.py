"""Games of v5 copies on the rented machine, one game to a core, both engines of a game on that core.

    python3 tools/v5_games.py play DIR NET MINUTES PLAN...    PLAN: foe:kind:pairs, played in turns
    python3 tools/v5_games.py report DIR

foes: v3net (the same engine with v3's network), v4 (the same engine with the compact network), v3 (v3 whole, its
own search), stockfish. Kinds: equal (30,000 positions a move), fast (10+0.1), slow (60+0.6), ccrl (40 moves a
minute, repeating, 256 MB, five-piece tables). Every move's depth, positions and time are kept in the .log files."""
import collections, glob, itertools, math, os, re, statistics as st, subprocess, sys, threading, time

BASE = "/workspace/games"
CORES = [int(c) for c in os.environ.get("CORES", "8 10 12 13 14 15 16 17 18 19").split()]
# FAST: 4930665 asking only for the first line of each row: the same searches, about 8% faster on this machine.
SOURCE = os.environ.get("SOURCE", "/workspace/cost-4930665")
ENGINE = os.environ.get("ENGINE", SOURCE + "/target/release/stardust")
BIN = f"{BASE}/bin-{os.path.basename(ENGINE if 'ENGINE' in os.environ else SOURCE)}"
FOES = {"v3net": (ENGINE, "/workspace/cost/nets/stardust.nnue"), "v4": (ENGINE, "/workspace/games/compact.nnue"),
        "v3": ("/workspace/v3src/target/release/stardust", None), "stockfish": ("/workspace/sf/src/stockfish", None)}
# Always known by name, so that finished games can be counted anywhere.
FOES.update({n: (f"/workspace/foes/{n}", None) for n in ("Reckless_0.9", "Berserk_13", "Viridithas_15", "Berserk_9", "Velvet_7.3", "Stockfish_11",
                                                           "Koivisto_6", "Marvin_6.3", "Rice_7")})
# Other engines: every program in /workspace/foes is called by its file's name.
FOES.update({os.path.basename(p): (p, None) for p in sorted(glob.glob("/workspace/foes/*")) if os.path.isfile(p)})
# Other v5 networks in the same engine: RIVALS="v5-10b=/path/net.nnue ..."
FOES.update({n: (ENGINE, p) for n, p in (r.split("=", 1) for r in os.environ.get("RIVALS", "").split())})
REFEREE = os.environ.get("REFEREE", ENGINE)  # the match program, which must know Chess960 for `two`
KINDS = {"equal": (["--nodes", "30000"], "books/level.txt"), "fast": (["--tc", "10+0.1"], "books/level.txt"),
         "slow": (["--tc", "60+0.6"], "books/level.txt"), "ccrl": (["--tc", "40/60"], "books/level.txt"),
         "blitz": (["--tc", "120+1"], "books/level.txt"),
         "long": (["--tc", "40/900"], "books/level.txt"),
         "two": (["--tc", "40/120"], "books/chess960.txt")}  # CCRL 40/2, which is Chess960; and CCRL Blitz, 2 minutes and 1 second a move, and CCRL 40/15


def named(name, program):
    """The match program calls an engine by its file's name."""
    path = f"{BIN}/{name}"
    os.makedirs(BIN, exist_ok=True)
    if not os.path.islink(path):
        os.symlink(program, path)
    return path


def versus(core, net, foe, kind, pairs, seed, out):
    limit, book = KINDS[kind]
    shared = "Threads=1,Hash=" + ("256,SyzygyPath=/workspace/tb" if kind in ("ccrl", "blitz", "long", "two") else "64" if kind != "equal" else "16")
    program, other = FOES[foe]
    referee = REFEREE if kind == "two" else ENGINE  # the match program that knows Chess960; v5 itself is the same program as ever
    shared += ",UCI_Chess960=true" if kind == "two" else ""
    with open(out + ".part", "w") as f:
        subprocess.run(["taskset", "-c", str(core), referee, "versus", "--a", named("v5", ENGINE), "--a-options", f"EvalFile={net},{shared}",
                        "--b", named(foe, program), "--b-options", (f"EvalFile={other}," if other else "") + ("OwnBook=false," if foe in ("Marvin_6.3", "Koivisto_6") else "") + shared, "--threads", "1",
                        "--elo0", "0", "--elo1", "0.01", "--pairs", str(pairs), "--seed", str(seed), "--book", book, "--pgn", out + ".pgn", *limit],
                       stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, STARDUST_SEARCH_LOG=out + ".log"), cwd=SOURCE)
    os.replace(out + ".part", out + ".txt")


def read(path):
    text = open(path).read()
    w, p = re.findall(r"^wins (\d+) draws (\d+) losses (\d+)", text, re.M), re.findall(r"^pairs scoring [^:]*: ([\d ]+)", text, re.M)
    return ([int(x) for x in w[-1]], [s / 2 for s, n in enumerate(map(int, p[-1].split())) for _ in range(n)]) if w and p else None


def report(folder):
    lines = []
    for kind, foe in itertools.product(KINDS, FOES):
        files = sorted(glob.glob(f"{folder}/{kind}-{foe}-*.txt"))
        found = [r for r in map(read, files) if r]
        if not found:
            continue
        wdl, pairs = [sum(r[0][i] for r in found) for i in range(3)], [p for r in found for p in r[1]]
        mean = sum(pairs) / len(pairs) / 2
        spread = math.sqrt(sum((p / 2 - mean) ** 2 for p in pairs) / max(len(pairs) - 1, 1) / len(pairs))
        elo = lambda p: -400 * math.log10(1 / min(max(p, 1e-3), 1 - 1e-3) - 1)
        lost = sum(open(f[:-4] + ".pgn").read().count("time forfeit") for f in files if os.path.exists(f[:-4] + ".pgn"))
        lines.append(f"{kind:6} against {foe:9} {sum(wdl):4} games +{wdl[0]} ={wdl[1]} -{wdl[2]}  {elo(mean):+.0f} +/- {(elo(mean + 1.96 * spread) - elo(mean - 1.96 * spread)) / 2:.0f}"
                     + (f", {lost} lost on time" if lost else ""))
        seen = collections.defaultdict(lambda: collections.defaultdict(list))
        for f in files:
            core = open(f[:-4] + ".core").read().strip()
            for l in open(f[:-4] + ".log"):
                who, info = l.rstrip("\n").split("\t", 1)
                got = {k: int(m[1]) for k in ("depth", "seldepth", "nodes", "time") if (m := re.search(rf"\b{k} (\d+)", info))}
                if len(got) == 4:
                    seen[who, "fast core" if int(core) < 12 else "slow core"]["x"].append(got)
        for (who, where), s in sorted(seen.items()):
            s = s["x"]
            ms = sum(g["time"] for g in s)
            lines.append(f"         {who:9} {where}: {len(s):6} moves, depth {st.mean(g['depth'] for g in s):.1f} (seldepth {st.mean(g['seldepth'] for g in s):.1f}), "
                         f"{ms / len(s):.0f} ms, {sum(g['nodes'] for g in s) / max(ms, 1):,.0f} thousand positions a second")
    return "\n".join(lines) or "nothing yet"


def play(folder, net, minutes, plans):
    folder = os.path.abspath(folder)
    os.makedirs(folder, exist_ok=True)
    for name, program in [("v5", ENGINE)] + [(f, p) for f, (p, _) in FOES.items()]:
        named(name, program)
    until, plans = time.time() + float(minutes) * 60, [p.split(":") for p in plans]
    size = lambda kind: 5 if kind == "equal" else 1
    rows = [[(foe, kind, i) for i in range(int(os.environ.get("FROM", 0)), int(pairs) // size(kind))] for foe, kind, pairs in plans]
    jobs, lock = iter([j for t in itertools.zip_longest(*rows) for j in t if j]), threading.Lock()

    def busy(core):
        """Whether a match from before still plays on this core."""
        for p in glob.glob("/proc/[0-9]*/cmdline"):
            try:
                if b"\0versus\0" in open(p, "rb").read() and os.sched_getaffinity(int(p.split("/")[2])) == {core}:
                    return True
            except OSError:
                pass

    def worker(core):
        while busy(core):
            time.sleep(3)
        while time.time() < until:
            with lock:
                job = next(jobs, None)
            if job is None:
                return
            foe, kind, i = job
            out = f"{folder}/{kind}-{foe}-{i:03}"
            try:  # whoever makes this file plays the pair: several programs can share one list
                with open(out + ".core", "x") as f:
                    f.write(str(core))
            except FileExistsError:
                continue
            if not os.path.exists(out + ".txt"):
                versus(core, net, foe, kind, size(kind), 1 + i * size(kind), out)
    threads = [threading.Thread(target=worker, args=(c,)) for c in CORES]
    [t.start() for t in threads]
    [t.join() for t in threads]
    print(time.strftime("%H:%M", time.gmtime()), folder, "with", ENGINE, "\n" + report(folder), flush=True)


if __name__ == "__main__":
    print(report(sys.argv[2])) if sys.argv[1] == "report" else play(*sys.argv[2:5], sys.argv[5:])
