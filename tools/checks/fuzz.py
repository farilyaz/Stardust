"""Faults by force: odd input, tiny clocks and random games against the real program. Prints only what goes wrong."""
import subprocess, sys, random, time, threading, queue, collections
eng = sys.argv[1]; rng = random.Random(7); bad = collections.Counter()
class E:
    def __init__(s, *opts):
        s.p = subprocess.Popen([eng], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        s.q = queue.Queue(); threading.Thread(target=lambda: [s.q.put(l.rstrip()) for l in s.p.stdout] + [s.q.put(None)], daemon=True).start()
        s.say("setoption name Hash value 8"); [s.say(o) for o in opts]; s.say("isready"); s.until("readyok", 20)
    def say(s, t): s.p.stdin.write(t + "\n")
    def until(s, w, t=4):
        out = []
        while True:
            l = s.q.get(timeout=t)
            if l is None: raise EOFError(s.p.stderr.read()[-300:])
            out.append(l)
            if l.startswith(w): return out
def note(kind, what):
    bad[kind] += 1
    if bad[kind] <= 4: print("FAULT", kind, "|", what, flush=True)
def guard(name, f):
    try: f()
    except queue.Empty: note("hang", name)
    except (EOFError, BrokenPipeError) as x: note("crash", f"{name}: {x}")
# 1 odd input
odd = ["", "   ", "position", "position fen", "position fen x", "position startpos moves", "position startpos moves e2e5", "position startpos moves e2e4 e7e5 zz", "go depth 0", "go depth -5", "go nodes 0",
 "go nodes 1", "go movetime 0", "go wtime 0 btime 0", "go wtime -50 btime -50 winc 0 binc 0", "go wtime 5 btime 5", "go wtime 100 btime 100 movestogo 0", "go wtime 99999999999999999999 btime 1", "go wtime 9000000000000000000 btime 9000000000000000000 winc 9000000000000000000 binc 1", "go mate 1 depth 5",
 "go searchmoves depth 3", "go searchmoves e2e4 depth 3", "go perft x", "setoption", "setoption name", "setoption name Hash", "setoption name Hash value x", "setoption name hash value 1", "setoption name Nope value 1",
 "setoption name EvalFile value /nope", "setoption name SyzygyPath value /nope", "setoption name MultiPV value 0", "setoption name Threads value 0", "stop", "stop", "ponderhit", "ucinewgame", "go infinite\nstop", "go ponder wtime 1000 btime 1000\nponderhit", "go ponder depth 2\nstop",
 "position fen 4k3/8/8/8/8/8/8/4K3 w - - 0 1", "position fen 4k3/8/8/8/8/8/8/4K3 w", "position fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", "position fen 4k2r/8/8/8/8/8/8/4K3 w KQkq - 0 1", "position fen 4k3/8/8/8/8/8/8/4K2R w K - 99 80",
 "position fen 4k3/8/8/8/8/8/8/4K2R w K - 100 80", "position fen QQQQQQQQ/QQQQQQQQ/8/8/8/8/8/K6k w - - 0 1", "position fen 8/8/8/8/8/8/8/8 w - - 0 1", "position fen R6R/3Q4/1Q4Q1/4Q3/2Q4Q/Q4Q2/pp1Q4/kBNN1KB1 w - - 0 1"]
def one(o):
    e = E(); e.say("position startpos"); e.say(o)
    if o.startswith("go") and "perft" not in o:
        e.until("bestmove")
    e.say("go depth 4"); b = e.until("bestmove")[-1]; e.say("isready"); e.until("readyok"); e.say("quit")
    if "bestmove 0000" in b and "5Q2" not in o: note("no move", o)
for o in odd: guard(repr(o), lambda: one(o))
# 2 games at tiny clocks: late moves, illegal moves, weak first moves
def game(k):
    e, moves, late = E("setoption name Move Overhead value 30"), [], 0
    clock, inc = [[300, 10], [1000, 10], [60, 0], [100, 50]][k % 4]; c = [clock, clock]
    for ply in range(70):
        e.say("position startpos moves " + " ".join(moves)); t = time.time()
        e.say(f"go wtime {c[0]} btime {c[1]} winc {inc} binc {inc}"); out = e.until("bestmove"); used = (time.time() - t) * 1000
        m = out[-1].split()[1]; s = ply % 2
        if m in ("0000", "(none)"): break
        if used > c[s] + 5: note("late", f"{used:.0f} ms used, {c[s]:.0f} left")
        if not any(" depth " in l for l in out): note("no search", f"{c[s]:.0f} ms left: {m} unsearched")
        c[s] = max(1, c[s] - used + inc); moves.append(m)
    e.say("quit")
for k in range(8): guard(f"game {k}", lambda: game(k))
# 3 quit, stop and new options in the middle of a search
def middle(t):
    e = E(f"setoption name Threads value {t}")
    for _ in range(15):
        e.say("position startpos"); e.say("go infinite"); time.sleep(rng.random() / 50); e.say(rng.choice(["stop", "setoption name Hash value 4", "position startpos moves e2e4", "ucinewgame"])); e.until("bestmove", 5)
    t0 = time.time(); e.say("go infinite"); e.say("quit"); e.p.wait(5)
guard("middle 1", lambda: middle(1)); guard("middle 3", lambda: middle(3))
print("done", dict(bad))
