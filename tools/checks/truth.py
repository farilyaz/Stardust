"""Checks what the engine says: legal lines, mates that are mates, sane fields. A second copy plays the moves."""
import subprocess, sys, random, collections
eng, net, n = sys.argv[1], sys.argv[2], int(sys.argv[3]); rng = random.Random(int(sys.argv[4])); bad = collections.Counter(); seen = collections.Counter()
def start(*o):
    p = subprocess.Popen([eng], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    for x in o: p.stdin.write(f"setoption name {x}\n")
    return p
def ask(p, t, end):
    p.stdin.write(t + "\n"); out = []
    for l in p.stdout:
        out.append(l.strip())
        if l.startswith(end): return out
    print("DIED after", t[:200]); sys.exit(1)
judge = start("Hash value 1", "UCI_Chess960 value true")
def after(pos, moves):
    out = ask(judge, f"position {pos} {'' if ' moves ' in pos else 'moves '}{' '.join(moves)}\ngo perft 1\nisready", "readyok")
    return None if any("illegal" in l for l in out) else [l.split(":")[0] for l in out if ": " in l and "Nodes" not in l]
MATES = [l.strip()[4:] for l in open("books/chess960.txt") if l.startswith("960 ")][:6] + ["6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", "r2qkb1r/pp2nppp/3p4/2pNN1B1/2BnP3/3P4/PPP2PPP/R2bK2R w KQkq - 1 1", "8/8/8/8/8/3k4/3q4/5K2 b - - 0 1", "7k/8/8/8/8/8/R7/1R4K1 w - - 0 1", "8/8/8/3k4/8/8/4Q3/4K3 w - - 0 1", "k7/8/8/8/8/8/1p6/K1n5 w - - 0 1", "8/8/8/8/3k4/8/2Q1R3/4K3 w - - 96 90", "r1b1k2r/ppppqppp/8/4P3/2Pp4/5P2/PP2N1PP/R1BQKB1R b KQkq - 0 1"]
for i in range(n):
    opts = ["Hash value 8", "UCI_Chess960 value true", f"EvalFile value {net}", f"Threads value {[1, 1, 3][i % 3]}", f"MultiPV value {[1, 3][i % 2]}"]
    p = start(*opts)
    for j in range(8):
        if j % 2: pos = "fen " + rng.choice(MATES)
        else:
            ms = []
            for _ in range(rng.randint(0, 160)):
                l = after("startpos", ms)
                if not l: break
                ms.append(rng.choice(l))
            pos = "startpos moves " + " ".join(ms)
        legal = after(pos, [])
        out = ask(p, f"position {pos}\ngo nodes {rng.choice([3000, 30000, 100000])}", "bestmove")
        best = out[-1].split()
        if (best[1] not in legal) if legal else best[1] != "0000": bad["bestmove"] += 1; print("BAD best", best, pos[:300])
        if len(best) > 3 and best[3] not in (after(pos, [best[1]]) or []): bad["ponder"] += 1; print("BAD ponder", best, pos[:300])
        for l in out:
            if not l.startswith("info depth"): continue
            w = l.split(); pv = w[w.index("pv") + 1:]; end = after(pos, pv); kind, v = w[w.index("score") + 1], int(w[w.index("score") + 2]); seen["lines"] += 1
            if end is None: bad["illegal line"] += 1; print("BAD line", l, "|", pos[:300])
            elif not pv: bad["empty line"] += 1; print("EMPTY", l, pos[:200])
            if kind == "mate":
                seen["mates"] += 1; want = 2 * v - 1 if v > 0 else -2 * v
                if len(pv) > want: bad["mate line too long"] += 1; print("LONG", l, "|", pos[:200])
                elif len(pv) == want and end: bad["mate that is none"] += 1; print("NO MATE", l, "|", pos[:200])
                elif len(pv) < want: seen["mate lines cut short"] += 1
            elif abs(v) > 31000: bad["score"] += 1; print("SCORE", l)
    p.stdin.write("quit\n")
print(dict(seen), "FAULTS", dict(bad))
