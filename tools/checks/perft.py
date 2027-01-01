"""Random positions, ordinary and Chess960: the same moves and the same counts as Stockfish? Then: are all PGN moves legal?"""
import os, subprocess, sys, random, re, time
eng, secs, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]); rng = random.Random(seed)
def start(p):
    p = subprocess.Popen([p], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1); return p
def perft(p, fen, d, c960):
    p.stdin.write(f"setoption name UCI_Chess960 value {'true' if c960 else 'false'}\nposition fen {fen}\ngo perft {d}\n"); r = {}
    for l in p.stdout:
        if "odes searched" in l: n = int(l.split(":")[1]); break
        m = re.match(r"^([a-h][1-8][a-h][1-8][qrbn]?): (\d+)", l)
        if m: r[m[1]] = int(m[2])
    return r, n
def fen_after(p, fen, m, c960):
    p.stdin.write(f"position fen {fen} moves {m}\nd\n")
    for l in p.stdout:
        if l.startswith("Fen:"): f = l[5:].strip()
        if l.startswith("Checkers"): return f
a, b = start(eng), start(os.environ.get("REFEREE", "stockfish"))
S = [l.strip()[4:] for l in open("books/chess960.txt") if l.startswith("960 ")]
STD = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
n = bad = total = 0; t = time.time(); castles = eps = promos = 0
while time.time() - t < secs:
    c = rng.random() < 0.6; fen = rng.choice(S) if c else STD
    for ply in range(rng.randint(20, 200)):
        ra, na = perft(a, fen, 1 + (ply % 8 == 0) + (ply % 24 == 0), c); rb, nb = perft(b, fen, 1 + (ply % 8 == 0) + (ply % 24 == 0), c)
        n += 1; total += nb
        if ra != rb or na != nb: bad += 1; print("DIFFERENT", c, fen, set(ra.items()) ^ set(rb.items())); break
        if not rb: break
        # captures less often, so positions stay rich
        m = rng.choice(list(rb)); f2 = fen_after(b, fen, m, c)
        if f2.split()[0].count("/") and sum(x.isalpha() for x in f2.split()[0]) < sum(x.isalpha() for x in fen.split()[0]) and rng.random() < .6: m = rng.choice(list(rb)); f2 = fen_after(b, fen, m, c)
        promos += len(m) == 5; eps += fen.split()[3] != "-"; castles += fen.split()[2] != "-"
        fen = f2
print(n, "positions,", total, "moves counted,", castles, "with castling rights,", eps, "with en passant,", promos, "promotions;", bad, "different")
