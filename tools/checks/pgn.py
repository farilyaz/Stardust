"""pgn.py GAMES.pgn...: is every move legal and unambiguous, and does every result fit its last position?"""
import os, re, sys, subprocess, collections
p = subprocess.Popen([os.environ.get("REFEREE", "stockfish")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
def ask(fen, ms):
    p.stdin.write(f"position fen {fen} moves {' '.join(ms)}\nd\ngo perft 1\n"); L = []
    for l in p.stdout:
        if l.startswith("Fen:"): f = l[5:].strip()
        if l.startswith("Checkers"): ch = bool(l.split(":")[1].strip())
        m = re.match(r"^([a-h][1-8][a-h][1-8][qrbn]?): ", l)
        if m: L.append(m[1])
        if "odes searched" in l: return f, ch, L
def grid(fen):
    g = {}
    for r, row in enumerate(fen.split()[0].split("/")):
        f = 0
        for c in row:
            if c.isdigit(): f += int(c)
            else: g["abcdefgh"[f] + str(8 - r)] = c; f += 1
    return g
res = collections.Counter()
for path in sys.argv[1:]:
    for game in open(path).read().split("[Event ")[1:]:
        tag = dict(re.findall(r'^\[(\w+) "(.*)"\]', game, re.M)); fen = tag.get("FEN", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        text = re.sub(r"\{[^}]*\}", " ", game.split("\n\n")[1]); ms = []; seen = collections.Counter(); ok = True
        num, black = int(fen.split()[5]), fen.split()[1] == "b"; first = text.split()[0]
        if first != (f"{num}..." if black else f"{num}."): res["wrong first number"] += 1
        for w in text.split():
            if re.match(r"^\d+\.", w): continue
            f, ch, L = ask(fen, ms); seen[" ".join(f.split()[:4])] += 1
            if w in ("1-0", "0-1", "1/2-1/2", "*"):
                if w != tag["Result"]: res["result differs"] += 1
                T = tag["Termination"]; res["games " + T] += 1
                if T == "checkmate" and not (not L and ch): res["no mate"] += 1
                if T == "stalemate" and not (not L and not ch): res["no stalemate"] += 1
                if T == "repetition" and seen[" ".join(f.split()[:4])] < 3: res["no threefold"] += 1; print("no threefold", path, f, seen[" ".join(f.split()[:4])])
                if T == "material" and sum(c.isalpha() for c in f.split()[0]) > 3: res["material?"] += 1; print("material?", f)
                if not L and T not in ("checkmate", "stalemate"): res["unnoticed end"] += 1
                break
            g = grid(f); s = w.rstrip("+#"); castle = s.startswith("O-O"); c = []
            for u in L:
                pc = g[u[:2]].upper()
                if castle:
                    if pc == "K" and abs(ord(u[0]) - ord(u[2])) == 2 and (u[2] == "g") == (s == "O-O"): c.append(u)
                    continue
                m = re.match(r"^([KQRBN]?)([a-h]?)([1-8]?)(x?)([a-h][1-8])(?:=([QRBN]))?$", s)
                if pc == (m[1] or "P") and u[2:4] == m[5] and m[2] in ("", u[0]) and m[3] in ("", u[1]) and (u[4:] or "") == (m[6] or "").lower(): c.append(u)
            if len(c) != 1: res["bad move"] += 1; print("BAD", path, w, c, f); break
            ms.append(c[0]); _, ch2, L2 = ask(fen, ms); res["moves"] += 1
            if w.endswith("#") != (ch2 and not L2) or w.endswith("+") != (ch2 and bool(L2)): res["wrong check sign"] += 1
print(dict(res))
