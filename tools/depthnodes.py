import subprocess, sys
eng, depth, fens = sys.argv[1], int(sys.argv[2]), [l.strip() for l in open(sys.argv[3]) if l.strip()]
marks = [10, 14, 18, depth]
p = subprocess.Popen([eng], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
def send(s): p.stdin.write(s + "\n"); p.stdin.flush()
send("uci"); send("setoption name Threads value 1"); send("setoption name Hash value 64"); send("isready")
while "readyok" not in p.stdout.readline(): pass
tot = {m: 0 for m in marks}
for fen in fens:
    send("ucinewgame"); send("position fen " + fen); send(f"go depth {depth}")
    n = {}
    while True:
        l = p.stdout.readline().split()
        if l and l[0] == "bestmove": break
        if "depth" in l and "nodes" in l and "upperbound" not in l and "lowerbound" not in l:
            n[int(l[l.index("depth") + 1])] = int(l[l.index("nodes") + 1])
    row = [n.get(m, 0) for m in marks]
    for m, v in zip(marks, row): tot[m] += v
    print(" ".join(f"{v:>10}" for v in row), flush=True)
print("total", " ".join(f"d{m}={tot[m]}" for m in marks))
send("quit")
