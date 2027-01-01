"""An answer before stop/ponderhit breaks the protocol. Then: tablebase wins with ponder on and with nodes only."""
import subprocess, sys, time, select
eng, net, T = sys.argv[1:4]
def start(tab):
    p = subprocess.Popen([eng], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    for o in [f"EvalFile value {net}", "Hash value 16"] + ([f"SyzygyPath value {T}"] if tab else []): p.stdin.write(f"setoption name {o}\n")
    p.stdin.write("isready\n"); [None for l in iter(p.stdout.readline, "readyok\n")]; return p
def until(p, end="bestmove"):
    for l in p.stdout:
        if l.startswith(end): return l.split()
P = {"mate in 1": "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", "mated": "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", "one move": "7k/8/8/8/8/8/5q2/7K w - - 0 1", "KRk": "8/8/8/3k4/8/8/4R3/4K3 w - - 0 1", "drawn": "8/8/8/3k4/8/8/8/4K3 w - - 0 1"}
for tab in (False, True):
    p = start(tab)
    for name, fen in P.items():
        for go in ("go infinite", "go ponder wtime 1000 btime 1000", "go ponder movetime 50"):
            p.stdin.write(f"position fen {fen}\n{go}\n"); early = False; end = time.time() + 0.7
            while time.time() < end:
                if select.select([p.stdout], [], [], 0.05)[0]:
                    if p.stdout.buffer.raw and p.stdout.readline().startswith("bestmove"): early = True; break
            if early: print("EARLY", "tables" if tab else "none", name, "|", go)
            else:
                t = time.time(); p.stdin.write("ponderhit\n" if "ponder" in go else "stop\n"); b = until(p)
                if time.time() - t > 0.7: print("SLOW", name, go, round(time.time() - t, 2))
    p.kill()
# wins with tables: how many moves, per way of thinking
K = ["8/8/8/3k4/8/8/4R3/4K3 w - - 0 1", "8/8/8/8/4k3/8/1Q6/K6r w - - 0 1", "8/8/4k3/8/3BN3/8/8/4K3 w - - 0 1", "4k3/8/4K3/4P3/8/8/8/8 w - - 0 1", "6k1/8/8/8/3BB3/8/8/K5n1 w - - 0 1"]
for go in ("clock", "ponder", "nodes 5000", "depth 8"):
    a, d = start(True), start(True); out = []
    for f in K:
        m = []
        for ply in range(200):
            p = a if ply % 2 == 0 else d; p.stdin.write(f"position fen {f} moves {' '.join(m)}\n")
            if p is d or go == "clock": p.stdin.write("go movetime 10\n")
            elif go == "ponder": p.stdin.write("go ponder wtime 2000 btime 2000 winc 20\n"); time.sleep(0.02); p.stdin.write("ponderhit\n")
            else: p.stdin.write(f"go {go}\n")
            b = until(p)[1]
            if b == "0000": break
            m.append(b)
        out.append(len(m) if b == "0000" and len(m) % 2 else "NOT WON")
    print(go, out); a.kill(); d.kill()
