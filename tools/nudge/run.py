"""Nudges v5's hand-written search rules in rounds of 10 games and keeps what wins.

Every round moves all dials up or down at random and plays that set against its exact
opposite, so each game counts for every rule. After STAGE rounds the dials move towards what won, and
the new set plays CHECK pairs against the old one. It is kept only if it scores better.
Everything is in this folder; run it again to go on where it stopped. A file STOP ends it.

  python3 run.py NETWORK            runs
  python3 run.py --report           prints the table
  python3 run.py --test             checks the arithmetic on made-up games
"""
import json, math, os, random, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
# One core at home by default; more on a rented machine, for example
# THREADS=32 STAGE=1000 CHUNK=250 CHECK=500 LAST=6 PROOF=1000
env = lambda name, default: int(os.environ.get(name, default))
NODES, STAGE, CHUNK = env("NODES", 20000), env("STAGE", 300), env("CHUNK", 10)
CHECK, LAST, THREADS, PROOF = env("CHECK", 150), env("LAST", 12), env("THREADS", 1), env("PROOF", 0)
# With 18 rules, chance alone puts five or six beyond one error in every stage and about one beyond
# two. The first rented run moved seven dials at one error, and the new set scored -8.7 +- 20.
SURE = float(os.environ.get("SURE", 2.5))
SEED = env("SEED", 0)  # another number on each machine, so that no two play the same games
UNTIL = env("UNTIL", 0)  # seconds since 1970: no more learning after this, only the proof
late = lambda: UNTIL and time.time() > UNTIL
RULES = ["far above, 1-3 plies", "far above, 4+ plies", "far below", "passing, how much",
         "passing almost held", "capture clears by far", "shallow old result", "nothing happened",
         "move count, 1-3 plies", "move count, 4+ plies", "hopeless, 1-3 plies", "hopeless, 4+ plies",
         "bad history", "loses material", "room for doubt", "only good move",
         "late moves, 3-6 plies", "late moves, 7+ plies"]
at = lambda name: os.path.join(HERE, name)


def rounds(stage):
    try:
        rows = [list(map(float, l.split())) for l in open(at(f"stage{stage}.txt"))]
    except FileNotFoundError:
        return []
    return [r for r in rows if len(r) == 3 + len(RULES)]


def effects(rows):
    """For each rule: Elo of up against down, its standard error, and the depth gained."""
    n = len(rows)
    if n < 10:
        return [(0.0, 999.0, 0.0)] * len(RULES)
    elo = 1600 / math.log(10) / 10  # near equality, per round point over 5
    out = []
    for i in range(len(RULES)):
        x = [(r[0] - 5) * r[3 + i] for r in rows]
        m = sum(x) / n
        sd = math.sqrt(sum((v - m) ** 2 for v in x) / (n - 1))
        out.append((elo * m, elo * sd / math.sqrt(n), sum((r[1] - r[2]) * r[3 + i] for r in rows) / n))
    return out


def move(middle, found):
    """Towards the winner, further the surer it is; nothing below SURE standard errors."""
    new = []
    for d, (e, s, _) in zip(middle, found):
        z = e / s
        step = max(-0.75, min(0.75, 0.25 * z)) if abs(z) >= SURE else 0.0
        new.append(round(max(-2.0, min(2.0, d + step)), 3))
    return new


def load():
    try:
        return json.load(open(at("state.json")))
    except FileNotFoundError:
        return {"stage": 1, "middle": [0.0] * len(RULES), "history": []}


def save(s):
    json.dump(s, open(at("state.tmp"), "w"), indent=1)
    os.replace(at("state.tmp"), at("state.json"))


def report(s):
    rows = rounds(s["stage"])
    t = [f"Stage {s['stage']}: {len(rows)} of {STAGE} rounds, {10 * len(rows)} games\n",
         f"{'rule':24}{'dial':>6}{'more cutting, Elo':>20}{'depth':>8}  reading"]
    for name, d, (e, se, dep) in zip(RULES, s["middle"], effects(rows)):
        word = "cut more" if e > 1.96 * se else "cut less" if e < -1.96 * se else "not clear yet"
        t.append(f"{name:24}{d:6.2f}{e:+10.1f} ± {1.96 * se:5.1f}  {dep:+8.2f}  {word}")
    t += [""] + [f"Stage {h['stage']}: new dials against old {h['elo']:+.1f} ± {h['err']:.1f}, "
                 f"{h['score']}: {'kept' if h['kept'] else 'taken back'}" for h in s["history"]]
    return "\n".join(t) + "\n"


def engine(name, dials):
    with open(at(name), "w") as f:
        f.write(f"#!/bin/sh\nDIALS='{' '.join(map(str, dials))}' exec nice '{at('engine')}'\n")
    os.chmod(at(name), 0o755)
    return at(name)


def match(new, old, net, pairs, book, seed, log):
    a, b = engine("new.sh", new), engine("old.sh", old)
    o = f"EvalFile={net},Hash=32"
    r = subprocess.run(["nice", at("engine"), "versus", "--a", a, "--b", b, "--a-options", o, "--b-options", o,
                        "--nodes", str(NODES), "--pairs", str(pairs), "--threads", str(THREADS), "--elo0", "-400",
                        "--elo1", "-399.9", "--book", at(book), "--seed", str(seed)],
                       capture_output=True, text=True)
    open(at(log), "w").write(r.stdout + r.stderr[-400:])
    w = re.search(r"wins (\d+) draws (\d+) losses (\d+)", r.stdout)
    e = re.search(r"elo (-?[\d.]+) \+/- ([\d.]+)", r.stdout)
    return f"+{w[1]} ={w[2]} -{w[3]}", float(e[1]), float(e[2])


def main(net):
    s = load()
    while s["stage"] <= LAST and not late():
        out = at(f"stage{s['stage']}.txt")
        while (done := len(rounds(s["stage"]))) < STAGE:
            if os.path.exists(at("STOP")):
                return
            if late():
                break
            subprocess.run(["nice", at("engine"), "nudge-rules", "--net", net, "--book", at("varied.txt"),
                            "--nodes", str(NODES), "--threads", str(THREADS),
                            "--games", str(10 * min(CHUNK, STAGE - done)),
                            "--seed", str(SEED + s["stage"] * 10000 + done), "--dials", " ".join(map(str, s["middle"])),
                            "--out", out], check=True)
            open(at("REPORT.txt"), "w").write(report(s))
        if late():
            break
        new = move(s["middle"], effects(rounds(s["stage"])))
        if os.path.exists(at("STOP")):
            return
        if new != s["middle"]:
            open(at(f"report{s['stage']}.txt"), "w").write(report(s))
            score, elo, err = match(new, s["middle"], net, CHECK, "varied.txt", 5000 + 400 * s["stage"],
                                    f"check{s['stage']}.txt")
            kept = elo > 0
            s["history"].append(dict(stage=s["stage"], old=s["middle"], new=new, score=score, elo=elo, err=err, kept=kept))
            if kept:
                s["middle"] = new
        s["stage"] += 1
        save(s)
        open(at("REPORT.txt"), "w").write(report(s))

    if PROOF and "proof" not in s and any(s["middle"]):
        # The pass mark: the final dials against the untouched search, on openings nothing was tuned on.
        s["proof"] = match(s["middle"], [0.0] * len(RULES), net, PROOF, "fresh.txt", 1, "proof.txt")
        save(s)


def test():
    """Made-up games where two rules matter: the table must find them, near their true size."""
    random.seed(1)
    true = [0.0] * len(RULES)
    true[3], true[9] = 20.0, -30.0
    rows = []
    for _ in range(1500):
        way = [random.choice((-1, 1)) for _ in RULES]
        p = 1 / (1 + 10 ** (-sum(t * w for t, w in zip(true, way)) / 400))
        rows.append([sum(random.choices((0, .5, 1), (max(0, 1 - p - .2), .4, p - .2))[0] for _ in range(10)), 10, 10] + way)
    f = effects(rows)
    print([(round(e, 1), round(1.96 * s, 1)) for e, s, _ in f])
    assert abs(f[3][0] - 20) < 2.5 * f[3][1] and abs(f[9][0] + 30) < 2.5 * f[9][1]
    assert sum(abs(e) > 2.6 * s for i, (e, s, _) in enumerate(f) if i not in (3, 9)) <= 1
    m = move([0.0] * len(RULES), f)
    assert m[3] > 0 and m[9] < 0
    print("ok")


if __name__ == "__main__":
    a = sys.argv[1]
    test() if a == "--test" else print(report(load())) if a == "--report" else main(a)
