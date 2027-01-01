"""Tunes the settings of src/knobs.rs together, by games of the engine against itself (SPSA).

    spsa.py ENGINE NET PARAMS HOURS SEED OUT [NODES] [THREADS]

Every step moves all settings at once, each up or down at random by its step size, plays one opening with both
colours between the two sides, and moves the settings a little towards the winner. PARAMS has a line for each:
name start low high step. OUT gets the settings now and then: the mean of the last third is what to use, since
single values wander. NODES positions a move, no clock, so other work on the machine does not matter.
"""
import os, random, re, subprocess, sys, threading, time

engine, net, params, hours, seed, out = sys.argv[1:7]
nodes, threads = (sys.argv[7:] + ["25000", str(os.cpu_count())][len(sys.argv) - 7:])[:2]
P = [l.split() for l in open(params) if l.strip() and not l.startswith("#")]
names = [p[0] for p in P]
start, low, high, step = ([float(p[i]) for p in P] for i in (1, 2, 3, 4))
theta, lock, rng = list(start), threading.Lock(), random.Random(int(seed))
end, begin = time.time() + 3600 * float(hours), time.time()
done, score, trail, errors = 0, [0, 0, 0], [], []
RATE = 0.02  # of a step, for each game won more than lost; falls to a quarter by the end


def spec(t):
    knobs = ";".join(f"{n}:{v:.5g}" for n, v in zip(names, t))
    return f"Threads=1,Hash=16,EvalFile={net},Knobs={knobs}"


def work(k):
    global done
    while time.time() < end and len(errors) < 20:
        with lock:
            flip = [rng.choice((-1, 1)) for _ in names]
            base, opening = list(theta), rng.randrange(1 << 20)
        side = lambda s: [min(h, max(l, t + s * f * c)) for t, f, c, l, h in zip(base, flip, step, low, high)]
        r = subprocess.run([engine, "versus", "--a", engine, "--a-options", spec(side(1)), "--b", engine, "--b-options", spec(side(-1)),
                            "--threads", "1", "--nodes", nodes, "--pairs", "1", "--seed", str(opening), "--book", BOOK,
                            "--elo0", "0", "--elo1", "0.01"], capture_output=True, text=True)
        m = re.search(r"wins (\d+) draws (\d+) losses (\d+)", r.stdout)
        if not m:
            errors.append((r.stdout + r.stderr)[-400:])
            print("no result:", errors[-1], flush=True)
            continue
        w, d, l = map(int, m.groups())
        with lock:
            rate = RATE * (1 - 0.75 * (time.time() - begin) / (3600 * float(hours)))
            for i in range(len(names)):
                theta[i] = min(high[i], max(low[i], theta[i] + rate * (w - l) * flip[i] * step[i]))
            done += 1
            for i, x in enumerate((w, d, l)):
                score[i] += x
            trail.append(list(theta))
            if done % 100 == 0:
                save()


def save():
    last = trail[-max(1, len(trail) // 3):]
    mean = [sum(t[i] for t in last) / len(last) for i in range(len(names))]
    text = f"# {done} pairs, {(time.time() - begin) / 3600:.2f} h, plus side +{score[0]} ={score[1]} -{score[2]}\n"
    text += "".join(f"{n} {m:.5g}  # from {s:g}, now {t:.5g}, moved {(m - s) / c:+.2f} steps\n"
                    for n, m, s, t, c in zip(names, mean, start, theta, step))
    open(out, "w").write(text)
    print(text.split("\n")[0], " ".join(f"{n}:{m:.4g}" for n, m in zip(names, mean)), flush=True)


BOOK = os.environ.get("BOOK", "books/varied.txt")
crew = [threading.Thread(target=work, args=(k,)) for k in range(int(threads))]
[t.start() for t in crew]
[t.join() for t in crew]
if trail:
    save()
sys.exit(len(errors) >= 20)
