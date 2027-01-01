"""Compares versions by the moves they pick, judged by a deep search (tools/regret.py).

    moves.py SPEC HOURS        # run by `launch.py moves`

SPEC: first line `POSITIONS PICK_NODES JUDGE_NODES SEED BASE`, then a line a version: `name commit [nodes=N] [Option=Value,...]`.
Versions are taken in order until the time left is needed for judging; the judge is `main` as it is on that day.
"""
import os, subprocess, sys, time

T0 = time.time()
sh = lambda c: subprocess.run(c, shell=True, check=True)
lines = [l.split() for l in open(sys.argv[1]) if l.strip()]
count, nodes, judge, seed, base = lines[0]
hours = float(sys.argv[2])
sh("git clone -q https://github.com/farilyaz/Stardust sd")
built = {}


def build(ref):
    if ref not in built:
        d = f"b{len(built)}"
        sh(f"cd sd && git worktree add -q --detach ../{d} $(git rev-parse -q --verify origin/{ref} || echo {ref})")
        sh(f'cd {d} && RUSTFLAGS="-C target-cpu=native" cargo build --release -q --bin stardust')
        built[ref] = f"{os.getcwd()}/{d}/target/release/stardust"
    return built[ref]


judge_engine, cores = build("main"), os.cpu_count()
tool = f"python3 {built['main'].split('/target')[0]}/tools/regret.py"
out = "/kaggle/working"
sh(f"{tool} positions {judge_engine} --book sd/books/fair.txt --count {count} --seed {seed} --threads {cores} --out {out}/pos.txt")
took, done = [], 0
for name, ref, *options in lines[1:]:
    # Judging takes about JUDGE/PICK times 0.12 versions' worth of picking for each version.
    ahead = (len(took) + 1) * 0.12 * int(judge) / int(nodes) * (sum(took) / len(took) if took else 0)
    if time.time() - T0 + ahead > hours * 3600:
        print(f"no time left for {name} and those after it", flush=True)
        break
    budget = next((o[6:] for o in options if o.startswith("nodes=")), nodes)
    engine = ",".join([build(ref), *(o for o in options if not o.startswith("nodes="))])
    t = time.time()
    sh(f"{tool} pick {name} '{engine}' {out}/pos.txt --nodes {budget} --threads {cores} --dir {out}/lab")
    took.append(time.time() - t)
sh(f"{tool} judge {judge_engine} {out}/pos.txt --nodes {judge} --threads {cores} --dir {out}/lab")
sh(f"{tool} report {out}/pos.txt {base} --dir {out}/lab | tee {out}/report.txt")
