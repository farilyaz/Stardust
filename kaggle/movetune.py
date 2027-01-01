"""Tunes search settings by picked moves (tools/regret_tune.py on `search-lab`).

    movetune.py PARAMS REF COUNT NODES JUDGE_NODES SEED HOURS     # run by `launch.py movetune`

Then compares the tuned settings with the starting ones on positions the tuning
never used (the last fifth of the list).
"""
import os, subprocess, sys

params, ref, count, nodes, judge, seed, hours = sys.argv[1:]
sh = lambda c: subprocess.run(c, shell=True, check=True)
sh("git clone -q https://github.com/farilyaz/Stardust sd")
sh(f"cd sd && git checkout -q {ref} && RUSTFLAGS='-C target-cpu=native' cargo build --release -q --bin stardust")
engine, out, cores = "sd/target/release/stardust", "/kaggle/working", os.cpu_count()
sh(f"python3 sd/tools/regret.py positions {engine} --book sd/books/fair.txt --count {count} --seed {seed} --threads {cores} --out {out}/pos.txt")
start = {l.split()[0]: l.split()[1] for l in open(params) if l.split("#")[0].strip()}
sh(f"python3 -u sd/tools/regret_tune.py {engine} {engine} {out}/pos.txt {params} --dir {out}/lab --hours {float(hours) * 0.85}"
   f" --nodes {nodes} --judge-nodes {judge} --threads {cores} --seed {seed} --out {out}/tuned.txt")
sh(f"tail -n {int(count) // 5} {out}/pos.txt > {out}/fresh.txt")
tuned = open(f"{out}/tuned.txt").read().strip()
for name, knobs in (("start", ";".join(f"{k}:{v}" for k, v in start.items())), ("tuned", tuned)):
    sh(f"python3 sd/tools/regret.py pick {name} '{engine},Knobs={knobs}' {out}/fresh.txt --nodes {nodes} --threads {cores} --dir {out}/fresh")
sh(f"python3 sd/tools/regret.py judge {engine} {out}/fresh.txt --nodes {judge} --threads {cores} --dir {out}/fresh")
sh(f"python3 sd/tools/regret.py report {out}/fresh.txt start --dir {out}/fresh | tee {out}/report.txt")
