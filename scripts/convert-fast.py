#!/usr/bin/env python3
"""Turn the monthly files into training shards on every processor allowed, then mark the data
ready for train-three.sh. A binpack is a row of independent blocks, so each file is cut
between blocks into pieces that are converted side by side.

    convert-fast.py WORK WORKERS MONTH...      (files arrive through fetch-fast.py)
"""
import concurrent.futures as cf, glob, os, struct, subprocess, sys, threading, time

W, workers, months = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
SD, BT = f"{W}/Stardust/target/release/stardust", f"{W}/Stardust/tools/binpack-text/target/release/binpack-text"
KEEP, SCALE, PIECE = os.environ.get("KEEP", "6"), os.environ.get("SCALE", "1000"), 250 << 20
say = lambda *a: print(time.strftime("%T"), *a, flush=True)
lock, left, failed = threading.Lock(), {}, []


def cuts(path):
    """Byte ranges of whole blocks, each about PIECE long."""
    size, at, start, out = os.path.getsize(path), 0, 0, []
    with open(path, "rb") as f:
        while at < size:
            f.seek(at)
            head = f.read(8)
            if head[:4] != b"BINP":
                sys.exit(f"{path}: no block at {at}")
            at += 8 + struct.unpack("<I", head[4:])[0]
            if at - start >= PIECE or at >= size:
                out.append((start, min(at, size)))
                start = at
    return out


def convert(path, month, k, start, end, seed):
    piece = f"{W}/raw/{month}-{k:03d}.binpack"
    with open(path, "rb") as f, open(piece, "wb") as g:
        f.seek(start)
        while start < end:
            b = f.read(min(1 << 24, end - start))
            g.write(b)
            start += len(b)
    # Shards appear only when complete.
    # One piece makes one shard: a splitter in between was slower than everything else together.
    out = f"{W}/shards/{month}-{k:03d}"
    line = (f"set -o pipefail; '{BT}' '{piece}' --keep {KEEP} --scale {SCALE} --seed {seed} 2>>'{W}/logs/bt-{month}.txt' | "
            f"'{SD}' convert --data - --out '{out}.tmp' >/dev/null && mv '{out}.tmp' '{out}.bin'")
    ok = subprocess.run(["bash", "-c", line]).returncode == 0
    os.remove(piece)
    with lock:
        if not ok:
            failed.append((month, k))
            say("FAILED", month, k)
        left[path] -= 1
        if not left[path]:
            os.remove(path)
            say(f"{month} converted; {len(glob.glob(W + '/shards/*.bin'))} shards")


seed, begun = 1, time.time()
with cf.ThreadPoolExecutor(workers) as pool:
    waiting = list(months)
    while waiting:
        for m in list(waiting):
            path = f"{W}/raw/test80-2024-{m}-2tb7p.min-v2.v6.relabel-BT4-tf13tune-histfix.binpack"
            if os.path.exists(path):
                waiting.remove(m)
                ranges = cuts(path)
                left[path] = len(ranges)
                say(f"{m}: {len(ranges)} pieces")
                for k, (a, b) in enumerate(ranges):
                    pool.submit(convert, path, m, k, a, b, seed := seed + 1)
        time.sleep(3)
shards = glob.glob(W + "/shards/*.bin")
total = sum(map(os.path.getsize, shards)) // 32
say(f"{len(shards)} shards, {total:,} positions in {(time.time() - begun) / 60:.0f} minutes, {len(failed)} pieces failed")
if len(failed) > 3 or total < 1_500_000_000:
    sys.exit("too little data")
open(W + "/data-ready", "w").close()
