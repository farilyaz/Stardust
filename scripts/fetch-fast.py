#!/usr/bin/env python3
"""Download the monthly files over many connections, for a rented machine whose single
connections are slow. Run beside nova-overnight.sh: a finished, checksum-tested file is put
where its `fetch` looks, and its own slower download of that file is ended.

    fetch-fast.py RAW_DIR [MONTH...]
"""
import concurrent.futures as cf, hashlib, os, shutil, subprocess, sys, time, urllib.request

RAW, months = sys.argv[1], sys.argv[2:] or ["01-jan", "02-feb", "03-mar", "04-apr", "05-may", "06-jun"]
BASE = "https://huggingface.co/datasets/xushawn/test80-bt4-relabel/resolve/main/"
CHUNK, WORKERS, KEEP_FREE = 64 << 20, 16, 25 << 30
say = lambda *a: print(time.strftime("%T"), *a, flush=True)


class Stay(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a):
        return None


def facts(name):
    """Size and SHA-256, which Hugging Face gives in the answer before its redirect."""
    try:
        r = urllib.request.build_opener(Stay).open(urllib.request.Request(BASE + name, method="HEAD"), timeout=30)
    except urllib.error.HTTPError as e:
        r = e
    return int(r.headers["X-Linked-Size"]), r.headers["X-Linked-ETag"].strip('"')


def piece(fd, name, start, end):
    at = start
    for attempt in range(30):
        try:
            q = urllib.request.Request(BASE + name, headers={"Range": f"bytes={at}-{end - 1}"})
            with urllib.request.urlopen(q, timeout=20) as r:
                if r.status != 206:
                    raise OSError(f"status {r.status}")
                begun, first = time.time(), at
                while at < end:
                    b = r.read(min(1 << 20, end - at))
                    if not b:
                        raise OSError("ended early")
                    os.pwrite(fd, b, at)
                    at += len(b)
                    # A crawling connection is dropped: the next one is usually faster.
                    if time.time() - begun > 15 and (at - first) / (time.time() - begun) < 700_000:
                        raise OSError("too slow")
            return
        except Exception:
            time.sleep(min(attempt, 10) * 0.5)
    raise SystemExit(f"{name}: gave up at {at}")


for m in months:
    name = f"test80-2024-{m}-2tb7p.min-v2.v6.relabel-BT4-tf13tune-histfix.binpack"
    final, mine, slow = f"{RAW}/{name}", f"{RAW}/{name}.fast", f"{RAW}/{name}.part"
    if os.path.exists(final):
        continue
    size, sha = facts(name)
    while shutil.disk_usage(RAW).free < size + KEEP_FREE:
        time.sleep(20)
    begun = time.time()
    fd = os.open(mine, os.O_RDWR | os.O_CREAT, 0o644)
    have = 0
    if os.path.exists(slow):  # its beginning is already here
        have = max(0, os.path.getsize(slow) - (8 << 20)) // CHUNK * CHUNK
        with open(slow, "rb") as f:
            for at in range(0, have, 1 << 24):
                os.pwrite(fd, f.read(min(1 << 24, have - at)), at)
    say(f"{m}: {size / 1e9:.1f} GB, {have / 1e9:.1f} already here")
    with cf.ThreadPoolExecutor(WORKERS) as pool:
        for j in [pool.submit(piece, fd, name, s, min(s + CHUNK, size)) for s in range(have, size, CHUNK)]:
            j.result()
    os.close(fd)
    with open(mine, "rb") as f:
        good = hashlib.file_digest(f, "sha256").hexdigest() == sha and os.path.getsize(mine) == size
    say(f"{m}: {(size - have) / 1e6 / (time.time() - begun):.0f} MB/s, checksum {'right' if good else 'WRONG'}")
    if not good:
        os.remove(mine)
        continue
    if os.path.exists(final):
        os.remove(mine)
        continue
    os.replace(mine, final)
    subprocess.run(["pkill", "-f", f"curl.*{name}.part"])
    time.sleep(1)
    if os.path.exists(slow):
        os.remove(slow)
say("all files done")
