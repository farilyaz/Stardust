#!/usr/bin/env python3
"""Download the monthly files over many connections, for a rented machine whose single
connections are slow. Run beside nova-overnight.sh: a finished, checksum-tested file is put
where its `fetch` looks, and its own slower download of that file is ended.

    fetch-fast.py RAW_DIR [MONTH...]
"""
import concurrent.futures as cf, hashlib, os, shutil, subprocess, sys, threading, time, urllib.error, urllib.request

RAW, months = sys.argv[1], sys.argv[2:] or ["01-jan", "02-feb", "03-mar", "04-apr", "05-may", "06-jun"]
BASE = "https://huggingface.co/datasets/xushawn/test80-bt4-relabel/resolve/main/"
CHUNK, WORKERS, KEEP_FREE = 64 << 20, 32, 25 << 30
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


links, lock = {}, threading.Lock()


def link(name, stale=None):
    """The file's direct address, asked for once: Hugging Face allows 3,000 such questions in 5 minutes."""
    with lock:
        while links.get(name) in (None, stale):
            try:
                urllib.request.build_opener(Stay).open(urllib.request.Request(BASE + name, method="HEAD"), timeout=30)
            except urllib.error.HTTPError as e:
                if e.headers["Location"]:
                    links[name] = e.headers["Location"]
                    break
            except Exception:
                pass
            time.sleep(5)
        return links[name]


def piece(fd, name, start, end):
    at, empty = start, 0  # tries in a row that brought nothing
    while at < end:
        before, url = at, link(name)
        try:
            q = urllib.request.Request(url, headers={"Range": f"bytes={at}-{end - 1}"})
            with urllib.request.urlopen(q, timeout=20) as r:
                if r.status != 206:
                    raise OSError(f"status {r.status}")
                begun = time.time()
                while at < end:
                    b = r.read(min(1 << 20, end - at))
                    if not b:
                        raise OSError("ended early")
                    os.pwrite(fd, b, at)
                    at += len(b)
                    # A crawling connection is dropped: the next one is usually faster.
                    if time.time() - begun > 20 and (at - before) / (time.time() - begun) < 250_000:
                        raise OSError("too slow")
        except urllib.error.HTTPError as e:
            if e.code in (400, 401, 403, 410):  # the address has run out
                link(name, stale=url)
        except Exception:
            pass
        empty = 0 if at > before else empty + 1
        if empty >= 60:
            raise RuntimeError(f"{name}: gave up at {at}")
        if empty:
            time.sleep(min(empty, 10))


def missing(fd, size):
    """Parts of the file never written, so that an ended download goes on where it was."""
    at = 0
    while at < size:
        hole = os.lseek(fd, at, os.SEEK_HOLE)
        if hole >= size:
            return
        try:
            at = os.lseek(fd, hole, os.SEEK_DATA)
        except OSError:
            at = size
        first = max(0, hole - 4096)
        yield from ((a, min(a + CHUNK, at)) for a in range(first, at, CHUNK))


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
    if not os.path.getsize(mine) and os.path.exists(slow):  # its beginning is already here
        with open(slow, "rb") as f:
            at = 0
            while b := f.read(1 << 24):
                os.pwrite(fd, b, at)
                at += len(b)
    os.ftruncate(fd, size)
    todo = list(missing(fd, size))
    need = sum(b - a for a, b in todo)
    say(f"{m}: {size / 1e9:.1f} GB, {need / 1e9:.1f} to get")
    with cf.ThreadPoolExecutor(WORKERS) as pool:
        for j in [pool.submit(piece, fd, name, a, b) for a, b in todo]:
            j.result()
    os.close(fd)
    with open(mine, "rb") as f:
        good = hashlib.file_digest(f, "sha256").hexdigest() == sha and os.path.getsize(mine) == size
    say(f"{m}: {need / 1e6 / (time.time() - begun):.0f} MB/s, checksum {'right' if good else 'WRONG'}")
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
