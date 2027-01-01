"""state.py TRAINING_STATE.pt NETWORK.nnue: is every number of a v5 network file the one in its training state?
Needs only numpy. The file must come from the same moment as the state (`last`, not `best`)."""
import zipfile, struct, numpy as np, sys
pt, net = sys.argv[1:3]
z = zipfile.ZipFile(pt); top = z.namelist()[0].split("/")[0]; raw = open(pt, "rb")
def arr(i, shape):
    info = z.getinfo(f"{top}/data/{i}"); assert info.compress_type == 0
    raw.seek(info.header_offset + 26); a, b = struct.unpack("<HH", raw.read(4))
    return np.memmap(pt, "<f4", "r", info.header_offset + 30 + a + b, shape)
r = lambda x, s: np.sign(x) * np.floor(np.abs(np.asarray(x, "f8") * s) + .5)
ft, factor, fb, rest = arr(0, (90113, 1024)), arr(1, (705, 1024)), arr(2, (1024,)), arr(3, (60098, 1024))
w2, head = arr(4, (32, 32, 1024)), [arr(i, s) for i, s in ((5, (32, 32)), (6, (32, 32, 64)), (7, (32, 32)), (8, (32, 2, 96)), (9, (32, 2)))]
f = np.memmap(net, "u1", "r"); at = 20
def take(t, n):
    global at; x = np.frombuffer(f, t, n, at); at += x.nbytes; return x
def show(name, a, b, unit=1):
    d = np.abs(a.astype("f8") - b); print(f"{name:10} {d.size:>11,} numbers, {np.count_nonzero(d):,} differ, at most by {d.max():g}")
print(net, bytes(f[:8]), struct.unpack("<II", f[8:16].tobytes()), list(f[16:20]))
show("biases", take("<i2", 1024), r(np.clip(fb, -1.98, 1.98), 255))
for name, t, scale, add in (("pieces", ft[:-1], 255 / 8, True), ("rest", rest, 255, False)):
    n = diff = 0; worst = 0; big = 0
    for i in range(0, len(t), 7040):
        x = np.asarray(t[i:i + 7040], "f4")
        if add: x = x + np.tile(factor[:704], (len(x) // 704, 1))
        big = max(big, np.abs(x).max() * scale); d = np.abs(take("i1", x.size).astype("f8") - r(x, scale).ravel()); n += d.size; diff += np.count_nonzero(d); worst = max(worst, d.max())
    print(f"{name:10} {n:>11,} numbers, {diff:,} differ, at most by {worst:g}; largest {big:.2f} of 127")
q = r(np.clip(w2, -1.98, 1.98), 64).reshape(32, 2, 16, 1024).transpose(0, 1, 3, 2)
show("layer 2", take("i1", w2.size), q.ravel()); print("           layer 2 at its limit of 1.98:", f"{(np.abs(w2) > 1.975).mean():.3%}")
for n, h in zip(("b2", "w3", "b3", "w4", "b4"), head): show(n, take("<f4", h.size), np.asarray(h).ravel())
print("whole file read:", at == len(f))
