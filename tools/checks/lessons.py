"""lessons.py NETWORK LESSONS.bin: does the trainer correct a network only on the wrong side of a limit? Needs torch."""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "kaggle"))
import train_gpu as T

path, file = sys.argv[1:3]
T.NOVA, T.NOVA_L2, T.LESSONS = True, open(path, "rb").read(17)[16], True
T.big()
d = np.fromfile(file, np.uint8).reshape(-1, 32)
rec = torch.from_numpy(d[np.random.default_rng(1).permutation(len(d))[:600]].copy())
net, kings = T.Nova(1024, list(range(32))), torch.arange(32)
T.load_big(net, path)
with torch.no_grad():
    *parts, score, _ = T.decode(rec, kings, net.rows)
    x, _ = net(*parts, T.rows_of(rec, kings, True, False))
kind = rec[:, 29]
fine = (kind == 1) & (x >= score) | (kind == 2) & (x <= score)
print(f"{len(rec)} lessons, {100 * fine.float().mean():.0f}% already on the right side; {(kind == 0).sum()} exact")


def pull(part):
    net.zero_grad()
    T.loss_of(net, part, kings, train=True).backward()
    return net.w4.grad[:, 0].abs().sum().item(), net.w4.grad[:, 1].abs().sum().item()


a, b = pull(rec[fine]), pull(rec[~fine])
print(f"pull on the score head: {a[0]:.3g} where fine, {b[0]:.3g} where wrong; on the error head {a[1]:.3g} and {b[1]:.3g}")
assert a == (0.0, 0.0) and b[0] > 0 and b[1] > 0
at = (~fine & (kind > 0)).nonzero()[:200, 0]
way = []
for i in at[:40]:
    net.zero_grad()
    T.loss_of(net, rec[i : i + 1], kings, train=True).backward()
    way.append((net.b4.grad[:, 0].sum() < 0).item() == (kind[i] == 1).item())  # "at least" must push the score up
print(f"{sum(way)} of {len(way)} wrong ones pushed the right way")
assert all(way)
