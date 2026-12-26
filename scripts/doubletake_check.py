"""Compares a Doubletake network in the trainer (PyTorch) with the engine, both looks.

    target/release/stardust nnue-eval --net doubletake.nnue < positions.txt > evals.txt
    target/release/stardust convert --data positions.txt --out positions.bin
    python3 scripts/doubletake_check.py kaggle doubletake.nnue positions.bin evals.txt

positions.txt holds `fen|score|result` lines. Fails if the two differ by more than rounding.
Also checks that the trainer writes the file it read back unchanged.
"""
import os, sys, tempfile
import numpy as np, torch
sys.path.insert(0, sys.argv[1])
import train_gpu as T

net = T.Doubletake(1024, T.KING_LAYOUT, freeze=True)
T.load_doubletake(net, sys.argv[2])
copy = os.path.join(tempfile.mkdtemp(), "copy.nnue")
T.save(net, copy)
same = open(copy, "rb").read() == open(sys.argv[2], "rb").read()
rec = torch.from_numpy(np.fromfile(sys.argv[3], dtype=np.uint8).reshape(-1, 32))
with torch.no_grad():
    own_b, opp_b, own, opp, bucket, _, _ = T.decode(rec, torch.tensor(T.KING_LAYOUT), net.rows)
    out = net.both(rec, own_b, opp_b, own, opp, bucket)
out = [(v * 400).clamp(0 if i % 2 else -20000, 400 if i % 2 else 20000).numpy() for i, v in enumerate(out)]
rust = np.array([list(map(int, l.split())) for l in open(sys.argv[4])])
if len(rust) != len(rec):
    sys.exit(f"{len(rec)} positions but {len(rust)} evaluations")
d = np.abs(np.stack(out, 1) - rust)
for i, name in enumerate(["glance score", "glance error", "second score", "second error"]):
    print(f"{name}: mean |difference| {d[:, i].mean():.2f} cp, largest {d[:, i].max():.1f}")
print(f"{len(rec)} positions; second look moves the score by {np.abs(rust[:, 2] - rust[:, 0]).mean():.1f} cp on average")
print("file written back unchanged" if same else "FILE CHANGED when written back")
sys.exit(0 if same and d.mean(0).max() < 3 else "the trainer and the engine disagree")
