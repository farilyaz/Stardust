"""Compares Nova evaluations from the trainer (PyTorch) with the engine's, position by position.

    tools/binpack-text/target/release/binpack-text sample.binpack --keep 100 --limit 2000 | cut -d"|" -f1-3 > c.txt
    target/release/stardust convert --data c.txt --out c.bin
    target/release/stardust nnue-eval --net nova.nnue < c.txt > c.rust
    python3 scripts/nova_check.py kaggle nova.nnue c.bin c.rust
"""
import sys, numpy as np, torch
sys.path.insert(0, sys.argv[1])
import train_gpu as T
T.NOVA = True
net = T.Nova(1024, T.NOVA_KINGS, open(sys.argv[2], "rb").read(48)[47])
T.load_nova(net, sys.argv[2])
rec = torch.from_numpy(np.fromfile(sys.argv[3], dtype=np.uint8).reshape(-1, 32))
with torch.no_grad():
    own_b, opp_b, own, opp, bucket, _, _ = T.decode(rec, torch.tensor(T.NOVA_KINGS), net.rows)
    x, u = net(own_b, opp_b, own, opp, bucket)
py = np.stack([(x * 400).clamp(-20000, 20000).numpy(), (u * 400).clamp(0, 400).numpy()], 1)
rust = np.array([list(map(int, l.split())) for l in open(sys.argv[4])])
n = min(len(py), len(rust))
d = np.abs(py[:n] - rust[:n])
print(f"{n} positions; score: mean |diff| {d[:,0].mean():.2f} cp, max {d[:,0].max():.1f}; "
      f"uncertainty: mean {d[:,1].mean():.2f}, max {d[:,1].max():.1f}; score range {py[:n,0].min():.0f} to {py[:n,0].max():.0f}")
