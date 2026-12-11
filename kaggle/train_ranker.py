"""Trains Stardust's move ranker (src/ranker.rs) from `stardust gen-ranks` files.

Each record is 19 f32: 15 features, 0, valuable (0 or 1), how far past the
margin the deeper search scored (pawns), and that search's size. The loss is
cross-entropy, with missed valuable moves weighted `--miss` times more (and
more again the further they beat the margin), because cutting a move that
mattered costs games while searching a useless one only costs time.

    python3 kaggle/train_ranker.py --data ranks.bin --out stardust.rank
"""
import argparse
import struct

import numpy as np
import torch

INPUTS, HIDDEN = 15, 16

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="files, separated by commas")
ap.add_argument("--out", default="stardust.rank")
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--miss", type=float, default=8.0)
args = ap.parse_args()

rec = np.concatenate([np.fromfile(f, "<f4").reshape(-1, INPUTS + 4) for f in args.data.split(",")])
rec = torch.tensor(rec[np.isfinite(rec).all(1)])
rec = rec[torch.randperm(len(rec), generator=torch.Generator().manual_seed(1))]
x, y, past = rec[:, :INPUTS], rec[:, INPUTS + 1], rec[:, INPUTS + 2]
weight = torch.where(y > 0, args.miss * (1 + past.clamp(0, 3)), torch.ones_like(y))
held = max(1, len(rec) // 20)
print(f"{len(rec):,} samples, {y.mean():.1%} valuable, {held:,} held out", flush=True)

net = torch.nn.Sequential(torch.nn.Linear(INPUTS, HIDDEN), torch.nn.ReLU(), torch.nn.Linear(HIDDEN, 1))
opt = torch.optim.Adam(net.parameters(), lr=3e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
loss_fn = lambda i: (torch.nn.functional.binary_cross_entropy_with_logits(
    net(x[i]).squeeze(1), y[i], reduction="none") * weight[i]).mean()


def report(epoch):
    with torch.no_grad():
        p = torch.sigmoid(net(x[:held]).squeeze(1))
        v, t = y[:held] > 0, y[:held] == 0
        cut = lambda lim, m: (p[m] < lim).float().mean().item()
        print(f"epoch {epoch}: held-out loss {loss_fn(slice(0, held)).item():.4f}; "
              f"reduced 2+ plies: {cut(0.1, t):.0%} of useless moves, {cut(0.1, v):.1%} of valuable; "
              f"3 plies: {cut(0.03, t):.0%} / {cut(0.03, v):.1%}", flush=True)


for epoch in range(1, args.epochs + 1):
    order = held + torch.randperm(len(rec) - held)
    for i in range(0, len(order), 4096):
        opt.zero_grad()
        loss_fn(order[i : i + 4096]).backward()
        opt.step()
    sched.step()
    if epoch % 5 == 0 or epoch == args.epochs:
        report(epoch)

l1, l2 = net[0], net[2]
w = torch.cat([l1.weight.flatten(), l1.bias, l2.weight.flatten(), l2.bias]).detach().numpy()
open(args.out, "wb").write(b"SDRANK01" + w.astype("<f4").tobytes())
print("wrote", args.out)
