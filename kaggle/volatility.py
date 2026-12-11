"""Gauges the search-worthiness idea on `stardust gen-volatility` data.

Question: can a network that only looks at the position predict whether a
deeper search will change its score (a hidden sacrifice or defence), better
than what the engine already knows? The label is a swing: the depth-D score
differs from the depth-SHALLOW score by more than SWING centipawns. Compared on
held-out positions, by ROC AUC (0.5 is guessing, 1.0 is perfect):

  1. the main network's own predicted error (its second output, used today);
  2. how far the static score is from the shallow search;
  3. a small network on the 768 piece-square inputs (plus 1 and 2).

    python3 kaggle/volatility.py --data volatility.csv
"""
import argparse

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--shallow", type=int, default=6)
ap.add_argument("--swing", type=int, default=75)
ap.add_argument("--epochs", type=int, default=40)
args = ap.parse_args()

PIECES = "PNBRQKpnbrqk"


def features(fen):
    """768 inputs from the side to move's view: own pieces first, board flipped for Black."""
    rows, stm = fen.split()[:2]
    x = np.zeros(768, np.float32)
    for r, row in enumerate(rows.split("/")):
        f = 0
        for c in row:
            if c.isdigit():
                f += int(c)
                continue
            sq = (7 - r) * 8 + f
            kind, white = PIECES.index(c) % 6, c.isupper()
            if stm == "b":
                sq, white = sq ^ 56, not white
            x[(0 if white else 384) + kind * 64 + sq] = 1
            f += 1
    return x


xs, extra, y, swing = [], [], [], []
for line in open(args.data):
    p = line.strip().split(",")
    scores = [int(v) for v in p[3:]]
    if len(scores) < args.shallow + 2:
        continue
    shallow, deep, static, error = scores[args.shallow - 1], scores[-1], int(p[1]), int(p[2])
    if max(abs(shallow), abs(deep)) > 3000:  # mates
        continue
    xs.append(features(p[0]))
    extra.append([error / 100, abs(static - shallow) / 100, min(abs(shallow), 1500) / 500])
    s = abs(deep - shallow)
    swing.append(s)
    y.append(float(s > args.swing))
x = torch.tensor(np.array(xs))
extra, y = torch.tensor(extra), torch.tensor(y)
n = len(y)
held = n // 5
print(f"{n:,} positions, {y.mean():.1%} swing more than {args.swing} cp between depth "
      f"{args.shallow} and the deepest; median swing {np.median(swing):.0f} cp")


def auc(score, label):
    order = torch.argsort(score)
    ranks = torch.empty(len(score))
    ranks[order] = torch.arange(1, len(score) + 1, dtype=torch.float)
    pos = label > 0
    npos, nneg = pos.sum().item(), (~pos).sum().item()
    return ((ranks[pos].sum() - npos * (npos + 1) / 2) / (npos * nneg)).item()


test = slice(0, held)
print(f"1. network's predicted error:      AUC {auc(extra[test, 0], y[test]):.3f}")
print(f"2. static vs shallow search gap:   AUC {auc(extra[test, 1], y[test]):.3f}")

torch.manual_seed(1)
net = torch.nn.Sequential(torch.nn.Linear(768 + 3, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
inputs = torch.cat([x, extra], 1)
for epoch in range(args.epochs):
    order = held + torch.randperm(n - held)
    for i in range(0, len(order), 256):
        b = order[i : i + 256]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(inputs[b]).squeeze(1), y[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
with torch.no_grad():
    pred = net(inputs[test]).squeeze(1)
print(f"3. new search-worthiness network:  AUC {auc(pred, y[test]):.3f}")
top = torch.argsort(pred, descending=True)[: held // 5]
print(f"   its top 20% hold {y[test][top].sum() / y[test].sum():.0%} of all swings "
      f"(20% would be guessing)")
